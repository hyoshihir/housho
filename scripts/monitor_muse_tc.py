#!/usr/bin/env python3
"""Production telemetry monitor for housho-serve (:8400 / :8402) under HOUSHO_MUSE_ATTN=tc.
Polls /v1/stats, /v1/live, and nvidia-smi, computes TTFT & queue-wait p50/p95/p99/max,
global/local KV pool utilization, and live tool-call parse failure counters, evaluates
the agreed rollback/warning criteria in docs/muse-tc-ops.md (including KV >= 85% and
mem_waits > 0), prints a concise summary, and appends one JSONL record.
"""
import argparse
import datetime
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

PORTS = [(8400, 7, "housho-code"), (8402, 6, "zelpm-site")]
KV_UTIL_ALERT_PCT = 85.0


def fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def hist_percentile(counts: list, edges: list, q: float, max_val: float) -> float:
    """Linear-interpolated percentile over WaitHist buckets (15 edges -> 16 buckets), capped by max_val."""
    total = sum(counts)
    if total <= 0 or not edges:
        return 0.0
    target = total * q
    cum = 0
    for i, c in enumerate(counts):
        prev = cum
        cum += c
        if cum >= target:
            lo = 0.0 if i == 0 else float(edges[i - 1])
            hi = float(edges[i]) if i < len(edges) else max(float(edges[-1]), max_val)
            frac = (target - prev) / c if c > 0 else 0.0
            est = lo + frac * (hi - lo)
            return min(est, max_val) if max_val > 0.0 else est
    return max_val


def ttft_tail_buckets(counts: list, edges: list) -> dict:
    """Return non-zero TTFT bucket counts above ~15.8s for outlier visibility."""
    out = {}
    for i, c in enumerate(counts):
        if not c:
            continue
        lo = 0.0 if i == 0 else float(edges[i - 1])
        if lo >= 15.0:
            hi = float(edges[i]) if i < len(edges) else float("inf")
            key = f"{lo:.1f}-{hi:.1f}s" if hi != float("inf") else f">{lo:.1f}s"
            out[key] = int(c)
    return out


def query_gpu(idx: int) -> dict:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(idx),
            "--query-gpu=utilization.gpu,memory.used,memory.free,temperature.gpu,clocks.sm,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "util_pct": int(parts[0]),
        "mem_used_mib": int(parts[1]),
        "mem_free_mib": int(parts[2]),
        "temp_c": int(parts[3]),
        "sm_clock_mhz": int(parts[4]),
        "power_w": float(parts[5]),
    }


def collect_port(port: int, gpu_idx: int, role: str) -> dict:
    rec = {"port": port, "gpu": gpu_idx, "role": role, "ok": False, "alerts": []}
    try:
        st = fetch_json(f"http://127.0.0.1:{port}/v1/stats")
        lv = fetch_json(f"http://127.0.0.1:{port}/v1/live")
        gpu = query_gpu(gpu_idx)
        ctxs = lv.get("contexts", [])
        busy_ctxs = [c for c in ctxs if c.get("decoding") or c.get("job") or c.get("owner", {}).get("busy")]
        busy = len(busy_ctxs)
        max_ctx_eval = max((int(c.get("evaluated", 0)) for c in ctxs), default=0)
        busy_ctx_evals = sorted((int(c.get("evaluated", 0)) for c in busy_ctxs), reverse=True)
        chat = st.get("chat", {})
        ttft_cnt = max(1, int(st.get("ttft_count", 0)))
        ttft_max = float(st.get("ttft_max_s", 0.0))
        q_max = float(st.get("queue_wait_max_s", 0.0))
        edges = st.get("wait_hist_edges_s", [])
        th = st.get("ttft_hist", [])
        qh = st.get("queue_wait_hist", [])
        dec_steps = max(1, int(st.get("pure_decode_steps", 0)))
        pre_s = float(st.get("prefill_only_step_s", 0.0))
        pre_tok = int(st.get("prefill_tokens", 0))
        mem = st.get("memory", {})
        pools = mem.get("kv_pools", {})
        gp = pools.get("global", {})
        lp = pools.get("local", {})
        g_used = int(gp.get("gpu_pages_in_use", 0))
        g_tot = int(gp.get("pages_total", 0))
        g_pct = round(100.0 * g_used / g_tot, 1) if g_tot > 0 else 0.0
        l_used = int(lp.get("gpu_pages_in_use", 0))
        l_tot = int(lp.get("pages_total", 0))
        l_pct = round(100.0 * l_used / l_tot, 1) if l_tot > 0 else 0.0

        tc_parsed = chat.get("tool_calls_parsed")
        tc_malformed = chat.get("tool_calls_malformed")
        tc_truncated = chat.get("tool_calls_truncated")
        tc_fail_pct = None
        if tc_parsed is not None and tc_malformed is not None:
            denom = int(tc_parsed) + int(tc_malformed)
            tc_fail_pct = round(100.0 * int(tc_malformed) / denom, 2) if denom > 0 else 0.0

        rec.update(
            {
                "ok": True,
                "uptime_h": round(float(st.get("uptime_s", 0.0)) / 3600.0, 2),
                "contexts": len(ctxs),
                "busy": busy,
                "max_ctx_evaluated_tokens": max_ctx_eval,
                "busy_ctx_evaluated_tokens": busy_ctx_evals,
                "requests": int(chat.get("requests", 0)),
                "cancelled": int(chat.get("cancelled", 0)),
                "continued_in_place": int(chat.get("continued_in_place", 0)),
                "started_again": int(chat.get("started_again", 0)),
                "prefill_tokens": pre_tok,
                "prefill_tok_s": round(pre_tok / pre_s, 1) if pre_s > 0.1 else 0.0,
                "decode_tokens": int(st.get("decode_tokens", 0)),
                "decode_ms_per_step": round(float(st.get("pure_decode_step_s", 0.0)) * 1000.0 / dec_steps, 2),
                "ttft_count": int(st.get("ttft_count", 0)),
                "ttft_mean_s": round(float(st.get("ttft_sum_s", 0.0)) / ttft_cnt, 2),
                "ttft_p50_s": round(hist_percentile(th, edges, 0.50, ttft_max), 2),
                "ttft_p95_s": round(hist_percentile(th, edges, 0.95, ttft_max), 2),
                "ttft_p99_s": round(hist_percentile(th, edges, 0.99, ttft_max), 2),
                "ttft_max_s": round(ttft_max, 2),
                "ttft_tail_gt15s": ttft_tail_buckets(th, edges),
                "queue_wait_p95_s": round(hist_percentile(qh, edges, 0.95, q_max), 3),
                "queue_wait_p99_s": round(hist_percentile(qh, edges, 0.99, q_max), 3),
                "queue_wait_max_s": round(q_max, 3),
                "kv_global_pages_used": g_used,
                "kv_global_pages_total": g_tot,
                "kv_global_util_pct": g_pct,
                "kv_local_util_pct": l_pct,
                "tool_calls_parsed": tc_parsed,
                "tool_calls_malformed": tc_malformed,
                "tool_calls_truncated": tc_truncated,
                "tool_call_malformed_pct": tc_fail_pct,
                "generated": chat.get("generated", {}),
                "mem_defers": int(st.get("mem_defers", 0)),
                "mem_waits": int(st.get("mem_waits", 0)),
                "evictions": int(mem.get("evictions", 0)),
                "kv_compute_stalls": int(st.get("kv_compute_stalls", 0)),
                "vram_proc_mib": int(st.get("gpu_process_used", 0)) // 1048576,
                "vram_peak_mib": int(st.get("gpu_peak_process_used", 0)) // 1048576,
                "gpu": gpu,
            }
        )
        # Evaluate agreed rollback / capacity alert triggers
        if gpu["mem_free_mib"] < 2048:
            rec["alerts"].append(f"LOW_FREE_VRAM:{gpu['mem_free_mib']}MiB<2048MiB")
        if g_pct >= KV_UTIL_ALERT_PCT:
            rec["alerts"].append(f"KV_GLOBAL_UTIL:{g_pct}%>={KV_UTIL_ALERT_PCT:.0f}%")
        if rec["mem_waits"] > 0:
            rec["alerts"].append(f"MEM_WAITS:{rec['mem_waits']}")
        if rec["evictions"] > 0:
            rec["alerts"].append(f"EVICTIONS:{rec['evictions']}")
        if rec["kv_compute_stalls"] > 0:
            rec["alerts"].append(f"KV_STALLS:{rec['kv_compute_stalls']}")
        if tc_fail_pct is not None and tc_fail_pct >= 3.0 and (int(tc_parsed) + int(tc_malformed)) >= 20:
            rec["alerts"].append(f"TOOL_MALFORMED:{tc_fail_pct}%>=3%")
    except Exception as e:
        rec["error"] = str(e)
        rec["alerts"].append(f"ENDPOINT_ERROR:{e}")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="/mnt/ssd/zelpm/data/logs/muse-tc-monitor.jsonl")
    args = ap.parse_args()

    snap = {
        "ts_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ports": [collect_port(p, g, r) for p, g, r in PORTS],
    }
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(snap, ensure_ascii=False) + "\n")

    any_alert = False
    for p in snap["ports"]:
        if p["alerts"]:
            any_alert = True
        g = p.get("gpu", {})
        tc_str = (
            f"tc_err={p['tool_calls_malformed']}/{p['tool_calls_parsed']}(trunc={p['tool_calls_truncated']})"
            if p.get("tool_calls_parsed") is not None
            else "tc_err=n/a(pre-rebuild)"
        )
        print(
            f"[{snap['ts_utc']}] :{p['port']} ({p['role']}) up={p.get('uptime_h')}h "
            f"reqs={p.get('requests')} cancel={p.get('cancelled')} "
            f"ctx={p.get('contexts')}(busy={p.get('busy')},max_tok={p.get('max_ctx_evaluated_tokens')}) "
            f"pre={p.get('prefill_tok_s')}tok/s dec={p.get('decode_ms_per_step')}ms/st "
            f"ttft[p50/p95/p99/max]={p.get('ttft_p50_s')}/{p.get('ttft_p95_s')}/{p.get('ttft_p99_s')}/{p.get('ttft_max_s')}s "
            f"(mean={p.get('ttft_mean_s')}s,tail>15s={p.get('ttft_tail_gt15s')}) "
            f"qwait[p95/max]={p.get('queue_wait_p95_s')}/{p.get('queue_wait_max_s')}s "
            f"kv_glob={p.get('kv_global_pages_used')}/{p.get('kv_global_pages_total')}({p.get('kv_global_util_pct')}%) "
            f"def={p.get('mem_defers')} wait={p.get('mem_waits')} evict={p.get('evictions')} {tc_str} "
            f"vram={p.get('vram_proc_mib')}/{p.get('vram_peak_mib')}MiB(free={g.get('mem_free_mib')}MiB) "
            f"alerts={p['alerts']}"
        )
    return 2 if any_alert else 0


if __name__ == "__main__":
    sys.exit(main())
