#!/usr/bin/env python3
"""Production telemetry monitor for housho-serve (:8400 / :8402) under HOUSHO_MUSE_ATTN=tc.
Polls /v1/stats, /v1/live, and nvidia-smi, computes TTFT & queue-wait p50/p95/p99/max,
global/local KV pool utilization, and live tool-call parse failure counters, and evaluates
alert conditions with hysteresis (KV fire >=85% sustained N samples, clear <80%) and
event-delta tracking (mem_waits / evictions / kv_stalls fire on new increments, not forever)
so alert fire counts themselves are observable across time.
"""
import argparse
import datetime
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

PORTS = [(8400, 7, "housho-code"), (8402, 6, "zelpm-site")]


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


def evaluate_alerts_with_state(
    rec: dict,
    pstate: dict,
    kv_hi: float = 85.0,
    kv_lo: float = 80.0,
    kv_sustain: int = 2,
    vram_lo_mib: int = 2048,
    vram_clear_mib: int = 3072,
) -> tuple[list, list, dict]:
    """Stateful alert evaluator with hysteresis and delta event counting.
    Returns (active_alerts, new_alerts, updated_pstate).
    """
    st = {
        "kv_active": bool(pstate.get("kv_active", False)),
        "kv_streak": int(pstate.get("kv_streak", 0)),
        "vram_active": bool(pstate.get("vram_active", False)),
        "prev_mem_waits": pstate.get("prev_mem_waits"),
        "prev_evictions": pstate.get("prev_evictions"),
        "prev_kv_stalls": pstate.get("prev_kv_stalls"),
        "fire_counts": dict(
            pstate.get(
                "fire_counts",
                {"kv_global_util": 0, "mem_waits": 0, "evictions": 0, "kv_stalls": 0, "low_vram": 0, "tool_malformed": 0},
            )
        ),
    }
    for k in ("kv_global_util", "mem_waits", "evictions", "kv_stalls", "low_vram", "tool_malformed"):
        st["fire_counts"].setdefault(k, 0)

    active = []
    new_alerts = []

    # 1. Global KV pool utilization with hysteresis (fire >= kv_hi for kv_sustain consecutive samples, clear < kv_lo)
    g_pct = float(rec.get("kv_global_util_pct", 0.0))
    if not st["kv_active"]:
        if g_pct >= kv_hi:
            st["kv_streak"] += 1
            if st["kv_streak"] >= kv_sustain:
                st["kv_active"] = True
                st["fire_counts"]["kv_global_util"] += 1
                new_alerts.append(f"KV_GLOBAL_UTIL:{g_pct}%>={kv_hi:.0f}%(fire#{st['fire_counts']['kv_global_util']})")
        else:
            st["kv_streak"] = 0
    else:
        if g_pct < kv_lo:
            st["kv_active"] = False
            st["kv_streak"] = 0
    if st["kv_active"]:
        active.append(f"KV_GLOBAL_UTIL:{g_pct}%>={kv_hi:.0f}%(clear<{kv_lo:.0f}%)")

    # 2. Free GPU VRAM with hysteresis (fire < 2048 MiB, clear >= 3072 MiB)
    free_mib = int(rec.get("gpu", {}).get("mem_free_mib", 999999))
    if not st["vram_active"]:
        if free_mib < vram_lo_mib:
            st["vram_active"] = True
            st["fire_counts"]["low_vram"] += 1
            new_alerts.append(f"LOW_FREE_VRAM:{free_mib}MiB<{vram_lo_mib}MiB")
    else:
        if free_mib >= vram_clear_mib:
            st["vram_active"] = False
    if st["vram_active"]:
        active.append(f"LOW_FREE_VRAM:{free_mib}MiB<{vram_lo_mib}MiB")

    # 3. Monotonic counters -> delta alerting (fires ONLY on new increments, not forever on historical count)
    def check_delta(field: str, prev_key: str, count_key: str, tag: str) -> int:
        cur = int(rec.get(field, 0))
        prev = st[prev_key]
        if prev is None:
            # First sample with state initialized: record baseline; only fire if cur > 0 on brand-new observation
            delta = cur
        elif cur < int(prev):
            # Server restarted (counter reset)
            delta = cur
        else:
            delta = cur - int(prev)
        st[prev_key] = cur
        if delta > 0:
            st["fire_counts"][count_key] += 1
            msg = f"{tag}:+{delta}(total={cur},fire#{st['fire_counts'][count_key]})"
            new_alerts.append(msg)
            active.append(msg)
        return delta

    rec["mem_waits_delta"] = check_delta("mem_waits", "prev_mem_waits", "mem_waits", "MEM_WAITS")
    rec["evictions_delta"] = check_delta("evictions", "prev_evictions", "evictions", "EVICTIONS")
    rec["kv_stalls_delta"] = check_delta("kv_compute_stalls", "prev_kv_stalls", "kv_stalls", "KV_STALLS")

    # 4. Live tool-call parse failure rate (if exposed by rebuilt binary)
    tc_pct = rec.get("tool_call_malformed_pct")
    if tc_pct is not None:
        denom = int(rec.get("tool_calls_parsed") or 0) + int(rec.get("tool_calls_malformed") or 0)
        if denom >= 20 and float(tc_pct) >= 3.0:
            st["fire_counts"]["tool_malformed"] += 1
            msg = f"TOOL_MALFORMED:{tc_pct}%>=3%"
            new_alerts.append(msg)
            active.append(msg)

    rec["kv_streak"] = st["kv_streak"]
    rec["active_alerts"] = active
    rec["new_alerts"] = new_alerts
    rec["alerts"] = active  # backwards-compatible key
    rec["alert_fire_counts"] = dict(st["fire_counts"])
    return active, new_alerts, st


def collect_port(
    port: int, gpu_idx: int, role: str, pstate: dict, kv_hi: float, kv_lo: float, kv_sustain: int
) -> tuple[dict, dict]:
    rec = {"port": port, "gpu": gpu_idx, "role": role, "ok": False, "alerts": [], "active_alerts": [], "new_alerts": []}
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
        _, _, new_pstate = evaluate_alerts_with_state(rec, pstate, kv_hi=kv_hi, kv_lo=kv_lo, kv_sustain=kv_sustain)
        return rec, new_pstate
    except Exception as e:
        rec["error"] = str(e)
        rec["alerts"] = [f"ENDPOINT_ERROR:{e}"]
        rec["active_alerts"] = list(rec["alerts"])
        rec["new_alerts"] = list(rec["alerts"])
        return rec, pstate


def self_test() -> int:
    """Verify hysteresis (85% fire x2 sustain, <80% clear) and monotonic delta counting."""
    st = {}
    seq = [
        (84.0, 0, False, False, 0, 0),  # below hi
        (85.5, 0, False, False, 0, 0),  # 1st sample >= 85 (sustain=2 -> pending, not fired yet)
        (86.0, 1, True,  True,  1, 1),  # 2nd sample >= 85 -> KV fire #1; mem_waits +1 -> fire #1
        (82.0, 1, True,  False, 1, 1),  # between 80..85 -> KV stays active (no new fire); mem_waits delta=0 (quiet!)
        (79.9, 1, False, False, 1, 1),  # < 80 -> KV clears!
        (85.0, 1, False, False, 1, 1),  # 1st sample >= 85 again -> pending
        (85.2, 2, True,  True,  2, 2),  # 2nd sample >= 85 -> KV fire #2; mem_waits +1 -> fire #2
    ]
    for idx, (g_pct, mw, exp_kv_act, exp_kv_new, exp_kv_cnt, exp_mw_cnt) in enumerate(seq):
        rec = {"kv_global_util_pct": g_pct, "mem_waits": mw, "evictions": 0, "kv_compute_stalls": 0, "gpu": {"mem_free_mib": 25000}}
        active, new_a, st = evaluate_alerts_with_state(rec, st, kv_hi=85.0, kv_lo=80.0, kv_sustain=2)
        kv_act = any(a.startswith("KV_GLOBAL_UTIL:") for a in active)
        kv_new = any(a.startswith("KV_GLOBAL_UTIL:") for a in new_a)
        assert kv_act == exp_kv_act, f"step {idx}: kv_act={kv_act} != {exp_kv_act}"
        assert kv_new == exp_kv_new, f"step {idx}: kv_new={kv_new} != {exp_kv_new}"
        assert st["fire_counts"]["kv_global_util"] == exp_kv_cnt, f"step {idx}: kv_cnt={st['fire_counts']['kv_global_util']} != {exp_kv_cnt}"
        assert st["fire_counts"]["mem_waits"] == exp_mw_cnt, f"step {idx}: mw_cnt={st['fire_counts']['mem_waits']} != {exp_mw_cnt}"
    print("SELF-TEST PASS: KV hysteresis (fire>=85% x2, clear<80%) & mem_waits delta fire counts verified (7/7 steps)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="/mnt/ssd/zelpm/data/logs/muse-tc-monitor.jsonl")
    ap.add_argument("--state", default="/mnt/ssd/zelpm/data/logs/muse-tc-monitor-state.json")
    ap.add_argument("--kv-hi", type=float, default=85.0)
    ap.add_argument("--kv-lo", type=float, default=80.0)
    ap.add_argument("--kv-sustain", type=int, default=2)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    state_path = Path(args.state)
    state = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            state = {}

    port_recs = []
    new_state = {}
    for port, gpu_idx, role in PORTS:
        rec, pstate = collect_port(port, gpu_idx, role, state.get(str(port), {}), args.kv_hi, args.kv_lo, args.kv_sustain)
        port_recs.append(rec)
        new_state[str(port)] = pstate

    snap = {
        "ts_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ports": port_recs,
    }
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(snap, ensure_ascii=False) + "\n")
    state_path.write_text(json.dumps(new_state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    any_new = False
    for p in snap["ports"]:
        if p.get("new_alerts"):
            any_new = True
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
            f"kv_glob={p.get('kv_global_pages_used')}/{p.get('kv_global_pages_total')}({p.get('kv_global_util_pct')}%,streak={p.get('kv_streak')}) "
            f"def={p.get('mem_defers')} wait={p.get('mem_waits')}(+{p.get('mem_waits_delta',0)}) evict={p.get('evictions')} {tc_str} "
            f"vram={p.get('vram_proc_mib')}/{p.get('vram_peak_mib')}MiB(free={g.get('mem_free_mib')}MiB) "
            f"active={p.get('active_alerts')} new={p.get('new_alerts')} fires={p.get('alert_fire_counts')}"
        )
    return 2 if any_new else 0


if __name__ == "__main__":
    sys.exit(main())
