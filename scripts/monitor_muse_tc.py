#!/usr/bin/env python3
"""Production telemetry monitor for housho-serve (:8400 / :8402) under HOUSHO_MUSE_ATTN=tc.
Polls /v1/stats, /v1/live, and nvidia-smi, evaluates the 4 agreed rollback criteria in
docs/muse-tc-ops.md, prints a concise summary, and appends one JSONL record.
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
        busy = sum(1 for c in ctxs if c.get("decoding") or c.get("job") or c.get("owner", {}).get("busy"))
        chat = st.get("chat", {})
        ttft_cnt = max(1, int(st.get("ttft_count", 0)))
        dec_steps = max(1, int(st.get("pure_decode_steps", 0)))
        pre_s = float(st.get("prefill_only_step_s", 0.0))
        pre_tok = int(st.get("prefill_tokens", 0))
        mem = st.get("memory", {})

        rec.update(
            {
                "ok": True,
                "uptime_h": round(float(st.get("uptime_s", 0.0)) / 3600.0, 2),
                "contexts": len(ctxs),
                "busy": busy,
                "requests": int(chat.get("requests", 0)),
                "cancelled": int(chat.get("cancelled", 0)),
                "prefill_tokens": pre_tok,
                "prefill_tok_s": round(pre_tok / pre_s, 1) if pre_s > 0.1 else 0.0,
                "decode_tokens": int(st.get("decode_tokens", 0)),
                "decode_ms_per_step": round(float(st.get("pure_decode_step_s", 0.0)) * 1000.0 / dec_steps, 2),
                "ttft_mean_s": round(float(st.get("ttft_sum_s", 0.0)) / ttft_cnt, 2),
                "ttft_max_s": round(float(st.get("ttft_max_s", 0.0)), 2),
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
        # Evaluate agreed rollback triggers
        if gpu["mem_free_mib"] < 2048:
            rec["alerts"].append(f"LOW_FREE_VRAM:{gpu['mem_free_mib']}MiB<2048MiB")
        if rec["mem_waits"] > 0:
            rec["alerts"].append(f"MEM_WAITS:{rec['mem_waits']}")
        if rec["evictions"] > 0:
            rec["alerts"].append(f"EVICTIONS:{rec['evictions']}")
        if rec["kv_compute_stalls"] > 0:
            rec["alerts"].append(f"KV_STALLS:{rec['kv_compute_stalls']}")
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
        print(
            f"[{snap['ts_utc']}] :{p['port']} ({p['role']}) up={p.get('uptime_h')}h "
            f"reqs={p.get('requests')} cancel={p.get('cancelled')} ctx={p.get('contexts')}(busy={p.get('busy')}) "
            f"pre={p.get('prefill_tok_s')}tok/s dec={p.get('decode_ms_per_step')}ms/st "
            f"ttft={p.get('ttft_mean_s')}/{p.get('ttft_max_s')}s "
            f"def={p.get('mem_defers')} wait={p.get('mem_waits')} evict={p.get('evictions')} "
            f"vram={p.get('vram_proc_mib')}/{p.get('vram_peak_mib')}MiB(free={g.get('mem_free_mib')}MiB) "
            f"alerts={p['alerts']}"
        )
    return 2 if any_alert else 0


if __name__ == "__main__":
    sys.exit(main())
