"""HoushoGpuLease: hold the GPU for housho's llama-server as one ComfyUI queue job.

housho's llama-server runs outside ComfyUI (in WSL), so ComfyUI's queue cannot stop it. Instead housho asks the
queue for the GPU: it submits a prompt with this one node and starts llama-server only after the node says
"granted". The node unloads ComfyUI's models, records the idle VRAM baseline, and blocks the queue until housho
releases the lease (or stops sending heartbeats, or the job is interrupted). It then waits, without a time limit,
until VRAM is back at the baseline, so the next image/video/LLM job never starts beside a live llama-server.

Routes (on ComfyUI's server):
  GET  /housho_lease/{id}          {"state": queued|unloading|granted|releasing|done|failed, ...}  404 if unknown
  POST /housho_lease/{id}/beat     heartbeat while llama-server runs
  POST /housho_lease/{id}/release  llama-server has exited; give the GPU back
"""
import gc
import logging
import math
import os
import subprocess
import threading
import time

from aiohttp import web
from server import PromptServer

log = logging.getLogger("housho_gpu_lease")

IDLE_MAX_MIB = float(os.getenv("HOUSHO_LEASE_IDLE_MAX_MIB", "2560"))   # same default as QueuedLLM's config
TOLERANCE_MIB = float(os.getenv("HOUSHO_LEASE_TOLERANCE_MIB", "64"))
SAMPLES = int(os.getenv("HOUSHO_LEASE_SAMPLES", "3"))
BEAT_LOSS_S = float(os.getenv("HOUSHO_LEASE_BEAT_LOSS_S", "60"))
GPU = int(os.getenv("HOUSHO_LEASE_GPU", "0"))
KEEP_DONE_S = 600

LOCK = threading.Lock()
LEASES = {}   # id -> {"state", "since", "beat", "release", "baseline", "reason"}


def memory_used():
    try:
        import pynvml

        if not getattr(memory_used, "ready", False):
            pynvml.nvmlInit()
            memory_used.ready = True
        v = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(GPU)).used / (1 << 20)
    except Exception:  # noqa: BLE001 - fall back to the tool that always works
        memory_used.ready = False
        out = subprocess.run(["nvidia-smi", "-i", str(GPU), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             check=True, capture_output=True, text=True, timeout=5).stdout.strip()
        v = float(out)
    if not math.isfinite(v) or v < 0:
        raise ValueError("GPU memory telemetry unavailable")
    return v


def unload_comfy():
    import torch
    from comfy import model_management

    torch.cuda.synchronize()
    model_management.unload_all_models()
    gc.collect()
    model_management.soft_empty_cache(force=True)
    torch.cuda.synchronize()


def interrupted():
    try:
        from comfy import model_management

        return model_management.processing_interrupted()
    except Exception:  # noqa: BLE001
        return False


def update(lid, **kw):
    with LOCK:
        L = LEASES.setdefault(lid, {"since": time.time(), "beat": time.time(), "release": False})
        L.update(kw)
        # forget finished leases after a while
        now = time.time()
        for k in [k for k, v in LEASES.items() if v.get("state") in ("done", "failed") and now - v["since"] > KEEP_DONE_S]:
            LEASES.pop(k, None)
        return dict(L)


def wait_baseline(baseline):
    """Back at the baseline SAMPLES times in a row. No time limit: a GPU still in use must not be handed on."""
    ok, warned = 0, time.time()
    while ok < SAMPLES:
        try:
            ok = ok + 1 if memory_used() <= baseline + TOLERANCE_MIB else 0
        except Exception as e:  # noqa: BLE001 - unknown VRAM is not released VRAM
            ok = 0
            log.warning("housho lease: GPU telemetry failed: %s", e)
        if ok < SAMPLES:
            if time.time() - warned > 60:
                warned = time.time()
                log.warning("housho lease: waiting for VRAM to return to %.0f MiB (now %.0f)", baseline, memory_used())
            time.sleep(0.5)


class HoushoGpuLease:
    CATEGORY = "housho"
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "hold"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"lease_id": ("STRING", {"default": ""})}}

    @classmethod
    def IS_CHANGED(cls, lease_id):
        return float("nan")   # never served from the cache

    def hold(self, lease_id):
        if not lease_id:
            raise ValueError("lease_id is required")
        update(lease_id, state="unloading")
        try:
            unload_comfy()
            baseline = memory_used()
            if baseline > IDLE_MAX_MIB:
                raise RuntimeError(f"GPU is not idle after ComfyUI unload: {baseline:.0f} MiB > {IDLE_MAX_MIB:.0f}")
        except Exception as e:
            update(lease_id, state="failed", reason=str(e))
            raise
        update(lease_id, state="granted", baseline=baseline, beat=time.time())
        log.info("housho lease %s granted (baseline %.0f MiB)", lease_id, baseline)
        reason = "released"
        while True:
            with LOCK:
                L = LEASES[lease_id]
                if L["release"]:
                    break
                if time.time() - L["beat"] > BEAT_LOSS_S:
                    reason = "heartbeat lost"
                    break
            if interrupted():
                reason = "interrupted"
                break
            time.sleep(0.5)
        # housho learns of "releasing" from its heartbeat and stops llama-server if it has not already
        update(lease_id, state="releasing", reason=reason)
        log.info("housho lease %s releasing (%s)", lease_id, reason)
        wait_baseline(baseline)
        update(lease_id, state="done")
        log.info("housho lease %s done", lease_id)
        return {"ui": {"lease": [lease_id]}}


routes = PromptServer.instance.routes


def _get(lid):
    with LOCK:
        L = LEASES.get(lid)
        return dict(L) if L else None


@routes.get("/housho_lease/{lid}")
async def lease_state(request):
    L = _get(request.match_info["lid"])
    if not L:
        return web.json_response({"state": "unknown"}, status=404)
    return web.json_response({k: L.get(k) for k in ("state", "baseline", "reason", "since")})


@routes.post("/housho_lease/{lid}/beat")
async def lease_beat(request):
    lid = request.match_info["lid"]
    with LOCK:
        L = LEASES.get(lid)
        if L:
            L["beat"] = time.time()
            state = L.get("state")
    if not L:
        return web.json_response({"state": "unknown"}, status=404)
    return web.json_response({"state": state})


@routes.post("/housho_lease/{lid}/release")
async def lease_release(request):
    lid = request.match_info["lid"]
    with LOCK:
        L = LEASES.get(lid)
        if L:
            L["release"] = True
            state = L.get("state")
    if not L:
        return web.json_response({"state": "unknown"}, status=404)
    return web.json_response({"state": state})


NODE_CLASS_MAPPINGS = {"HoushoGpuLease": HoushoGpuLease}
NODE_DISPLAY_NAME_MAPPINGS = {"HoushoGpuLease": "housho GPU lease (holds the queue for housho's llama-server)"}
