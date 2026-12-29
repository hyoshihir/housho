"""Scripted Harbor agent for tests/seal_e2e.py (harness tests of housho_seal.py; not an agent under evaluation).
--ak script=<JSON>: {"steps": [[command, timeout_s], ...], "stop_after_s": N | null (call the relay's stop hook N s after
the start, as the wall budget does), "close": true | false (false: leave without sealing, as a cancelled relay would),
"hang_s": N (sleep after the steps: Harbor's agent timeout hits), "probe_s": N (time `true` commands for N s; the
duration is stretched per trial by `probe_spread_s` x a number derived from the trial's name)}."""
import asyncio, hashlib, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks" / "harness"))
from harbor.agents.base import BaseAgent
from housho_seal import AgentSide


class ScriptedAgent(BaseAgent):
    def __init__(self, logs_dir, model_name=None, script="{}", **kwargs):
        super().__init__(logs_dir, model_name, **kwargs)
        self.script = json.loads(script) if isinstance(script, str) else dict(script)

    @staticmethod
    def name():
        return "housho-seal-test"

    def version(self):
        return "1"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        s = self.script
        side = AgentSide(environment, "/")
        log = {"steps": [], "probe": [], "t0": time.time()}
        stopper = None
        if s.get("stop_after_s") is not None:
            async def stop():
                await asyncio.sleep(float(s["stop_after_s"]))
                log["t_stop"] = time.time()
                await side.on_stop("timeout")
            stopper = asyncio.create_task(stop())
        try:
            trial_task = Path(self.logs_dir).parent.name.split("__")[0]
            mb = int((s.get("write_mb_by_task") or {}).get(trial_task, 0))
            if mb:                                   # a synthetic agent layer of the size measured for this task (dry runs of the planner)
                await side.execute(f"dd if=/dev/urandom of=/var/tmp/housho_dry_layer bs=1M count={mb} 2>/dev/null", 900)
            for cmd, timeout in s.get("steps", []):
                t = time.time()
                code, out = await side.execute(cmd, timeout)
                log["steps"].append({"cmd": cmd[:80], "code": code, "s": round(time.time() - t, 3), "t_end": time.time(), "out": out[-1500:]})
            if s.get("probe_s"):
                trial = Path(self.logs_dir).parent.name
                k = int(hashlib.sha256(trial.encode()).hexdigest()[:8], 16) % 6
                end = time.time() + float(s["probe_s"]) + float(s.get("probe_spread_s", 0)) * k
                log["probe_rank"] = k
                while time.time() < end:
                    t = time.time()
                    code, _ = await side.execute("true", 30)
                    log["probe"].append([round(t, 3), round(time.time() - t, 3), code])
                    await asyncio.sleep(0.2)
            if s.get("hang_s"):
                await asyncio.sleep(float(s["hang_s"]))
        finally:
            (Path(self.logs_dir) / "seal_agent.json").write_text(json.dumps(log, indent=1))
            if stopper is not None:
                try:
                    await asyncio.shield(stopper)
                except BaseException:
                    pass
            if s.get("close", True):
                await asyncio.shield(side.close())
            (Path(self.logs_dir) / "seal_agent.json").write_text(json.dumps(log, indent=1))
