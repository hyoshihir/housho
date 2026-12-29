"""Verifier isolation for our own development evaluation (docs/tts-harness-verifier-isolation-design.md). DEFAULT OFF:
used only when Harbor is started with `-e housho_seal:SealedDockerEnvironment` (scripts/run_terminal_bench.sh:
HOUSHO_SEAL=1). Results obtained with it are never pooled with results of the stock environment, and are not official.

What it changes, and nothing else (no task definition, limit, verifier or Docker daemon setting is touched):

  agent phase   /logs/verifier is NOT created in the agent's container (/tests never exists there); checked as root at
                start and at the seal, and against the container's list of changed paths at the seal.
  seal          at the end of the agent phase (session end, wall budget, or - fail-closed - the first call of Harbor
                that names a scoring path): `docker pause` (cgroup freezer: every process stops at once), `docker commit`
                (the snapshot), `docker rm -f` (the agent's container and every process in it are gone).
  verifier      a NEW container of the same Compose project and the same generated overrides (limits, environment,
                network) is started from the snapshot image; Harbor's unchanged shared-mode verifier code then runs
                against it. /logs/verifier is created only there.
  /dev/shm      is memory of the container and is NOT in a snapshot; the number of files and bytes under it at the seal
                are recorded (no names) and a non-empty one is flagged in the record (dev_shm_not_empty).
  refusals      an agent that itself created /logs/verifier or /tests: the session is INVALID, no verifier runs (a class
                of its own). A snapshot that cannot be taken (disk guard, failure): no verifier runs, the value is
                MISSING, never a zero. In both cases every later call raises, so Harbor records an exception, no reward.

Record per trial: <trial dir>/housho_seal.json. Only containers and images created here (label housho.seal=1 with this
job and trial) are ever removed. `python3 housho_seal.py sweep --job J [--trial T]` removes leftovers of a crashed trial."""
import asyncio, hashlib, json, os, re, sys, time, uuid
from pathlib import Path

try:
    from harbor.environments.docker.docker import DockerEnvironment
    from harbor.models.trial.paths import EnvironmentPaths
except ImportError:
    DockerEnvironment = None

CUT_MARKER = "[cut at budget: the environment was stopped at the limit; this command did not finish]"
LABEL = "housho.seal"

_COMMIT_SEM = None            # commits of one process are serialised (HOUSHO_SEAL_PARALLEL, default 1): disk
_PAUSED = {"now": 0, "peak": 0}


def _sem():
    global _COMMIT_SEM
    if _COMMIT_SEM is None:
        _COMMIT_SEM = asyncio.Semaphore(max(1, int(os.environ.get("HOUSHO_SEAL_PARALLEL", "1"))))
    return _COMMIT_SEM


async def _docker(*args, timeout=600):
    p = await asyncio.create_subprocess_exec("docker", *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(p.communicate(), timeout)
    except asyncio.TimeoutError:
        p.kill(); await p.wait()
        return 124, "", f"docker {args[0]}: no answer in {timeout} s"
    return p.returncode, out.decode(errors="replace"), err.decode(errors="replace")


def job_label(trial_dir):
    """A job is the directory that holds the trial directories; its label is unique per absolute path."""
    job = Path(trial_dir).resolve().parent
    return re.sub(r"[^a-z0-9_.-]", "-", job.name.lower())[:40] + "-" + hashlib.sha256(str(job).encode()).hexdigest()[:12]


class SealRefused(RuntimeError):
    pass


class AgentSide:
    """The agent relay's side of the seal: commands of the agent go through execute(); at the end of the session, or
    at the wall budget (on_stop), the environment is sealed. Without a sealing environment this is a plain relay."""

    def __init__(self, environment, workdir):
        self.env, self.workdir = environment, workdir
        self.sealer = environment if hasattr(environment, "seal") else None
        self.t0 = time.time()
        self.inflight = {}

    def _flight(self):
        now = time.time()
        return [{"start_s": round(t - self.t0, 1), "age_s": round(now - t, 1)} for t in self.inflight.values()]

    async def execute(self, command, timeout_s):
        if self.sealer is None:
            r = await self.env.exec(command, cwd=self.workdir, timeout_sec=int(timeout_s))
            return r.return_code, ((r.stdout or "") + (r.stderr or ""))[-200000:]
        if self.sealer.seal_state != "open":
            return -1, CUT_MARKER
        key = object(); self.inflight[key] = time.time()
        task = asyncio.ensure_future(self.sealer.agent_exec(command, cwd=self.workdir, timeout_sec=int(timeout_s)))
        frozen = asyncio.ensure_future(self.sealer.seal_frozen.wait())
        try:
            done, _ = await asyncio.wait({task, frozen}, return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                try:
                    r = task.result()
                except SealRefused:
                    return -1, CUT_MARKER
                return r.return_code, ((r.stdout or "") + (r.stderr or ""))[-200000:]
            task.cancel()                    # the process in the container is frozen and will be killed with it
            try:
                await task
            except BaseException:
                pass
            return -1, CUT_MARKER
        finally:
            frozen.cancel(); task.cancel()
            self.inflight.pop(key, None)

    async def on_stop(self, why):
        if self.sealer is not None:
            await self.sealer.seal(trigger=f"stopped: {why}", cut=True, in_flight=self._flight)

    async def close(self):
        if self.sealer is not None:
            await self.sealer.seal(trigger="session end", in_flight=self._flight)


if DockerEnvironment is not None:

    class _Seal:
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self._enable_egress_control or self._is_windows_container:
                raise NotImplementedError("housho_seal: restricted network modes and Windows containers are not supported")
            ep = EnvironmentPaths.for_os(self.os)
            self._seal_paths = [str(ep.verifier_dir), str(ep.tests_dir)]
            self._seal_verifier_dir = str(ep.verifier_dir)
            self.seal_state = "open"         # open -> sealing -> sealed | invalid | failed
            self.seal_frozen = asyncio.Event()
            self._seal_lock = asyncio.Lock()
            self._seal_starting = False
            self._seal_cid = None
            self._seal_image = None
            self._seal_job = job_label(self.trial_paths.trial_dir)
            self._seal_trial = Path(self.trial_paths.trial_dir).name
            self._seal_rec = {"class": type(self).__name__, "job": self._seal_job, "trial": self._seal_trial, "state": "open", "removed": []}

        # ---- agent phase: no scoring path -------------------------------------------------------------------------
        def _mount_targets(self, *, writable_only=False):
            t = super()._mount_targets(writable_only=writable_only)
            return t if self.seal_state == "sealed" else [x for x in t if str(x) != self._seal_verifier_dir]

        def _names_scoring(self, text):
            return any(re.search(r"(?<![\w.~/-])" + re.escape(p) + r"(?![\w-])", str(text)) for p in self._seal_paths)

        async def _present(self):
            """Which scoring paths exist in the container now (as root)."""
            cmd = "; ".join(f'[ -e "{p}" ] && echo "EXISTS {p}"' for p in self._seal_paths) + "; true"
            r = await DockerEnvironment.exec(self, cmd, user="root", timeout_sec=30)
            return [l.split(" ", 1)[1] for l in (r.stdout or "").splitlines() if l.startswith("EXISTS ")]

        def _write(self):
            self._seal_rec["state"] = self.seal_state
            try:
                Path(self.trial_paths.trial_dir, "housho_seal.json").write_text(json.dumps(self._seal_rec, indent=1))
            except OSError:
                pass

        async def start(self, force_build):
            self._seal_starting = True
            try:
                await super().start(force_build)
                if not self._use_prebuilt:
                    raise NotImplementedError("housho_seal: only tasks with a prebuilt image are supported")
            finally:
                self._seal_starting = False
            self._seal_rec["scoring_paths_at_start"] = await self._present()
            self._write()

        # ---- the guard: Harbor's own calls ------------------------------------------------------------------------
        async def _gate(self, text, what):
            if self._seal_starting:
                return
            if self.seal_state == "open" and self._names_scoring(text):
                await self.seal(trigger=f"guard: {what} names a scoring path")
            elif self.seal_state == "sealing":
                async with self._seal_lock:
                    pass
            if self.seal_state in ("invalid", "failed"):
                raise SealRefused(f"housho_seal: {self._seal_rec.get('outcome')}; no verifier runs on this trial")

        async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
            await self._gate(command, "exec")
            return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)

        async def agent_exec(self, command, cwd=None, timeout_sec=None):
            """A command of the agent. Never triggers the seal, and is refused once the seal has begun."""
            if self.seal_state != "open":
                raise SealRefused("housho_seal: the agent phase is over")
            return await super().exec(command, cwd=cwd, timeout_sec=timeout_sec)

        async def upload_file(self, source_path, target_path):
            await self._gate(target_path, "upload")
            return await super().upload_file(source_path, target_path)

        async def upload_dir(self, source_dir, target_dir):
            await self._gate(target_dir, "upload")
            return await super().upload_dir(source_dir, target_dir)

        async def download_file(self, source_path, target_path):
            await self._gate(source_path, "download")
            return await super().download_file(source_path, target_path)

        async def download_dir(self, source_dir, target_dir):
            await self._gate(source_dir, "download")
            return await super().download_dir(source_dir, target_dir)

        # ---- the seal ---------------------------------------------------------------------------------------------
        async def _inspect(self, cid):
            rc, out, _ = await _docker("inspect", cid)
            if rc != 0:
                return {}
            d = json.loads(out)[0]; h = d.get("HostConfig", {}); c = d.get("Config", {})
            env = sorted(c.get("Env") or [])
            return {"nano_cpus": h.get("NanoCpus"), "cpu_quota": h.get("CpuQuota"), "cpu_period": h.get("CpuPeriod"), "memory": h.get("Memory"),
                    "memory_swap": h.get("MemorySwap"), "network_mode": h.get("NetworkMode"), "networks": sorted((d.get("NetworkSettings", {}).get("Networks") or {}).keys()),
                    "working_dir": c.get("WorkingDir"), "user": c.get("User"), "cmd": c.get("Cmd"), "entrypoint": c.get("Entrypoint"),
                    "env_count": len(env), "env_sha256": hashlib.sha256("\n".join(env).encode()).hexdigest()[:16],
                    "tmpfs": sorted((h.get("Tmpfs") or {}).keys()), "shm_size": h.get("ShmSize"), "read_only_rootfs": h.get("ReadonlyRootfs"),
                    "mounts": sorted(f"{m.get('Type')}:{m.get('Destination')}" for m in d.get("Mounts") or [])}

        async def seal(self, trigger, cut=False, in_flight=None):
            async with self._seal_lock:
                if self.seal_state != "open":
                    return self._seal_rec
                rec = self._seal_rec
                t0 = time.time()
                rec.update(trigger=trigger, cut_at_budget=bool(cut), t_seal_unix=round(t0, 3))
                frozen = False
                try:
                    r = await self._run_docker_compose_command(["ps", "-q", "main"], check=False)
                    cid = ((r.stdout or "").strip().splitlines() or [""])[-1]
                    if not re.fullmatch(r"[0-9a-f]{12,64}", cid):
                        raise RuntimeError("the agent's container was not found")
                    self._seal_cid = cid
                    try:
                        rec["scoring_paths_before_pause"] = await self._present()
                    except Exception as e:           # informative only; the changed-path list below decides
                        rec["scoring_paths_before_pause"] = f"not read: {e}"[:200]
                    try:                             # /dev/shm is NOT carried by a snapshot: count and bytes (no names), so a non-empty one is flagged
                        r = await DockerEnvironment.exec(self, "find /dev/shm -xdev -type f 2>/dev/null | wc -l; du -sb /dev/shm 2>/dev/null | cut -f1", user="root", timeout_sec=30)
                        v = [int(x) for x in (r.stdout or "").split() if x.isdigit()]
                        rec.update(dev_shm_files=v[0] if v else None, dev_shm_bytes=v[1] if len(v) > 1 else None, dev_shm_not_empty=bool(v and v[0] > 0))
                    except Exception as e:
                        rec.update(dev_shm_files=None, dev_shm_bytes=None, dev_shm_not_empty=None, dev_shm_note=f"not read: {e}"[:200])
                    self.seal_state = "sealing"
                    rc, _, err = await _docker("pause", cid, timeout=60)
                    if rc != 0:
                        raise RuntimeError("pause failed: " + err.strip()[:200])
                    frozen = True
                    _PAUSED["now"] += 1; _PAUSED["peak"] = max(_PAUSED["peak"], _PAUSED["now"])
                    rec.update(stop_to_pause_s=round(time.time() - t0, 3), paused_at_once=_PAUSED["now"], paused_peak_in_process=_PAUSED["peak"])
                    flights = in_flight() if in_flight else []
                    rec.update(commands_in_flight=len(flights), in_flight=flights)
                    self.seal_frozen.set()           # commands in flight are given up by the relay from here on
                    rc, out, _ = await _docker("top", cid, "-eo", "pid", timeout=60)
                    rec["processes_frozen"] = max(0, len(out.strip().splitlines()) - 1) if rc == 0 else None
                    rec["agent_container"] = await self._inspect(cid)
                    t = time.time()
                    rc, out, _ = await _docker("inspect", "--size", "-f", "{{.SizeRw}}", cid, timeout=600)
                    layer = int(out.strip()) if rc == 0 and out.strip().isdigit() else None
                    rec.update(writable_layer_bytes=layer, size_s=round(time.time() - t, 3))
                    rc, out, _ = await _docker("diff", cid, timeout=600)
                    changed = [l[2:] for l in out.splitlines() if len(l) > 2] if rc == 0 else None
                    made = sorted(p for p in (changed or []) if any(p == s or p.startswith(s + "/") for s in self._seal_paths))
                    rec.update(changed_paths=None if changed is None else len(changed), scoring_paths_created=len(made), scoring_paths_created_roots=sorted({s for s in self._seal_paths for p in made if p == s or p.startswith(s + "/")}))
                    if changed is None:
                        raise RuntimeError("the list of changed paths could not be read")
                    if made:
                        rec["outcome"] = "agent created a scoring-side path"
                        self.seal_state = "invalid"
                        return rec
                    rc, root, _ = await _docker("info", "-f", "{{.DockerRootDir}}", timeout=60)
                    st = os.statvfs(root.strip() if rc == 0 and root.strip() else "/")
                    free = st.f_bavail * st.f_frsize
                    min_free = float(os.environ.get("HOUSHO_SEAL_MIN_FREE_GB", "10")) * 1e9
                    cap = float(os.environ.get("HOUSHO_SEAL_MAX_LAYER_GB", "6")) * 1e9
                    rec.update(free_disk_bytes_before_commit=free)
                    if layer is None or layer > cap or free - layer < min_free:
                        rec["outcome"] = "snapshot not possible (disk)"
                        self.seal_state = "failed"
                        return rec
                    image = "housho-seal/" + re.sub(r"[^a-z0-9_.-]", "-", self.session_id.lower())[:80] + ":" + uuid.uuid4().hex[:12]
                    t = time.time()
                    async with _sem():
                        rec["commit_wait_s"] = round(time.time() - t, 3)
                        t = time.time()
                        fail = os.environ.get("HOUSHO_SEAL_TEST_FAIL_COMMIT") == self._seal_trial.split("__")[0]
                        rc, out, err = (1, "", "failure injected by the test") if fail else await _docker(
                            "commit", "--change", f"LABEL {LABEL}=1 {LABEL}.job={self._seal_job} {LABEL}.trial={self._seal_trial}", cid, image, timeout=1800)
                        rec["commit_s"] = round(time.time() - t, 3)
                    if rc != 0:
                        rec["outcome"] = "snapshot failed: " + err.strip()[:200]
                        self.seal_state = "failed"
                        return rec
                    self._seal_image = image
                    rec["snapshot_image"] = image
                    st = os.statvfs(root.strip() if root.strip() else "/")
                    rec["free_disk_bytes_after_commit"] = st.f_bavail * st.f_frsize
                    t = time.time()
                    rc, _, err = await _docker("rm", "-f", cid, timeout=120)
                    if rc != 0:
                        raise RuntimeError("the agent's container could not be removed: " + err.strip()[:200])
                    frozen = False; _PAUSED["now"] -= 1
                    self._seal_cid = None
                    rec.update(terminate_s=round(time.time() - t, 3), agent_container_removed=True)
                    rec["removed"].append("container " + cid[:12])
                    t = time.time()
                    self._env_vars.prebuilt_image_name = image
                    await self._run_docker_compose_command(["up", *type(self).runtime().up_args])
                    self.seal_state = "sealed"
                    r = await self._run_docker_compose_command(["ps", "-q", "main"], check=False)
                    vcid = ((r.stdout or "").strip().splitlines() or [""])[-1]
                    self._seal_vcid = vcid
                    await DockerEnvironment.ensure_dirs(self, [self._seal_verifier_dir])
                    rec.update(verifier_container_start_s=round(time.time() - t, 3), verifier_container=await self._inspect(vcid))
                    a, v = rec["agent_container"], rec["verifier_container"]
                    rec["limits_equal"] = bool(a) and all(a.get(k) == v.get(k) for k in a)
                    rec["limits_differ"] = [k for k in a if a.get(k) != v.get(k)]
                    rec["outcome"] = "ok"
                    return rec
                except BaseException as e:
                    if self.seal_state != "sealed":
                        self.seal_state = "failed"
                        rec.setdefault("outcome", f"seal failed: {type(e).__name__}: {e}"[:300])
                    if not isinstance(e, Exception):
                        raise
                    return rec
                finally:
                    self.seal_frozen.set()
                    if self._seal_cid is not None and self.seal_state in ("invalid", "failed"):
                        rc, _, _ = await _docker("rm", "-f", self._seal_cid, timeout=120)     # nothing of the agent keeps running
                        rec["agent_container_removed"] = rc == 0
                        if rc == 0:
                            rec["removed"].append("container " + self._seal_cid[:12])
                            self._seal_cid = None
                    if frozen:
                        _PAUSED["now"] -= 1
                    rec["seal_s"] = round(time.time() - t0, 3)
                    self._write()

        async def stop(self, delete):
            try:
                if self._seal_cid is not None and self.seal_state != "open":     # a seal that died half-way: never unpause, remove
                    await _docker("rm", "-f", self._seal_cid, timeout=120)
                if self.seal_state in ("invalid", "failed"):
                    self._seal_starting = True       # let Harbor's own teardown calls through; there is no container left to reach
                vcid = getattr(self, "_seal_vcid", None)
                if self.seal_state == "sealed" and vcid:                     # what the verifier wrote, for the disk table (at its end: a file
                    try:                                                     # it deleted before is not seen; the slot's 5 s samples are)
                        t = time.time()
                        rc, out, _ = await _docker("inspect", "--size", "-f", "{{.SizeRw}}", vcid, timeout=600)
                        if rc == 0 and out.strip().isdigit():
                            self._seal_rec.update(verifier_write_bytes_at_end=int(out.strip()), verifier_size_s=round(time.time() - t, 3))
                            self._write()
                    except Exception:
                        pass
                await super().stop(delete)
            finally:
                if self._seal_image is not None:
                    rc, out, _ = await _docker("image", "inspect", "-f", '{{index .Config.Labels "%s.trial"}}' % LABEL, self._seal_image, timeout=60)
                    if rc != 0:                      # already gone with the project (`down --rmi local` of Harbor's stop)
                        self._seal_rec.update(snapshot_removed=True, snapshot_removed_by="compose down of the project")
                        self._seal_rec["removed"].append("image " + self._seal_image + " (with the project)")
                    elif out.strip() == self._seal_trial:                    # ours, by its label
                        t = time.time()
                        rc, _, err = await _docker("rmi", self._seal_image, timeout=600)
                        self._seal_rec.update(snapshot_removed=rc == 0, snapshot_remove_s=round(time.time() - t, 3))
                        if rc == 0:
                            self._seal_rec["removed"].append("image " + self._seal_image)
                    self._write()

    class SealedDockerEnvironment(_Seal, DockerEnvironment):
        pass

    try:
        from housho_netpool import PooledDockerEnvironment

        class SealedPooledDockerEnvironment(_Seal, PooledDockerEnvironment):
            pass
    except Exception:
        pass


def sweep(job, trial=None, dry=False):
    """Remove snapshot images (and stopped or paused containers made from them) that carry OUR label for this job
    (and trial). Nothing without the label is listed, let alone removed."""
    import subprocess
    f = [f"label={LABEL}=1", f"label={LABEL}.job={job}"] + ([f"label={LABEL}.trial={trial}"] if trial else [])
    args = [x for kv in f for x in ("--filter", kv)]
    removed = []
    for kind, ls, rm in (("container", ["ps", "-aq"], ["rm", "-f"]), ("image", ["image", "ls", "-q"], ["rmi", "-f"])):
        ids = sorted(set(subprocess.run(["docker", *ls, *args], capture_output=True, text=True).stdout.split()))
        for i in ids:
            if dry or subprocess.run(["docker", *rm, i], capture_output=True).returncode == 0:
                removed.append(f"{kind} {i}")
    return removed


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sweep"]); ap.add_argument("--job", required=True); ap.add_argument("--trial"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    print(json.dumps(sweep(a.job, a.trial, a.dry)))
