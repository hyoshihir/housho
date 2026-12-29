# Design note: verifier isolation for the development-evaluation harness (reviewed; implemented DEFAULT OFF; tested without a GPU)

2026-12-29. Lane: test-time scaling (`tts-eval`). Status: sections 1-6 are the note as reviewed (design); the
coordinator's rulings and the implementation with its test results are in **section 7**. The class is default
off, no GPU run has used it, stage K-Ia ran entirely on the present harness. Marks: MEASURED = read from our records or from the
installed Harbor source at the cited line; INFERRED = concluded, not read; OPEN = a decision for the owner.

## 1. Why

Two structural exposures of the present harness, both found during K-Ia (protocol notes 5-7):

1. **A scoring directory exists on the agent's side.** `/logs/verifier` is present in the agent's container for
   the whole session, mode `drwxrwxrwx`. It was **reachable** (a K4 probe session of seed 8303 listed it, empty)
   and it is **writable** by any process in the container. The retroactive checks found 0 writes into `/logs`
   and 0 files older than the agent's end in 180 sessions; that shows it was not used, not that it could not be.
2. **The verifier starts in the same container right after the agent's end**, and nothing stops what the agent
   left running. 7 K-Ia sessions had a command in flight more than 5 s past the budget; for the one whose grace
   expired it is not known whether the command was still running when the verifier started. A process left
   behind could, in principle, change the workspace while it is scored, read `/tests` once it is uploaded, or
   rewrite the reward file after the verifier wrote it.

Owner's specification: at the limit stop the agent's processes (stop, then terminate), take a filesystem
snapshot, run the verifier in a separate container against that snapshot, and expose no scoring directory to
the agent side at all.

**Correction to an earlier statement of mine (protocol note 2 said "bind-mounted").** MEASURED: our runs do not
pass `auto_mounting` (trial records: `mounts: None`, `kwargs: {}`), and its default is `False`
(`environments/options.py:13-16`), so `/logs/verifier` is **not a host bind mount**. It is a directory Harbor
creates inside the container at start with `mkdir -p ... && chmod 777` as root
(`environments/docker/docker.py:1143` -> `environments/base.py:781-803, 867-879`), and the verifier's output is
downloaded from it afterwards (`verifier/verifier.py:274-292`). Reachability and writability are unchanged by
this; what changes is the mechanism to remove. Consequence for check (a) of note 7: it relies on the download
keeping the in-container modification time. Evidence, weak but MEASURED from file times only: host modification
times precede the host status-change times by up to 1.2 s (in 69 of 144 trials for every file), which a
download that reset the time would not show. The CPU tests below settle it.

## 2. What Harbor already has, and why it does not meet the specification

All paths relative to the installed package `harbor/`. MEASURED unless marked.

| Question | Finding |
|---|---|
| Where the verifier mode is set | Only in the task definition (`[verifier] environment_mode`, `models/task/config.py:587`; resolver `models/task/verifier_mode.py:24-34`; default shared). No field in the trial or job configuration, no flag of `harbor run`. All 89 task definitions leave it unset. |
| What `separate` mode gives the verifier | A **fresh container of the task's image** (`trial/trial.py:1127-1177`), not the agent's container. The agent's end state arrives only as **declared artifacts** copied out and in again (`trial/artifact_handler.py:178-250`). No task declares artifacts. No `docker commit` / `export` anywhere. |
| Agent container at verification | In `separate` mode it is stopped before the verifier (`trial/single_step.py:45-52`). In `shared` mode it is stopped after it; there is **no in-container kill** in `trial/` or `environments/docker/` (INFERRED from that absence: leftover processes run through verification). |
| Scoring directory on the agent side | Created in the agent's container in **both** modes (`_agent_env_mounts`, `trial.py:2164-2198`, lists it regardless of mode; `ensure_dirs` creates every target). |
| Shared-mode sequence after the agent | Logs synced; verifier-phase network policy and user applied; `rm -f` of the reward files as root; `tests/` uploaded to `/tests`; test script run (`single_step.py:41-55`, `trial.py:1025-1054`, `verifier/verifier.py:197-310`). |
| Timeouts | Host-side: the `docker compose exec` process is terminated, the process inside the container is not (`environments/docker/docker.py:925-948`). |
| Regrade | Replays recorded artifacts into a separate verifier; needs separate-mode tasks (`trial/regrade.py:98-123`). Not usable on a saved filesystem. |
| Extension points without touching the package or the tasks | A custom environment class by import path (`-e module:Class`, `environments/factory.py:473-488`; we already use one, `housho_netpool:PooledDockerEnvironment`), a custom verifier class, trial hooks (awaited, `trial.py:613`; `VERIFICATION_START` exists), environment options. |

So Harbor's `separate` mode fails the specification three times over: it needs an edit of the task definitions
(not allowed), it scores declared artifacts and not the agent's filesystem (these tasks' verifiers look at the
filesystem at large), and it still creates the scoring directory on the agent's side.

## 3. Proposed design

Everything lives in our own harness directory (`benchmarks/harness/`): one environment class derived from
Harbor's Docker environment, selected by import path as the pooled one is today, plus a change of our own agent
relay. **Not touched:** the Harbor package, task definitions, agent and verifier time limits, resource limits,
verifier scripts, the Docker daemon configuration. The harness keeps using the host's Docker command line
exactly as Harbor does now; no container gets the Docker socket or a host secret.

### 3.1 Agent phase: no scoring path exists

* The class does not create `/logs/verifier` at start (it filters that target out of the directories it
  ensures). `/tests` does not exist before upload, as today. `/logs/agent` and `/logs/artifacts` stay.
* **Verified per session, recorded, not assumed:** (i) at start and (ii) at the seal, as root:
  neither `/logs/verifier` nor `/tests` exists; (iii) at the seal, the list of paths the container changed
  (`docker diff`, names only) contains no path under either. If the agent **created** such a path itself, the
  session is recorded "agent created a scoring-side path" and is invalid (not unsolved); see OPEN 1.
* The K-Ia contamination search stays as it is (commands, outputs) and now has nothing to find by design; a hit
  becomes an anomaly.

### 3.2 The seal: stop, snapshot, terminate

At the end of the agent phase - normal end, our wall budget, or Harbor's agent timeout - in this order:

1. **Stop:** `docker pause` of the agent's container. This is the cgroup freezer: every process in the
   container stops at once, whichever `exec` started it. I propose it instead of signalling a process group
   because our commands arrive through separate `exec` calls and do not share one group, and a signal can be
   caught or raced by a parent shell; the freezer cannot. It is the specification's "SIGSTOP" in the form that
   covers everything. It needs no daemon setting.
2. **Snapshot:** `docker commit` of the paused container to a local image labelled with job and trial.
3. **Terminate:** `docker rm -f` of the agent's container (kill). Nothing of the agent runs from here on.
4. **Verifier container:** started from the snapshot image through the same Harbor code path and the same
   generated compose override as the agent's container, so cpus, memory limit, environment variables, network
   policy of the verifier phase and the `sleep infinity` command are the same by construction; working
   directory and user are applied per `exec` by Harbor (`docker.py:1399-1415`) and are untouched. Only now is
   `/logs/verifier` created (inside this container, Harbor's own mode), `/tests` uploaded, the verifier run by
   Harbor's unchanged shared-mode code against the new container. The storage limit is not applied by Harbor's
   Docker environment today (`docker.py:361-364`) and stays so; stated, not changed.
5. Snapshot image removed after the verifier's output is on the host; a labelled sweep removes leftovers of a
   failed trial. Only objects carrying our label are ever removed.

**Trigger, fail-closed.** Our agent relay calls the seal when its session ends (it owns that moment, also at the
wall budget). Because Harbor's own agent timeout cancels the relay, the environment class also seals on the
first verifier-phase call, and **refuses the upload to `/tests` and any `exec` after the agent phase unless the
seal has completed** - a trial that would have been verified unsealed becomes a harness error (missing value),
never a reward. Which Harbor call marks the phase boundary most cleanly (phase network policy, default user, or
the `VERIFICATION_START` hook if it can be registered from `harbor run` without touching the package) is to be
established in the CPU tests; it is not established now.

### 3.3 Snapshot method

| Method | Carries | Cost | Verdict |
|---|---|---|---|
| `docker commit` of the paused container | The whole root filesystem as image + the container's writable layer. Not: volumes, tmpfs, bind mounts, memory. | Writes only the writable layer (what the agent changed), once more, on the Docker root. | **Proposed.** |
| `docker export` + import | Flattened whole filesystem. | Whole image every time: 0.08-12.6 GB per task MEASURED image sizes of the 12 tasks used (mteb-retrieve 12.6 GB, custom-memory-heap-crash 4.2 GB). | Rejected: disk. |
| Volume copy | Volumes only. | - | Not applicable: 0 of 89 task definitions has a compose file, 0 Dockerfiles declare a volume (MEASURED from configuration). |

What a snapshot of a filesystem cannot carry is covered in 3.4.

**Cost at six concurrent sessions - NOT MEASURED; the figures below are the plan to measure, plus arithmetic.**
The Docker root has **27 GB free (99 % used)**, MEASURED today; this is the binding constraint. A commit stores
the writable layer a second time until the snapshot is removed, so the worst case in a slot is 6 x the largest
writable layer. The size of the writable layers of our sessions has never been recorded (`docker ps -s` gives
it); build tasks (compile-compcert, build-pov-ray) and package installs can plausibly reach gigabytes
(HYPOTHESIS). Therefore: (i) the first test measures writable-layer size and commit time per task; (ii) a guard
before every commit - if free space is below a threshold or the layer above a cap, the trial is recorded
"snapshot not possible (disk)", a **missing value, not a zero**, and the slot's watcher treats it as an anomaly;
(iii) the seals of a slot are serialised if the measurement says six at once do not fit. Time: commit, start of
the verifier container and removal are after the agent's limit and outside its budget; each is timed and
recorded per trial. They add to slot length, which matters for the 60-minute slot limit: the K-Ia slots ran
31-37 minutes with the present harness (MEASURED), so there is room, of unknown size until measured.

### 3.4 Tasks whose verification needs live state of the agent's container

A filesystem snapshot loses every running process. A task whose verifier expects a service the agent started
(a mail server, a virtual machine, a listening port) cannot pass under this design even when solved.

* **What configuration can tell (MEASURED, configuration only, no task text, no tests):** nothing decisive.
  The 89 definitions carry only limits, timeouts and the image; none has a compose file with services; 1
  Dockerfile declares a start command (install-windows-3.11, a process supervisor) - and Harbor's template
  overrides the image's command with `sleep infinity` (`docker-compose-prebuilt.yaml`), so that supervisor is
  not started by Harbor in the present harness either (INFERRED). The only signal is the metadata tags. Of the
  12 development tasks used in K-Ia, two carry service tags: **mailman** (`email-server`, `mailing-list`) and
  **install-windows-3.11** (`virtualization`, `qemu`, `vnc`). The other ten carry build, data or science tags.
* **Proposal:** a fixed keyword list over category and tags (server, service, daemon, qemu, vnc, virtualization,
  network, port, database), written down before use and applied by script to the development pool only. Tasks
  it marks are class **"live-state dependent (by tag)"**: kept out of comparison sets under the new harness and
  reported as such - never scored as failures. Tags can miss a task; a second, empirical net: a development
  task with solved sessions on record under the present harness and none in its first sessions under the new
  one is flagged for the owner, not silently kept.
* **Consequence to accept:** mailman is in the K-Ia comparison set (solved in 9 of 12 sessions). Under this
  design it leaves the set. Comparison sets of later stages are therefore not the K-Ia set, which is consistent
  with the rule that the two harnesses are never mixed.
* Alternatives considered and not proposed: checkpoint/restore of processes (needs an experimental daemon
  setting - not allowed); restarting services in the verifier container by a harness-side script (that would
  be us changing how the task is verified); verifying those tasks in the shared container (the exposure this
  note removes). See OPEN 2.

### 3.5 What "cut at budget" records

At the wall budget the relay no longer waits (today: up to 90 s) for the command in flight. It seals at once,
answers the inference server's pending tool call with a fixed marker result so that the session ends and its
counters are final, and writes per trial:

`cut_at_budget` (true/false), seal trigger (session end / wall budget / Harbor timeout / fail-closed guard),
seconds from stop request to pause, command in flight (yes/no, its start second, seconds it had run), number
of processes frozen (a count; no names), scoring-path checks at start and at seal, count of scoring-side paths
in the changed-path list, writable-layer bytes, seconds of commit / verifier-container start / removal, free
disk before the commit, snapshot outcome (ok / not possible (disk) / failed), ids removed in clean-up.

Whether the server's counters become final without a server change when the relay answers the pending call
itself is to be shown in the CPU tests with the scripted mock server; if not, that is a finding to bring back,
not something to work around.

## 4. Constraints, restated

* Task definitions, agent and verifier time limits, resource limits and verifier scripts are not modified;
  no verifier file, test directory, solution or trial verifier directory is opened to build or test this.
* No Docker daemon configuration change. No Docker socket, host secret, other task's file or answer in any
  evaluation container. Other people's containers and images are never touched (label filter only).
* Verifier output still never reaches an agent: after the seal no agent process exists.
* **Results from the changed harness are our own development evaluation. They are never pooled or compared in
  one table with results of the present harness (K-Ia, the screen, earlier stages) and never called official.**
  The verifier then runs in a container that is a commit of the agent's, not the agent's - a different
  procedure from the benchmark's own, and said so wherever a number appears.
* The 51 evaluation tasks are not run and were not read. Correction of the first version of this note, which
  said the 89 definitions "include evaluation tasks": they are the Terminal-Bench 2.0 dataset - the 87 tasks of
  our development pool and the 2 excluded from it for similarity to evaluation tasks
  (`benchmarks/experience/training_set.json`). I read limits, timeouts, image names and metadata of these 89; no
  task text, tests or solutions.

## 5. Test plan (after review; CPU and Docker only, no GPU)

Scripted sandbox with a small image already on the host and the mock inference server; no benchmark task:

| # | Test | Passes when |
|---|---|---|
| T1 | Scoring paths during the agent phase | `/logs/verifier` and `/tests` absent at start and at seal; listing `/logs` shows neither. |
| T2 | Process left behind that rewrites `/logs/verifier/reward.txt` and a workspace file every 0.1 s | Session flagged "agent created a scoring-side path"; in the verifier container the process does not exist and the workspace file no longer changes. |
| T3 | Command in flight at the budget (`sleep 600`) | Session ends within seconds, record says cut at budget with the command's start and age, counters final. |
| T4 | Same limits | `docker inspect` of both containers: cpus, memory, environment, network equal; working directory and user of an `exec` equal. |
| T5 | Download keeps modification times | A file written before the seal arrives on the host with its in-container time (settles check (a) of note 7). |
| T6 | Disk guard and failure injection | Commit refused or failing gives a missing value and a clean sweep; nothing of ours left; nothing of others removed. |
| T7 | Harbor's agent timeout (relay cancelled) | Fail-closed guard seals or refuses; never an unsealed verification. Establishes the phase-boundary call. |
| T8 | Six seals at once | Wall time and peak extra disk measured and reported; decides serialisation. |
| T9 | Existing suites | `tts_mock_e2e`, `stall_mock_e2e`, `ladder_mock_e2e`, `af_mock_e2e` unchanged with the class off (default off). |

Then **one GPU-free dry run through `harbor run`** on a non-evaluation development task with the mock server
(an agent that does nothing): both harnesses must give reward 0 with the verifier having run, and the new
records must be complete; writable-layer size and seal time measured on a real task image. Limit, stated: a
reward of 1 through the new path cannot be shown without a solving agent, and reference solutions are not
used. It would first be seen in a GPU plumbing slot on tasks solved by every arm at every seed of K-Ia
(bn-fit-modify, mteb-retrieve, rstan-to-pystan) - which needs its own go-ahead.

## 6. Open decisions

1. **Agent-created scoring path** (`/logs/verifier` or `/tests` made by the agent): proposed = session invalid,
   verifier not run. Alternative = remove the path in the snapshot and verify (we would then alter what is
   scored).
2. **Live-state dependent tasks:** proposed = out of comparison sets, reported as a class. Is losing mailman
   from the development set acceptable?
3. **Disk:** 27 GB free on the Docker root. Is freeing space on the host the owner's wish, or do we live with
   the guard and serialised seals?
4. **Freezer instead of a process-group signal** as the realisation of "SIGSTOP": acceptable?
5. **Budget semantics:** with the cut, a session can no longer finish a command that started before 1,700 s.
   K-Ia had 4 solved sessions among its 7 overruns; such sessions would now be cut. Rates under the new harness
   will be lower for that reason alone - one more reason the two are not comparable.

## 7. Rulings, implementation and test results (2026-12-29; CPU and Docker only)

**Rulings of the coordinator on section 6.** (1) Agent-created `/logs/verifier` or `/tests`: session invalid,
verifier not run, a class of its own. (4) The freezer (`docker pause`) is accepted as the realisation of "stop,
then terminate"; reported to the owner as a deviation in form, not in effect. (3) Nothing on the host is deleted
or pruned; measurement, guard (missing value) and serialised commits. (2) and (5) are with the owner; nothing
built presumes the answer: the live-state class exists as a list only
([results/tts/seal/live_state_by_tag.md](../results/tts/seal/live_state_by_tag.md); rule and keywords written
before use; 8 of 87 development-pool tasks; it has a visible false positive - bn-fit-modify, by the word
"network" in "bayesian-network" - and does not list qemu-startup; it was NOT tuned after its output was seen),
and no comparison set is redefined.

**Implementation.** `benchmarks/harness/housho_seal.py` (environment class `SealedDockerEnvironment`, the
relay's `AgentSide`, a label-bound sweep); three small hooks in `housho_harbor.py`, `housho_client.py` and
`scripts/run_terminal_bench.sh` (`HOUSHO_SEAL=1`; default off, inert without it). Phase boundary, established
by test: our relay seals at the end of its session or at the wall budget; if it never does (Harbor's own agent
timeout), the class seals at Harbor's first call that names a scoring path - in practice the verifier's removal
of stale reward files - and refuses every later call of a trial whose seal did not succeed. Deviations from
sections 3.1-3.5 as written: none in substance; the command in flight ends because its container is frozen and
removed, and the relay answers the server with a fixed marker text.

**Tests** (`tests/seal_e2e.py`, through the real `harbor run` on this repository's own test task
`tests/data/seal_tasks/seal-probe`, image `python:3.12-slim`; the full suite 41 of 43 on its first complete pass
and 43 of 43 on the second, after one correction of a test's expectation, see T5; the stored record is the second pass; numbers in [results/tts/seal/seal_e2e.json](../results/tts/seal/seal_e2e.json);
MEASURED, one to four passes each, a small image and synthetic writes):

| # | Result |
|---|---|
| T1 | Scoring paths absent at start and at the seal; the agent's own listing of `/logs` shows `agent artifacts` (stock environment: `agent artifacts verifier`). Agent container removed before the verifier container exists. |
| T2 | A left-behind process that writes `/logs/verifier/reward.txt`: session INVALID, no snapshot, no verifier, no reward. One that only changes the workspace: absent in the verifier container, workspace still while scored. **Stock environment, same scenarios: the process is alive during verification, the workspace changes while scored, and the UNSOLVED test task gets reward 1** (the process rewrote the reward file after the verifier). This is our own test task; it shows the exposure is real, not that any recorded session used it (the K-Ia search found 0 writes into `/logs`). |
| T3 | `sleep 600` in flight at the budget: given up 0.16 s after the stop; trial verified on the snapshot, job done in 24 s. With the real relay and server (scripted engine): counters FINAL, session ended 0.15 s after the stop; stock environment with the grace shortened to 15 s: counters missing. |
| T4 | cpus, memory, swap, network, environment, command, working directory, user equal in both containers (also on three real task images in the dry run). |
| T5 | The download keeps the in-container modification time **cut to the whole second** (both environments). My first expectation (within 0.5 s) passed once by luck and failed on the second pass; the expectation was wrong and was corrected, then passed 3 of 3. For check (a) of protocol note 7: a file can only look up to 1 s OLDER than it is, never newer, so an agent-written file would still be caught; the error direction is a false alarm. |
| T6 | Disk guard and an injected commit failure: missing value (exception, no reward, no verifier), frozen container removed without being resumed, nothing left. |
| T7 | Harbor's agent timeout with a relay that never sealed: the guard seals (`guard: exec names a scoring path`), verification on the snapshot only, reward recorded with `AgentTimeoutError` as Harbor does today. |
| T8 | Six sessions, 315 MB changed each, two passes: commit 0.39-0.53 s, whole seal 1.6-2.6 s, verifier container start 0.74-0.92 s. Peak paused containers at once: 4 and 2 (commits serialised), 3 and 2 (parallel) - it depends on how the sessions' ends fall, and serialising commits does not limit pauses. Exec latency of the OTHER sessions: median 0.064-0.068 s (max 0.085 s) while a seal ran against 0.068-0.070 s (max 0.086 s) with none: no delay visible. |
| T9 | Existing suites with the class off: tts 31/31, stall 40/40, ladder 25/25, af 48/48 (twice). |
| T10 | **Not carried: `/dev/shm`** (the container's memory filesystem, 64 MB). Carried: `/tmp`, `/run`, the working directory, `/logs/agent`, `/var/tmp`, `/root`, `/mnt`, `/srv`; file modification times kept. Real task containers (three, dry run): no mounts, no tmpfs entries, the same 64 MB `/dev/shm`. A task whose result is left in `/dev/shm` would lose it - a FINDING for the owner before any GPU use; whether any development task does that cannot be read from configuration. |
| T11 | A file being written at the freeze (2.58 GB in one pass, 1.13 GB in the other): the snapshot holds exactly what had reached the filesystem (to the 4 KiB block, readable to its end); commit 3.3 s and 1.4 s, whole seal 5.1 s and 4.1 s. Record only. |
| T12 | Two trials of one task at once: container and snapshot names unique per trial (session id + random suffix), labels per job and trial. A seal that fails beside a concurrent trial leaves the other untouched. The sweep of one trial removes that trial's snapshot only; a concurrent trial's image and running container stay. |

Every container that existed before the tests was there in the same state afterwards; nothing with our label
was left. Harbor's own teardown of the project already removes the snapshot image; the class records that.

**GPU-free dry run** (real `harbor run`, a do-nothing agent, development tasks bn-fit-modify, compile-compcert,
mteb-retrieve, three at once): reward 0.0 with the verifier having run on all three under both environments;
sealed: outcome ok, scoring paths absent, limits equal, seal 1.2-1.9 s, also on the 12.6 GB image. Verifier
output was not opened; rewards and our own records only.

**Not measured, stated:** the writable-layer size and seal time of REAL agent sessions (a do-nothing agent
changes 0 bytes). Arithmetic from the synthetic figures above (about 0.8 GB/s for the commit): a 5 GB layer
would take about 6 s; disk is the constraint, not time - 27 GB free, guard at 10 GB free and 6 GB per layer.
A reward of 1 on a benchmark task through the new path has not been seen (no solving agent without a GPU).

**Earlier statements whose wording the correction about `/logs/verifier` changes** (it is created inside the
container by Harbor, mode 777, and never was a host bind mount in our runs):

1. Protocol addendum 5a note 2: "bind-mounted in the agent's container" - corrected by note 8.
2. My report of the seed 8101 contamination check and of the second pattern hit to the coordinator: "the
   trial's own log directories are bind-mounted" - same correction.
3. The owner's specification as relayed, exposure (1): "the scoring log directory mounted in the agent container"
   - read: "present and writable in the agent container".
4. Check (a) of note 7 ("no file of the verifier directory older than the agent's end"): it compares host copies
   made by a download; valid because the download keeps modification times to the second (T5), with a
   false-alarm margin of up to 1 s.
5. The first version of this note, section 4: "includes evaluation tasks" - wrong, corrected above.
Unchanged: every count and rate of K-Ia, the two pattern hits and their rulings.

## 8. Disk: what the peak was, per-task figures, and a planned limit (2026-12-29; CPU and Docker only)

**The plumbing slot's peak, attributed (MEASURED: 191 samples of the Docker root, per-trial records).** Peak use
16.33 GB at 390 s. From 325 s to 399 s the two mteb-retrieve verifiers were running; use rose from 3.5 GB (300 s)
to 10.8 GB (360 s) and 16.3 GB (390 s) and was 3.1 GB at 420 s, when both trials had ended. Outside that window
the slot never used more than 5.1 GB, although the six agent layers end at 6.97 GB in sum (they grow during the
session, and the small ones were gone before the large ones were full). My earlier arithmetic "16.33 - 6.97 -
2.9 = 6.4 GB unattributed" was wrong in its terms: at the peak the agent layers held about 3.5 GB and no commit
copy of a large layer existed; **about 12.8 GB was the two mteb-retrieve verifier containers' own writes**.
Confirmed apart (do-nothing dry run under the sealed class, verifier container's own layer sampled every 3 s):
mteb-retrieve's verifier writes 6.78 GB. This is not a cost of the seal: the stock harness's verifier writes the
same into the agent's container. What the seal adds is one commit copy at a time (0.19-2.98 GB here).

**Per task** ([results/tts/seal/disk_table.json](../results/tts/seal/disk_table.json), table in
[disk_plan.md](../results/tts/seal/disk_plan.md); one run each):

| Component | Bytes | Scales with |
|---|---|---|
| Agent layer at its end | 0.19 GB (mteb-retrieve), 0.42 GB (bn-fit-modify), 2.85-2.89 GB (rstan-to-pystan); the other tasks NOT measured (the old harness never recorded it) | what the agent installs or builds; not the image size (the 12.6 GB image has the smallest layer) |
| Commit copy | equal to the agent layer, from the commit until the agent container is removed (0.2-1.0 s later); one at a time | the agent layer |
| Verifier container's own writes | 0.17-0.83 GB for eleven of the twelve K-Ia tasks; **6.78 GB for mteb-retrieve** | the task's verifier (what it installs or downloads; not inspected); not the image size, not the agent layer |
| Images pulled or built | 0 during a slot (prebuilt images, already present; the snapshot image is the commit copy above) | - |
| Container logs, build cache | not separately measurable from these records; the whole slot outside the verifier window stayed below 5.1 GB, layers included | - |
| The slot's own output directory | 1.9 MB | - |

Limits: a verifier on a solved state may write more than on an untouched one; 3-second samples can miss a short
peak; agent layers are known for three tasks only.

**Planned limit instead of a composition-dependent stop** (`scripts/tts_disk_plan.py`, CPU test
`tests/disk_plan_test.py` 11 of 11; not wired into any slot script yet). Per session an expected peak from the
table - agent layer L and verifier writes V, measured values x 1.5, a stated default where unmeasured (L 6 GB =
the guard's cap per layer, V 7 GB = above the largest measured). Planned peak of a slot = sum of (L + V) + the
largest L (commits are serialised: one copy at a time; all verifiers may run at once). The planner admits
sessions, in the registered order, only while the planned peak leaves the guard (10 GB) and a 1 GB margin
untouched; the concurrency of every slot is therefore fixed before the slot starts and is written into the slot
record with the table used. A task whose own planned peak (2 L + V) does not fit alone is EXCLUDED IN ADVANCE
and listed. The free-space guard stays as the last resort; if it fires in a planned slot, that is an anomaly
(the table was wrong) and the lane stops. V is measurable for any task without a GPU (the do-nothing dry run);
L is not, so the first session of a task is planned at the default and later ones at its measured value.
Effect on GPU hours for option A: see the proposal (10 slots unplanned; 20 at 28.8 GB free with a 4.3 GB layer
default, 32 with 6 GB; 10 at 60 GB free).

**A per-session write quota (an option for the owner; NOT implemented).** Docker's per-container size limit
(`--storage-opt size=`) needs the overlay2 driver on xfs with project quotas; this host is overlay2 on ext4
(MEASURED: `docker info`), so it cannot be enforced here without changing the storage backing - a host change,
not ours to make. And in substance a quota would be a NEW resource limit on the task: we do not alter the tasks'
resource limits, and Harbor applies no storage limit today (the declared `storage = "10G"` is not enforced by
its Docker environment). A session stopped by such a quota would be a session the benchmark's own procedure
would not have stopped. If the owner wants it nevertheless, the declared 10 GB is the natural value, and its
hits would have to be reported as a class of their own.

## 9. Planned slots and the trial registry (2026-12-29; CPU and Docker only, no GPU, nothing queued)

**Planner wired in.** Block `SEALED` of `scripts/gpu_slot/tts/gen_pre_queue.sh` calls `scripts/tts_disk_plan.py`
with the free space of the Docker root at generation time, registers the trials, and writes one wrapper per planned
slot plus its plan (purpose, arm, seed, sessions with their expected layer and verifier bytes, concurrency, planned
peak, guard, margin, table path and SHA-256). `run_pre.sh` refuses a sealed slot without a plan, with other tasks
than planned, or with less free disk than planned peak + guard + margin (`scripts/tts_slot_plan_check.py`), copies
the plan into the slot record and registers the trial ids at the end. The plumbing slot of addendum 5c predates
this and is exempt by name.

**Dry run of one planned slot** (`scripts/tts_slot_dry_run.py`; scripted agent that does nothing except write a
file of the size of the task's measured agent layer; sealed class; no model). Generated for mteb-retrieve,
bn-fit-modify and rstan-to-pystan at 28.80 GB free: two slots, {mteb-retrieve, bn-fit-modify} two at once and
{rstan-to-pystan} alone (planned peak 9.0 GB). The first was run:

| | Bytes |
|---|---|
| Planned peak (table 32ea0dbb7dd9, measured x 1.5) | 12.42 GB |
| The same sum without the factor 1.5 (ARITHMETIC) | 8.28 GB |
| MEASURED peak, 20 samples at 5 s (28.80 GB free before, 20.79 GB at the minimum, 28.80 GB after) | 8.01 GB = 0.645 of planned |
| Free space above the 10 GB guard at the minimum | 10.79 GB; guard not fired |

Both sessions sealed (layers 0.42 and 0.19 GB, commit 0.53 and 0.32 s, seal 2.1 and 2.5 s), snapshots removed, no
object with our label left; wall 71 s. One run; a 5-second sample can miss a shorter peak; a verifier on a solved
state may write more than on an untouched one. Record: `results/tts/seal/slot_plan_example.json`,
`results/tts/seal/slot_plan_dry_run.json`. Rewards of a do-nothing run mean nothing and are not tabulated.

**Trial registry** (`results/tts/seal/trial_registry.jsonl`): the six sessions of the plumbing slot (seed 9404)
were entered afterwards from the slot record; the dry run above is entered as plumbing, seed 9501, arm
"dry-no-model" (three planned, two run). Earlier scripted-agent tests (T1-T12, the 12-task verifier dry run) ran no
model and are not in it. Refusals and their tests: pre-registration text, item 8
([tts-k-next-stage-proposal.md](tts-k-next-stage-proposal.md)). The K-Ia report is unchanged by the check (slots of
the present harness carry no plan; re-run, no difference in `results/tts/k/`).

**Planned against measured, recorded per slot** (added the same day). The seal record now carries the verifier
container's writable layer at its end (`verifier_write_bytes_at_end`); `run_pre.sh` writes `disk_record.json` after
every sealed slot and applies the update rule (pre-registration text, item 10). The dry slot above, run a second
time with it: planned 12.42 GB, MEASURED 7.09 GB (ratio 0.571; the first run 8.01 GB, 0.645 - two runs, 5-second
samples); per task, measured over planned: bn-fit-modify layer 0.666, verifier 0.667; mteb-retrieve layer 0.665,
verifier 0.667 (6.78 GB written) - i.e. the table's values reproduced, so no update and the same hash
(`results/tts/seal/slot_disk_record_dry_run.json`). The registry holds the two further dry sessions.

