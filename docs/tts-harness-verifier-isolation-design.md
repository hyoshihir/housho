# Design note: verifier isolation for the development-evaluation harness (FOR REVIEW; nothing implemented)

2026-12-29. Lane: test-time scaling (`tts-eval`). Status: **design only**. No code of this note exists, no run
has used it, stage K-Ia ran entirely on the present harness. Marks: MEASURED = read from our records or from the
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
* The 51 evaluation tasks are not run. Disclosure: to count configuration keys I read the `task.toml` of all
  89 definitions (limits, timeouts, image names; no task text, tests or solutions), which includes evaluation
  tasks; details were printed only for the 12 development tasks.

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
