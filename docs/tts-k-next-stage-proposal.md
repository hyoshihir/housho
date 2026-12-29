# Next ablation stage: pre-registration text and design proposal (DOCUMENT ONLY; no run, nothing queued)

2026-12-29, lane test-time scaling. Two parts: (1) text to be registered before the next stage whatever its
size; (2) a design proposal for the owner, to be decided together with the GPU budget. Marks: MEASURED,
ARITHMETIC / SIMULATION, HYPOTHESIS. Nothing here changes a default, and no arm is run until the owner decides.

## 1. Pre-registration text (draft; becomes a protocol addendum before any slot of the stage is queued)

1. **Harness.** The stage runs on the sealed harness (`HOUSHO_SEAL=1`,
   `docs/tts-harness-verifier-isolation-design.md`): no scoring directory in the agent's container; at the end
   of the agent phase the container is frozen, snapshotted and removed; the verifier runs in a new container
   from the snapshot. Own development evaluation, not official.
2. **Old and new harness are never in one table.** No count, rate, verdict or secondary measure of this stage is
   pooled, differenced or tabulated side by side with K-Ia, the screen of addendum 4a or any earlier stage.
   K-Ia may be cited as the reason for a design choice, never as a baseline.
3. **Budget semantics change.** At the wall budget a command in flight is cut, not waited for (up to 90 s
   before). In K-Ia 7 sessions ran more than 5 s past the budget and 4 of them were solved (3 of those 4 on the
   comparison set's fix-ocaml-gc, 1 on mailman); such sessions end unsolved now. This is a DOWNWARD factor on
   solved counts under the new harness for that reason alone, the same for every arm by construction, and of
   unknown size. Every session records `cut_at_budget` and the command in flight; the number of cut sessions per
   arm and seed is reported beside every rate.
4. **Live-state class.** Tasks on the tag list (`results/tts/seal/live_state_by_tag.md`, rule and keywords of
   2026-12-29, untuned, with its known false positive and its known miss) are out of comparison sets and are
   reported apart. Beside every such exclusion: the number of tasks before and after, and the solved counts of
   the excluded tasks alone. For K-Ia this re-tabulation exists (10 -> 9 without mailman: K1 18, K3 20, K4 19,
   K4L 17 of 27; mailman alone 2, 3, 3, 1 of 3). A development task solved on record under the old harness and
   never in its first sessions under the new one is flagged to the owner, not silently kept.
5. **`/dev/shm` constraint.** A snapshot does not carry `/dev/shm` (MEASURED, T10). Every session records the
   file count and bytes under `/dev/shm` at the seal (no names); a session with a non-empty `/dev/shm` is
   FLAGGED in every table, and its task is listed. Known in advance, from our own recorded sessions only (180
   sessions, 20 tasks; `results/tts/seal/dev_shm_by_task.md`): a write form under `/dev/shm` in 2 sessions, both
   of mailman (already in the live-state class); the path is mentioned (for instance in the output of `df`) in
   23 sessions of 7 tasks. Not visible to that search: programs using shared memory without naming the path.
   The 67 development-pool tasks we never ran are UNKNOWN. A flagged session is not invalid by itself; whether a
   task's result depended on `/dev/shm` is not decidable by us without reading its verifier, which we do not do.
6. **Invalid and missing.** An agent-created scoring path makes the session invalid (class of its own); a
   snapshot that cannot be taken (disk guard, failure) is a missing value. Neither is a zero. Denominators are
   shown. The disk guard stays as long as the Docker root is short of space.
7. **Unchanged from K-Ia:** the registered rule and its three parts; the band on the reference arm's stage rate
   (30-70 %, else "not informative"); false-pass and power figures beside every interpretation; no pooled
   verdict before the stage is complete; readings (as run / adjudicated / strict); contamination check on every
   slot (a hit is now an anomaly by design); slot order rotated; start temperature recorded, cold starts marked;
   development and evaluation tasks separate; the 51 evaluation tasks untouched.
8. **Screening data are never stage data - enforced by the run log.** Every trial planned or run under the sealed
   harness is written to `results/tts/seal/trial_registry.jsonl` (task, arm, seed, harness, purpose = plumbing |
   screen | stage, slot, trial id) by the slot generator before a slot exists and by the slot itself at its end.
   Seeds come from disjoint ranges: plumbing 9000-9999, **screen 10000-19999, stage 20000-29999**. The generator
   refuses a slot whose seed is outside its purpose's range, a stage slot whose (task, seed) is registered as
   screening data, and a repeat of a registered trial; the report script refuses to tabulate a stage that holds a
   slot whose purpose is not "stage", a trial id that the registry holds with another purpose or not at all, or
   sealed and unsealed slots together (`scripts/tts_trial_registry.py`; `tests/trial_registry_test.py`, 20 checks).
9. **Concurrency is planned, not found out.** The session list and the concurrency of every slot are computed by
   `scripts/tts_disk_plan.py` when the slot is generated, from `results/tts/seal/disk_table.json`, and written
   into the slot record (`slot_plan.json`) with the table's SHA-256; a slot does not start with other tasks than
   planned or with less free disk than planned peak + guard + margin. Tasks whose planned peak does not fit alone
   are excluded in advance and listed (missing by design, not zeros).
10. **Planned against measured disk, every slot.** Each sealed slot writes `disk_record.json`: planned peak,
   measured peak (free space of the Docker root, 5-second samples) and their ratio, and per session the agent-layer
   bytes and the verifier-write bytes (the verifier's layer at its end) beside the planned values. Update rule,
   fixed before use: where a measured value of a task exceeds the value planned for it (table x 1.5, or the
   default), the table entry is set to the measured value; nothing else changes the table. Every update is logged
   (`results/tts/seal/disk_table_log.jsonl`: slot, task, old, new, table SHA-256 before and after); a slot whose
   measured peak exceeds its planned peak is logged too; a slot planned with an older table does not start if the
   new table puts it above its planned peak (`scripts/tts_slot_disk_record.py`; `tests/disk_record_test.py`, 15
   checks). The ratios are reported per slot with the results.

## 2. Design proposal (for the owner, with the budget question; amended 2026-12-29 after the owner's rulings)

**The limiting factor in K-Ia (MEASURED):** of the 10 tasks, 2 were solved by no arm at any seed and 3 by every
arm at every seed; 5 tasks carried all the contrast.

**Screening runs are selection data only.** A task enters the set because the reference arm solved it in exactly
1 of 2 screening runs. Counting those same runs as reference-arm data would be selection bias (they are 50 % by
construction, whatever the task's true rate). The stage therefore runs EVERY arm, the reference arm included,
on NEW seeds, and no screening session appears in any stage table.

**What the rule asks, in plain terms.** Supported = the treatment solves at least one sixth of all trials more
than the reference (and is not below it at any seed): +16.7 points whatever the size. With 36 trials per arm
+6 solved, with 48 trials +8: from a base of 50 % that is 66.7 %.

**Simulation** (`scripts/tts_k_next_sim.py`, redone with the screen simulated explicitly: candidates' true
rates drawn from a prior, two screening draws each, selection at exactly 1 of 2, then fresh stage draws for both
arms; 8,000 draws per cell; full table [results/tts/k/next_stage_sim.md](../results/tts/k/next_stage_sim.md)).
The first version of this note drew fresh stage trials for both arms as well (it did not reuse screening draws)
but modelled the selected tasks directly as Beta(2, 2); that is the "flat" row below and agrees with it. The
treatment adds the stated lift to every task's rate, capped at 0.98; "base -> lifted" is the mean solve rate of
the selected tasks that this means.

| Prior of the candidates' true rates | Share of screened tasks that enter | True rates of the selected: mean (10th-90th percentile) | Tasks x seeds | False pass | Power at +0.15 (base -> lifted) | at +0.20 | at +0.25 |
|---|---|---|---|---|---|---|---|
| flat, Beta(1, 1) | 33 % | 0.50 (0.20-0.80) | 12 x 3 | 6.3 % | 42 % (50 -> 65 %) | 59 % (50 -> 69 %) | 73 % (50 -> 73 %) |
| flat | 33 % | 0.50 | 24 x 2 | 4.7 % | 44 % | 65 % | 80 % |
| flat | 33 % | 0.50 | 24 x 3 | 1.5 % | 40 % | 64 % | 83 % |
| U-shaped, Beta(0.5, 0.5) | 25 % | 0.50 (0.16-0.84) | 12 x 3 | 5.8 % | 40 % (50 -> 64 %) | 57 % (50 -> 69 %) | 71 % (50 -> 73 %) |
| U-shaped | 25 % | 0.50 | 24 x 2 | 4.1 % | 43 % | 64 % | 79 % |
| K-Ia profile (20 % at 0.02, 30 % at 0.97, 50 % Beta(2.6, 1.4)) | 21 % | 0.61 (0.31-0.93) | 12 x 3 | 5.4 % | 37 % (61 -> 74 %) | 54 % (61 -> 78 %) | 68 % (61 -> 82 %) |
| K-Ia profile | 21 % | 0.61 | 24 x 2 | 3.9 % | 38 % | 57 % | 74 % |
| middle-heavy, Beta(3, 3) | 43 % | 0.50 (0.28-0.72) | 12 x 3 | 7.0 % | 43 % (50 -> 65 %) | 60 % (50 -> 70 %) | 74 % (50 -> 74 %) |
| middle-heavy | 43 % | 0.50 | 24 x 2 | 4.8 % | 46 % | 67 % | 83 % |

Read with the effect sizes beside them: a treatment that raises the selected tasks from 50 % to 69 % - more than
the 66.7 % the rule asks - still passes in only about 65 % of stages of 24 x 2; one that raises them to 60 %
passes in about a quarter. The spread of true rates among tasks selected at 1 of 2 is wide (10th-90th percentile
0.16-0.93 over the four priors); across the priors power at +0.20 for 24 x 2 is 57-67 % and the false-pass rate
3.9-4.8 %, so the conclusion does not hang on the prior. The model is simple (independent tasks, one lift for
all); it orders the options and does not predict an outcome.

**What reusing the screening draws would do** (the wrong procedure, simulated to size it; reference seeds 1-2 =
the screening runs): with the K-Ia profile, where the selected tasks' true mean is 0.61 and not 0.50, the
false-pass rate is 25.8 % instead of 3.9 % at 24 x 2 (15.7 % instead of 5.4 % at 12 x 3). With a symmetric prior
it is not inflated (2.3 % against 4.7 %). The direction depends on something we do not know; the procedure is
excluded.

**Tasks against seeds.** The rule's threshold grows with the number of trials, so more trials of any kind do
not by themselves raise power; 24 x 3 against 24 x 2 changes power by 1-3 points and costs half as much again.
What raises it is the share of tasks at a middle rate, which is what the screen selects.

**Task-selection rule, fixed in advance (does not use any K-Ia per-arm outcome):**

1. *Candidates, from declared configuration only:* the development pool (87 Terminal-Bench 2.0 tasks; none an
   evaluation task) minus the live-state list (8). By official agent limit (MEASURED from configuration):
   27 tasks with a limit of 1,800 s or more (13 train, 4 pilot, 10 ladder), 50 with 900-1,799 s, 2 below.
2. *Screen under the sealed harness:* every candidate, the reference arm only (the present default, K1's
   settings), two passes with two seeds. No task text is read.
3. *Selection:* a reward in both passes and solved in exactly 1 of 2. Tasks solved 0 of 2 or 2 of 2 are not
   added in the first instance; if the set is too small the owner decides, on the measured numbers, between
   adding 2-of-2 tasks that stalled and widening the pool. K-Ia's tasks go through the same screen and rule.
4. *The stage* runs all arms on new seeds; the band rule (30-70 % for the reference arm in the stage itself)
   decides whether it is informative.

**Recommended path (recorded as the owner ruled): A first, then B decided on A's measurement.**

* **A** needs no new permission beyond GPU time if restricted to the 17 train and pilot candidates; the 10
  ladder candidates need the owner's word (open point 3). It screens the candidates with an official limit of
  1,800 s or more and MEASURES the share that enters (simulated: 21-43 %, i.e. 6-12 of 27, or 4-7 of 17).
* **B** (tasks with a limit of 900-1,799 s at a per-task budget below 1,700 s; 50 more candidates) is decided
  afterwards, on the measured share and on the measured disk per task.

**GPU hours** (ARITHMETIC; 0.52 h per slot as in K-Ia; "planned" = concurrency per slot decided in advance from
the disk table, see the design note, section 8, and [results/tts/seal/disk_plan.md](../results/tts/seal/disk_plan.md)):

| | Slots | GPU h |
|---|---|---|
| A, screen of 27 candidates, two passes, six at once (not admissible at 28.8 GB free) | 10 | 5.2 |
| A, screen, planned at 28.8 GB free: pass 1 with unknown agent layers (default 4.3 GB: two at once), pass 2 with measured layers | 14 + 6 | 10.4 |
| the same with the layer default at the guard's cap, 6 GB | 26 + 6 | 16.6 |
| A, screen, planned at 60 GB free or more | 10 | 5.2 |
| A, stage: 6-12 tasks x 3 seeds x 3 arms (K1, K3, K4), six at once | 9-18 | 4.7-9.4 |

So option A is 10-15 GPU hours with enough disk and 15-26 with the disk as it is; the difference is disk, not
method. Which arms run is the owner's choice; K4L is not proposed again (below K3 at every seed in K-Ia; no
claim made).

**For the disk decision** (read-only listing, nothing removed): [results/tts/seal/docker_objects.md](../results/tts/seal/docker_objects.md).

**Open for the owner:** (1) GPU budget for A. (2) Disk: at 28.8 GB free the first screening pass runs two at
once. Docker's own summary on this host reports 39 GB of images and 28.9 GB of build cache as reclaimable; that
is the owner's to decide, nothing was deleted. (3) Whether the 10 ladder candidates may be screened. (4) Later,
with A's numbers: B, and tasks at a budget below 1,700 s.
