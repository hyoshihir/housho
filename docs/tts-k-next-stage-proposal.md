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

## 2. Design proposal (for the owner, with the budget question)

**The limiting factor in K-Ia (MEASURED):** of the 10 tasks, 2 were solved by no arm at any seed and 3 by every
arm at every seed; 5 tasks carried all the contrast. A third seed added 10 trials per arm of which 5 could not
differ.

**What the simulation says about tasks against seeds** (SIMULATION of the registered rule, count part and
"not below at any seed"; `scripts/tts_k_next_sim.py`, 20,000 draws per cell,
[results/tts/k/next_stage_sim.md](../results/tts/k/next_stage_sim.md); lift = points added to every task's solve
rate):

| Set | Tasks x seeds | False pass | Power at +0.15 | +0.20 | +0.25 |
|---|---|---|---|---|---|
| K-Ia-like composition (20 % never, 30 % always, 50 % between) | 10 x 3 | 3.3 % | 25 % | 36 % | 48 % |
| same composition | 24 x 2 | 0.9 % | 20 % | 33 % | 49 % |
| same composition | 36 x 2 | 0.1 % | 13 % | 27 % | 44 % |
| band-selected (screen: solved 1 of 2) | 10 x 3 | 7.7 % | 43 % | 57 % | 71 % |
| band-selected | 18 x 2 | 7.0 % | 47 % | 63 % | 78 % |
| band-selected | 24 x 2 | 4.3 % | 45 % | 64 % | 81 % |
| band-selected | 24 x 3 | 1.5 % | 41 % | 65 % | 83 % |
| band-selected | 36 x 2 | 1.5 % | 42 % | 67 % | 85 % |
| half band, half solved 2 of 2 in the screen | 24 x 2 | 3.3 % | 36 % | 53 % | 68 % |

Two things follow, and the second qualifies "more tasks". (a) The rule asks for a gain of one sixth of ALL
trials, so adding trials of the same composition does not raise its power - it lowers the false-pass rate and
leaves power about where it was. More tasks of K-Ia's composition would not help. (b) What helps is the
COMPOSITION: on tasks at a middle rate the same lift is twice as likely to pass. So the proposal is more tasks
*that carry contrast*, found by a screen, and then 2 seeds rather than 3 (24 x 2 against 24 x 3: power within
2 points, a third less GPU time). The simulated model is simple (independent tasks, one lift for all); the
figures order the options, they do not predict an outcome.

**Task-selection rule, fixed in advance (does not use any K-Ia per-arm outcome):**

1. *Candidates, from declared configuration only:* the development pool (87 Terminal-Bench 2.0 tasks; none an
   evaluation task) minus the live-state list (8). By official agent limit (MEASURED from configuration):
   27 tasks with a limit of 1,800 s or more (13 train, 4 pilot, 10 ladder), 50 with 900-1,799 s (30 train,
   2 pilot, 18 ladder), 2 below 900 s (not used). The ladder part's rule of 2026-12-20 ("development evaluation
   of runtime conditions; not used for choosing budgets") permits this use: budgets are not chosen on it.
2. *Screen under the sealed harness:* every candidate, the reference arm only (the present default, K1's
   settings), two passes with two seeds, six at once. Wall budget per task = min(1,700 s, its official agent
   limit - 100 s), the same in the screen and in the stage, the same for every arm. No task text is read.
3. *Selection:* a task enters the comparison set if it has a reward in both passes and was solved in exactly
   1 of 2. If fewer than the target number qualify, tasks solved 2 of 2 that stalled at least once are added in
   pool order. Tasks solved 0 of 2 are never added. K-Ia's tasks go through the same screen and the same rule;
   their K-Ia outcomes are not consulted. Selection on two runs regresses to the mean: the band rule (30-70 % for
   the reference arm in the stage itself) decides whether the stage is informative.
4. *The screen is not a result:* it is run on the reference arm only, enters no comparison, and its sessions are
   not reused as stage sessions.

Selecting on the reference arm's own outcomes is not neutral in one respect, stated: it picks tasks where the
reference arm is unstable, which is where any change of handling can show an effect in either direction.

**Size and GPU hours** (ARITHMETIC; a slot of six sessions took 0.52 h of script time in K-Ia, MEASURED on the
old harness; the seal adds seconds per session, MEASURED on test tasks only):

| Option | Candidates screened | Screen | Expected comparison set (HYPOTHESIS: 30-50 % of screened tasks fall in the band; K-Ia had 5 of 10) | Stage, per arm (2 seeds) | Stage for K1, K3, K4 | Total |
|---|---|---|---|---|---|---|
| A: limit >= 1,800 s only | 27 | 9 slots, 4.7 h | 8-13 tasks | 3-5 slots, 1.6-2.6 h | 4.7-7.8 h | 9-13 h |
| B: limit >= 900 s (recommended) | 77 | 26 slots, 13.5 h | 23-38 tasks; target 24, capped at 24 in pool order | 8 slots, 4.2 h | 12.5 h | 26 h |
| B with two arms only (K1, K3) | 77 | 13.5 h | 24 | 4.2 h | 8.3 h | 22 h |

Option A is cheap but, at 8-13 band tasks, sits near the first band-selected row of the table (power 57 % at
+0.20 with 3 seeds). Option B reaches 24 x 2 (false pass 4.3 %, power 64 % at +0.20, 81 % at +0.25) at about
twice K-Ia's cost; half of it is the screen, which is paid once and serves every later stage on this harness.
Which arms run is the owner's choice; K4L is not proposed again (below K3 at every seed in K-Ia, no claim made).

**Open for the owner:** (1) GPU budget: A (9-13 h), B (26 h), or B with two arms (22 h). (2) Whether tasks with
an official limit below 1,800 s may be used at a per-task budget below 1,700 s. (3) Whether the ladder part may
be screened. (4) The Docker root has 27 GB free; six concurrent real sessions' extra disk is being measured by
the one approved plumbing slot (addendum 5c) and decides whether six seals fit.
