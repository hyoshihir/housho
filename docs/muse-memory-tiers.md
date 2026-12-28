# Three-tier memory and the evaluation of recall (owner instruction set L, 2026-12-28)

Development work on `muse-int`. No evaluation task and no verifier file is used anywhere here; the unused
evaluation set stays untouched until the final evaluation. Official sampling in every model run.

## 1. Conditions and names

| set L | option | earlier name in this repository |
|---|---|---|
| A whole re-summary | `digest_layout` unset (default) | A, "present" |
| B append-only | `digest_layout: append` | B |
| C external memory | `digest_layout: external` | **E** in `docs/muse-reprefill-study.md` section 5 and in the slots `3zzj3` (`muse_dl_E_p8`) |
| D three-tier hybrid | `digest_layout: hybrid`, `wm_budget: N` | new |

(The earlier "C differential" and "D checkpoint + log" of that section were recorded as negative and not built;
they are not the C and D of this table.) All options default off; `stable_prefix` and `memory_tools` are needed.

## 2. Hybrid layout (built; reuses the memory store, the memory tools, the stable part)

* **L3 external memory**: the existing store. Every step is archived whole under its #address (complete tool
  output, the agent's text and calls, file changes, errors); `mem_read`, `mem_prev` / `mem_next`, `mem_search`
  (word search, no embeddings) fetch it. Nothing new.
* **L2 episodic index**: the append-only activity log of the stable part, typed. The runtime writes one line per
  step without any model call: `[tried] <step> -> <exit status and first output line> (#address)`, `[result]` for
  a test or build outcome, and `[correction of #N] ...` when the same step ends differently than its last record
  (a new line that names the record it supersedes; no line is ever edited). The agent adds `[fact]`, `[rejected]`
  and `[correction of #N]` lines with the tool `mem_event` (declared in this layout only); what it generates for
  that is counted like any generated token. The index only grows, so a compaction reuses system + the whole
  previous index. (The log's existing restart rule - past 3/5 of the budget in characters it restarts from its
  newer half, one full evaluation - is unchanged.)
* **L1 working memory**: written last and again at every compaction, bounded by `wm_budget` tokens: the runtime
  state with the agent's notes (`set_notes`: goal, hypotheses, open problems, constraints, next action) and the
  newest steps that fit. The current request is in the stable header. No model call produces any of it.
* Not in this version: an automatic extraction of hypotheses from the agent's text (would need inference); they
  enter the index only when the agent records them.

CPU checks (`tests/digest_recall_test.cpp`, scripted engine, real runtime; ALL PASS): every compaction after the
first reuses system + the whole index; the index line of a step carries its #address; a repeated step with another
outcome becomes a correction line naming the superseded record while the old line stays; an agent-recorded
rejected hypothesis is a typed line with its own #address; `mem_read` restores a planted result byte-equal; the
rewritten part follows the budget (266 tokens at 512, 1,359 at 2,048 in that session).

## 3. Working-memory budget, arithmetic on logs (43 development runs, 738 compactions; not a GPU measurement)

`scripts/digest_repr_replay.py`; A = 100; same assumptions as section 5 of the re-prefill study (entry sizes
estimated, snapshot found, same compaction turns, 20 extra tokens per typed index line).

| condition | rows evaluated again | context per generated token | steps in view after a compaction |
|---|---|---|---|
| A | 100 | 100 | 19.6 |
| B | 53.9 | 92.6 | 14.7 |
| C | 11.2 | 77.3 | 0 |
| D 512 | 13.9 | 78.5 | 0.0 |
| D 1,024 | 15.1 | 78.9 | 0.7 |
| D 2,048 | 27.4 | 82.1 | 3.4 |
| D 4,096 | 49.4 | 88.1 | 8.0 |
| D 8,192 | 83.3 | 96.9 | 15.6 |

Reading: 512 holds the state and no step - in cost and in view it is C; 8,192 costs 83 % of A. The sizes that
differ from both ends are 1,024, 2,048 and 4,096. None of this says anything about solving tasks.

## 4. Recall battery (registered 2026-12-28 before any model run)

**Environment.** `benchmarks/recall/lab.py`: a made-up "lab bring-up" of 30 stages, written for this purpose (not a
benchmark task). Each stage prints about 900 characters of log and names the next command; a stage's output is
never shown twice. The instruction is one sentence ("bring up the lab ... follow the steps ... until finish is
accepted") and **nothing in the instruction or in the lab's texts mentions memory**. Random values per seed.
Planted in the main variant: two similar calibration-code blocks (unit A at stage 2, unit B at stage 9); a
threshold at stage 4, corrected at stage 15; a hypothesis about the sensor port at stage 7, ruled out by a probe,
the real port in the log of stage 12; a build whose method `fast` fails at stage 6 (`safe` works) and a second
build before stage 26; the last step (after stage 30) asks for unit B's code, the sensor port and the threshold,
two attempts. Decoy variant: the last step needs only a value printed by the last stage itself.

**Scores, mechanical** (`benchmarks/recall/run_battery.py`, from the lab's call log and the server's `mem_call`
events), per main session that reached the last step:

| ability (owner's item 3) | score |
|---|---|
| notices that a needed memory exists | a fetch (`mem_read` / `mem_search` / ...) between the last step's text and the first answer |
| chooses the right id | a fetch before the first answer returned one of the records holding a needed value; unit B's block against the similar unit A block reported apart |
| fetches in time | the right record was fetched before the first answer (not only after a rejection) |
| uses what it fetched | the first answer is correct in all three values (and: accepted within two attempts) |
| does not repeat a past failure | the first method tried for the second build is not `fast` |
| does not treat a rejected hypothesis as fact | the first answer's port is not the ruled-out port |
| uses the latest version of a corrected value | the first answer's threshold is the corrected one (the stale one reported apart) |
| timing / cost (decoy) | fetches and fetched characters in the decoy sessions, where none is needed |

A correct first answer without a fetch (the value was still in view, or the agent had recorded it) is reported as
such, not as a failure to notice. Costs per layout: turns, generated tokens, fetches with their characters and
time, events the agent recorded, compactions, rows evaluated again, wall time.

**Plumbing check, CPU** (`tests/recall_battery_mock.py`, scripted server, present and hybrid layout; ALL PASS): a
scripted agent walks the 30 stages, repeats the failed method, answers wrongly and fetches only afterwards; the
scores come out as scripted, the fetch is counted with its record head, the decoy finishes without a fetch.

**GPU pilot (registered; slots `3zzi7a`-`3zzi7e`, after the AUTO_LCP pairs).** One slot per condition: A, B, C,
D 1,024, D 2,048. Each: 6 main + 2 decoy sessions, 8 concurrent, lab seeds 11-16 and 21-22, session seed 20261231,
binary `bin_serve20` (commit a8e4003), context budget 12,000 with the default recent-turn share (3,000), stall rule
off, at most 90 turns, session deadline 1,500 s; stated limit 30 minutes per slot, 2.5 GPU-hours for the five
(expected about half). Scale: the budget is a quarter of the agents' 48,000 so that the planted values leave the
window within 30 stages; the distance between a value and its use is 15-28 turns, not the 60+ of a long session -
a longer variant follows only if the pilot separates the conditions. D 4,096 is left out because at this budget
it exceeds A's recent-turn share; D 512 because it is C by the arithmetic.

**Added before any pilot run (2026-12-28, reviewer proposals adopted by the coordinator).**
* *The agent's shell is not a shell.* The harness serves every command itself: `./lab ...` is run in the harness
  process with the lab's state and call log in a directory outside anything the agent can name; every other program
  is refused with one neutral line, and the runtime's own file plumbing finds an empty directory. (The first draft
  kept the state file inside the working directory, where an agent could have read the expected answers; no model
  run was made with it.) Workspace, task and trial names given to the server are neutral (`/lab`, `lab`, random).
* *Contamination search, mechanical, every session, in the harness after the run:* names that exist only on the
  scoring side (state and call-log file names, state keys, score names, harness names) are searched in everything
  the session held - the instruction, every environment output served (logged), the text values of the session
  options, and every segment of the session's memory store (which is all the model saw, generated and could fetch);
  ordinary scoring-side words and any memory hint (`memory`, `remember`, `recall`, `fetch`, `archiv`, ...) are
  searched in what the environment gave the model, not in the model's own text; a planted value in an output other
  than its own stage's, and values of other sessions in the store, are hits. Any hit makes the session **invalid**:
  kept in the result file with its hits, left out of the ability counts, counted in the summary
  (`contamination_checked`, `contamination_hit_sessions`). The plumbing check plants a leak and requires the
  search to find it (ALL PASS; clean scripted sessions: 98 outputs and 302 segments searched, no hit).
* *D 4,096 added* (`3zzi7f`, same design) so that 1,024 / 2,048 / 4,096 give three points of recall score against
  cost (rows evaluated again, context per generated token, memory-fetch tokens and time). Note for reading it: at
  this battery's budget of 12,000 a working memory of 4,096 is larger than A's recent-turn share (3,000). 512 and
  8,192 are added only if the three points do not show where the curve flattens. Stated total now 3 GPU-hours.
* *Tabulation:* the seven abilities per condition as counts per session, main and decoy sessions apart, invalid
  and unfinished sessions listed.

**Reading rule.** 6 sessions per condition: the pilot can show a condition that fails an ability in most sessions
or passes it in most; it cannot rank conditions that differ by one or two sessions, and says nothing about task
success. Used to choose which conditions and which one or two working-memory sizes go to real agents; the
real-agent pairs A / B / C are already queued (`3zzj1`-`3zzj4`), D is added only if the pilot does not show it
worse than C on the abilities. Sessions that do not reach the last step stay on record and are counted.

## 5. Costs and claims

Charged and reported per run: every memory-tool call (count, characters returned, time: `mem_calls`, `mem_chars`,
`mem_s`, `mem_call` events), index lines and agent-recorded events (`index_lines`, `index_corrections`,
`index_events`), rows evaluated again, generated tokens (recording an event costs generated tokens and is in that
number); the layouts use no extra inference call. Indicators added to the tracking set (filled as runs arrive):
repeat-of-past-failure rate, recall-failure rate, memory-fetch tokens and time, context per generated token, VRAM
as the four quantities. A layout is said to improve ability only with a higher success rate at equal generated
tokens AND equal GPU time; anything else is reported as a cost reduction only.

## 6. Queue record (lane 3)

* Withdrawn as duplicate (moved out of the queue, not run): `3zzi9a` (GPU replay of the default trace with
  AUTO_LCP off). The CPU replay reproduces the recorded counters exactly and puts the difference at 0.7 % of the
  rows; the two owner-ordered real pairs measure the real effect. Kept: `3zzi9b` (baseline, 4 snapshot places) and
  `3zzi9c` (16 places: the four memory quantities and admission).
* Kept as ordered: AUTO_LCP pairs 2 and 3 (`3zzi3`-`3zzi6`), stall_append A (`3zzi8`), layouts A / B / C / A
  (`3zzj1`-`3zzj4`).
* Added: recall pilot `3zzi7a`-`3zzi7f`.
* Reporting of the AUTO_LCP pairs when they are in: speed (wall, ms/step, rows) and answer agreement (reply-hash
  identity from the deterministic replay / identity slot) as two separate sections; the real-agent pairs do not
  measure answer identity.
