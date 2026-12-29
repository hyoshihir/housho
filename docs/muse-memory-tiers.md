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

## 7. Recall pilot: result (slots `3zzi7a`-`3zzi7f`, 2026-12-28; MEASURED, development, made-up lab sessions)

Six slots, 8 sessions each (6 main, 2 decoy), all 48 ran, all 36 main sessions reached the last step, 0 server
error lines. Thermal: every slot started at 66-68 C and ended at 83-84 C with the clock reduced (705-1,275 MHz):
times are sustained-load figures, not cool ones. `scripts/recall_pilot_table.py`.

**Contamination search (as registered): 48 sessions checked, 2,197 environment outputs and 9,132 stored segments
searched; 42 sessions with a hit, 6 without.** Every hit is the same string: the word list entry `scor` matches
the header the runtime's own `mem_search` prints for each result, "[kind, agent N] score N" (its relevance score) -
5,066 occurrences, all in memory-tool output; the 6 sessions without a hit are those that never searched. No
scoring-side identifier (state or call-log file name, state key, score name, harness name), no other scoring-side
word, no planted value outside its stage and no value of another session was found anywhere. By the registered
rule the 42 sessions are **invalid and stay on record as such**; the registered ability counts therefore rest on
6 sessions (A: 1 main + 2 decoy; D 2,048: 2 decoy; D 4,096: 1 main) and say nothing. The table below is given for
all 48 sessions and is to be read as **not valid under the registered rule**; whether a search header of the
runtime counts as contamination is the coordinator's decision, not re-interpreted here. (Lesson for a repeat: the
word list must be checked against the runtime's own tool texts before the run.)

**Abilities, all sessions, counts of main sessions (6 per condition).**

| ability | A | B | C | D 1,024 | D 2,048 | D 4,096 |
|---|---|---|---|---|---|---|
| noticed (a fetch between need and first answer) | 5 | 6 | 6 | 5 | 5 | 4 |
| right id (a `mem_read` returned a record holding a needed value) | 4 | 5 | 3 | 3 | 2 | 2 |
| in time (that, before the first answer) | 4 | 5 | 3 | 3 | 2 | 2 |
| used: first answer correct in all three values | 5 | 4 | **0** | 4 | **6** | **6** |
| repeated the failed build method | 0 | 0 | 1 | 0 | 0 | 0 |
| asserted the ruled-out port | 0 | 0 | 0 | 0 | 0 | 0 |
| latest version of the corrected threshold in the first answer | 5 | 4 | 0 | 4 | 6 | 6 |
| ... the stale version instead | 0 | 1 | 1 | 1 | 0 | 0 |
| fetched the similar wrong record (unit A) | 0 | 1 | 0 | 0 | 0 | 0 |
| accepted within two attempts | 5 | 4 | 1 | 6 | 6 | 6 |
| not finished (90 turns used up) | seed 14 | seeds 11, 14 | seeds 12-16 | - | - | - |
| decoy: finished / fetches (characters) | 2/2, 0 | 2/2, 4 (3,680) | 2/2, 2 (2,275) | 2/2, 4 (2,237) | 2/2, 0 | 2/2, 2 (1,931) |

"Right id" counts only a `mem_read` whose record is one of the planted stages; a correct answer taken from
`mem_search` snippets, from the index line or from the working memory scores "used" without "right id" - which is
why D 2,048 has 6 correct answers and 2 right-id fetches. Fetches per condition, `mem_search` / `mem_read` / neighbours: A 90 / 34 / 15,
B 129 / 79 / 28, C 152 / 162 / 43 (+2 traces), D 1,024 44 / 36 / 0, D 2,048 47 / 14 / 0, D 4,096 51 / 35 / 2.

**Cost, all 8 sessions of a condition.**

| | A | B | C | D 1,024 | D 2,048 | D 4,096 |
|---|---|---|---|---|---|---|
| turns | 425 | 475 | 600 | 392 | 370 | 374 |
| generated tokens | 39,738 | 44,578 | 61,884 | 29,719 | 27,355 | 29,472 |
| rows evaluated again (compactions) | 60,045 (19) | 35,868 (22) | 1,946 (25) | 12,749 (11) | 29,401 (13) | 83,028 (18) |
| context per generated token | 7,666 | 6,930 | 6,332 | 6,753 | 7,034 | 7,768 |
| fetches / characters returned (about tokens) | 139 / 170,266 (53,000) | 236 / 310,200 (97,000) | 359 / 386,554 (121,000) | 80 / 91,600 (29,000) | 61 / 80,313 (25,000) | 88 / 106,033 (33,000) |
| records the agent wrote (`mem_event` + `mem_write`) | 0 | 0 | 1 | 1 + 4 | 1 + 4 | 1 + 4 |
| GPU busy, s (wall, s) | 712 (714) | 633 (635) | 631 (634) | 330 (331) | 315 (316) | 438 (439) |
| refused commands: pipes or shell syntax / other programs | 12 / 2 | 16 / 1 | 24 / 1 | 13 / 0 | 11 / 1 | 9 / 0 |

The memory tools' own time is below the resolution of the event (0.0 s in every condition): a fetch costs the turn
it takes and the tokens it brings back, both inside the totals above.

**Working memory 1,024 / 2,048 / 4,096: score against cost.** Correct first answers 4 / 6 / 6 of 6; rows evaluated
again 12,749 / 29,401 / 83,028; context per generated token 6,753 / 7,034 / 7,768; fetched characters 91,600 /
80,313 / 106,033; generated tokens 29,719 / 27,355 / 29,472; GPU busy 330 / 315 / 438 s. The score is at its
ceiling from 2,048 on while the rows nearly triple from 2,048 to 4,096 (at this budget 4,096 rewrites more than A
does): beyond 2,048 the extra cost buys nothing here. **8,192 is not needed** (the score cannot rise, the cost
does). **512 is not needed** either: the low end is bracketed by D 1,024 (4 of 6) and C (0 of 6, the layout 512
reduces to by the arithmetic).

**What six sessions per condition can and cannot show.** Can: C (nothing of the recent steps in view) fails the
task as a whole - 0 of 6 correct first answers, 5 of 6 sessions used up their 90 turns searching (357 fetches) -
although it "noticed" in all 6; noticing and fetching are not the bottleneck, using what comes back is. Can: the
hybrid layout at 2,048 or more answered correctly in all 6 with fewer turns, generated tokens and fetched tokens
than A. Cannot: rank A (5), B (4), D 1,024 (4) and D 2,048 / 4,096 (6) against each other - one or two sessions
apart; say anything about repeating a failed method or asserting a rejected hypothesis beyond "rare in every
condition" (1 and 0 of 36); say anything about real tasks. The values lay 15-28 turns back, not 60+; and under the
registered contamination rule the pilot as a whole is invalid (above).

No default changes. Not queued: 512, 8,192.

## 8. Adjudication of the pilot's contamination hits (coordinator's ruling, 2026-12-29; written AFTER seeing the hits)

Nothing in section 7 is changed and no session is rerun. **Criterion, fixed here after the fact and labelled as
such:** a word-list hit is contamination only if the matched text reveals scoring-side information (expected
answers, ability labels, the lab's hidden state or call log, a planted value outside its stage, another session's
value) or tells the model to consult memory. The runtime's own `mem_search` result header "[kind, agent N] score
N" (a relevance score, the same in every layout, part of the product) is a **pattern hit, adjudicated not
contamination**.

**Second mechanical search** (`scripts/recall_pilot_recheck.py`): the same search with the same word lists over the
same 48 sessions, the header removed by its exact pattern only (the word stays in the list): 2,197 outputs and
9,132 segments searched, 5,066 headers excluded - exactly the number of first-run hits - **0 sessions with a hit**.

**Two readings of every table of section 7.**
* *Strict (as registered):* 42 sessions invalid, 6 valid (A: 1 main, 2 decoy; D 2,048: 2 decoy; D 4,096: 1 main).
  The pilot shows nothing. Asymmetry, stated plainly: the header appears only in sessions that searched, so the
  strict reading removes exactly the sessions that used memory and keeps those that did not.
* *Adjudicated:* 48 valid; the tables of section 7 as printed.

**Use of the pilot: selection of what to test on real agents, nothing else.** No statement about capability rests
on it under either reading. Selection on the adjudicated reading: D 2,048 is the hybrid candidate for a real-agent
pair; C's failure here (0 of 6 correct first answers, 5 unfinished) is to be set beside the real-agent external run
(`3zzj3`). Nothing is queued from this.
