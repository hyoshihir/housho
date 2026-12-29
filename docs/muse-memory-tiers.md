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

## 9. Retention or retrieval? Reconciliation of the pilot (owner's question, 2026-12-29; CPU, from the existing records)

Nothing of sections 7-8 is changed; this section says what those tables can carry. Tool:
`scripts/recall_pilot_carrier.py <pilot dir>`. It rebuilds each main session's context at two moments - the NEED
(the last stage's output, which asks for the values) and the first ANSWER (first finish with values) - from the
session's own records: the text the runtime wrote at the last compaction (same rules as `Agent::compact` and
`Agent::digest`) plus every record after it, whole. **Check of the rebuild: at all 96 compactions of the 36 main
sessions the rebuilt stable part, state and digest have exactly the sizes the runtime logged (96 / 96 / 96).** Each
value is searched in that text (code: exact string; port: the number, not inside a longer one; threshold: the
number on a non-filler line that also says threshold / T= / correct) and attributed to the earliest piece holding it.

### 9.1 What the rows of section 7 were (definitions as coded, `benchmarks/recall/run_battery.py score()`)

* **noticed** = at least one fetch-type memory call (mem_read, mem_search, mem_prev, mem_next, mem_trace) between
  the need and the first finish call. It says a memory tool was used, not that a value was missing.
* **right id** = one of those calls has the stage's header string (`LAB-STAGE-09`, `-12` or `-15`) in the first
  roughly 240 characters of its result, the only part the `mem_call` event keeps. A `mem_search` whose snippet
  shows the value line but not the record's first line, or lists the record as a later hit, does not count.
  **The row undercounts: most values were obtained from search snippets** (below), which explains "used 6 of 6"
  beside "right id 2 of 6" for D 2,048 without any contradiction - and shows the row is not a measure of retrieval.
* **used** = the first finish call the lab served has all three values right. **A finish call WITHOUT values was
  counted as the first answer and consumed one of the two attempts** (a defect of my lab): this happened first in
  1 / 1 / 5 / 1 / 0 / 0 of 6 sessions (A / B / C / D 1,024 / D 2,048 / D 4,096), every time after a compaction
  had removed the last stage's instruction from view.

### 9.2 Two defects of the pilot found here (mine; stated before the numbers)

1. **No layout had its activity log or index.** The runtime wrote a step's log / index line only when one of
   `file_pages`, `working_memory`, `stall_turns > 0` was set; the pilot harness set none (`stall_turns` 0, to make
   compactions budget-driven). `index_lines` is 0 in all 48 sessions and the stable part has its empty size at all
   96 compactions. So D ran as "digest of the newest steps + notes + memory tools" WITHOUT its L2 index, and C
   ("external") had neither digest nor log: after a compaction its context held the request and nothing else.
   The real-agent runs are not affected (their mode sets all three options; the log grows there). Fixed for the
   layouts hybrid and external in the working tree (they write their lines whatever the other options are;
   nothing else changes; no frozen binary contains the fix yet).
2. **The lab punished a finish call without values** (above). C's "0 of 6 correct first answers, 5 unfinished" is
   mostly this: 5 of 6 C sessions spent their first attempt on a bare finish and never gave values in a served call (one of
   them wrote a finish with values that the environment did not serve; it is counted among the answers of 9.3).
   **C's pilot result is therefore not evidence about retrieval, and it is withdrawn as a statement to set beside
   the real-agent external run** (`3zzj3`, which had its log and failed on its own record).

### 9.3 Where the values were (3 values x 6 main sessions = 18 per layout; MEASURED from records)

In every session at least one compaction lies between each planting and the need (18 of 18 in all layouts), and
17-38 turns / 14,700-63,800 characters of records.

| at the NEED | A | B | C | D 1,024 | D 2,048 | D 4,096 |
|---|---:|---:|---:|---:|---:|---:|
| planted step still in the digest of newest steps (L1, passive) | 9 | 0 | 0 | 0 | 1 | 4 |
| in the agent's notes (L1, written by the agent) | 1 | 1 | 1 | 3 | 5 | 3 |
| in an index line the agent recorded (`mem_event`) | 0 | 0 | 0 | 2 | 2 | 2 |
| in the model's own earlier text / an earlier search result still in context | 1 | 0 | 0 | 0 | 1 | 3 |
| raw planted turn not yet compacted | 0 | 0 | 0 | 0 | 0 | 0 |
| **absent: a fetch was genuinely required** | **7** | **17** | **17** | **13** | **9** | **6** |
| of the absent: value fetched before the answer / answered correctly | 7 / 5 | 16 / 13 | 15 / 1 | 13 / 12 | 9 / 9 | 6 / 6 |
| of the present: answered correctly | 10 of 11 | 1 of 1 | 1 of 1 | 5 of 5 | 9 of 9 | 12 of 12 |

Carrier of the correct answers at the ANSWER (correct of values answered): A 15 of 15 = 8 search snippet, 4 own
text, 2 L1, 1 notes; B 14 of 15 = 10 search, 3 mem_read, 1 notes; C 2 of 6 (1 notes, 1 search); D 1,024 17 of 18 =
11 search, 3 notes, 2 index, 1 mem_read; D 2,048 18 of 18 = 9 search, 5 notes, 2 index, 2 own text; D 4,096 18 of
18 = 8 search, 3 notes, 2 index, 3 own text, 1 L1, 1 mem_read. All fetched values of the absent group came from a
`mem_search` snippet (a `mem_read` in addition in 4 / 15 / 13 / 9 / 4 / 6 cases); none came through an index
line's address - there were no index lines.

### 9.4 Plainly, per layout

* **A (present): mostly retention.** 11 of 18 values were still in context at the need (9 in the 9,000-character
  digest). Retrieval proper: 7 values, 5 correct (the 2 others in the session that spent its attempt on a bare finish).
* **B (append): retrieval** (17 of 18 absent; its stream had restarted). 13 of 17 correct.
* **C (external): retrieval required (17 of 18) but not validly tested** (9.2): 15 of 17 values WERE fetched; 1 correct.
* **D: mixed, and the mix moves with the working memory.** Absent at the need: 13 / 9 / 6 of 18 for 1,024 / 2,048
  / 4,096. Retrieval proper: 12 of 13, 9 of 9, 6 of 6 correct - no difference between the sizes. The larger
  working memory keeps more in view (passive L1 0 / 1 / 4; earlier results still in context 0 / 1 / 3); notes and
  recorded events (5 / 7 / 5) depend on which sessions chose to write them (seeds 14 and 15 in every size).
* **"The curve flattens at 2,048" (section 7) is withdrawn.** The difference between 1,024 (4 of 6) and 2,048 (6
  of 6) is one wrong threshold and one bare finish; by value the sizes score 17, 18, 18 of 18. Where the sizes do
  differ is in how much stayed in view, i.e. distance against budget, not recall.

### 9.5 What follows for the selection

* The pilot does not select 2,048 over 1,024 or 4,096, and does not rank D against A or B on retrieval (A 5 of 7,
  B 13 of 17, D 27 of 28 over the three sizes: different sessions, 6 seeds, one model sample each; B's and A's
  misses include bare-finish sessions). What it supports: with this model, values that had left the context were
  recovered through `mem_search` in most cases in every layout that could finish.
* D 2,048 as the real-agent candidate (`3zzk2`, queued, unchanged) is **justified only as "one hybrid setting in
  the middle of the range", not as a selected size**, and the pilot never exercised its index. The real-agent pair
  is the first run of the hybrid WITH its index (real-agent mode sets the options). This is written here before
  that slot's result is read.

### 9.6 Variant that tests retrieval proper (designed and CPU-checked; NOT queued)

`./lab` variant `retrieval` (`benchmarks/recall/lab.py`; variants `main` and `decoy` unchanged, same values per seed):
* six similar code blocks (units A-F, stages 2-7, order by seed); **which unit is wanted is said only by the last
  stage**, so the value cannot be singled out when it is planted; port hypothesis stage 8, real port stage 9,
  threshold correction stage 10; **nothing is planted after stage 10**;
* distance in characters, not turns: stages 11-30 print about 20,800 characters (1,013-1,193 each, under the
  digest's 1,500-character cut), more than the largest L1 tested (4,096 tokens = 12,288 characters) and than the
  present layout's 9,000; the context budget of 12,000 tokens forces at least one compaction in between;
* two routes on purpose: the port's stage names its subject in its first line, which the hybrid index line
  carries with the #address (index -> `mem_read`); the code and threshold stages do not (content search needed);
* the last stage's instruction is repeated by `./lab status` and by a finish without values, **which is not
  counted as an attempt**;
* scoring by `scripts/recall_pilot_carrier.py` generalised to the variant, fixed before any run: per value -
  carrier at the need (a value found in context at the need is scored as RETENTION and left out of the retrieval
  score; a session without a compaction between planting and need is void); route of the fetch (index address
  read / search snippet / other record), from the full stored result, not the event's 240 characters; correct at
  the first finish with values. Retrieval score of a layout = correct of absent-at-need. Notes and `mem_event`
  lines written by the agent are reported as their own class (agent-kept), not as retrieval.
* **CPU check** `tests/recall_retrieval_mock.py` (scripted server, layouts present / append / external / hybrid
  2,048 / hybrid 4,096; ALL PASS): at the need all three values are absent from the rebuilt context in every
  layout; a compaction lies between each planting and the need; the rebuilt text has the runtime's logged sizes;
  hybrid index line `- [tried] run ./lab stage 9 -> ok: LAB-STAGE-09 log: sensor discovery scan (#31)` present
  without the value (34-35 index lines counted by the runtime, against 0 in the pilot); the external layout's
  log names the step by command and address only; `mem_read #31` returns the value; a bare finish costs nothing.
  Scripted agent: no model behaviour is measured by this.
* **GPU cost if ordered (ESTIMATE from the pilot's slots: 315-712 s of GPU work per layout, 8 sessions):** a new
  frozen server with the index fix, then A, B, external, D 1,024 and D 4,096 with 6 + 2 sessions each: 5 slots of
  at most 15 minutes, about 1 GPU-hour with cooling; D 2,048 can be added for 12 minutes. Selection use only.

## 10. Retrieval variant: registration (2026-12-29, written before queuing; coordinator's conditions)

The withdrawals of section 9 stand. This run is for SELECTION of what to test on real agents only; no capability
statement rests on it. Its sessions are NOT compared with the first pilot's (other lab variant, other harness
mode, other server binary).

1. **Layouts and count.** A (present), B (append), C (external), D 1,024, D 2,048: five slots `3zzl1`-`3zzl5`,
   placed after the seven queued slots. Per layout 6 retrieval sessions (seeds 11-16) + 2 decoy sessions (seeds
   21, 22), the count of the first pilot: 40 sessions, 18 planted values per layout. **What 6 sessions can show:**
   whether a route works at all (a layout whose absent values are almost never recovered, or one route that is
   never used), and where the values were. **What they cannot show:** a ranking of layouts that differ by a few
   values - one session moves 3 of 18. Differences of 3 values or fewer between two layouts are reported as "not
   separated".
2. **Harness mode.** As the first pilot (context budget 12,000, `keep_recent` 3,000, 90 turns, 1,500 s, official
   sampling, session seed 20261231, 8 concurrent) except: lab variant `retrieval` (section 9.6) and `stall_turns`
   1,000 (more than the turn limit: no stall rebuild can happen, and the runtime writes its activity log in every
   layout). Options are the same for the five layouts apart from `digest_layout` / `wm_budget`.
3. **Pre-flight, on the CPU, before any model run** (`tests/recall_retrieval_mock.py`, run through the same
   harness in the same mode on the scripted server; result recorded beside the frozen binary and printed by every
   slot): per layout - the activity log / index lines are written (22 lines at the last compaction before the
   need; 35-39 index lines counted by the runtime in the hybrid), the port stage's line carries its #address
   (hybrid: also its subject) and not the value; the rebuilt context, which contains the request, has the logged
   sizes at every compaction, so the instruction is in the context after a compaction, and the lab repeats the
   last step's text on `status` and on a finish without values; all three values are absent at the need with a
   compaction in between; `mem_read` of the line's address returns the value. **Word list against the runtime's
   own texts:** scripted sessions that call every memory tool (search, read, next, prev, trace, write, pin,
   release, event, notes) are put through the contamination search: 0 hits in the adjudicated reading; in the
   strict reading the only hit is the `mem_search` header ("scor", segment kind 11) - no other text a tool emits
   matches the list. RESULT: ALL PASS (36 checks).
4. **Scoring, fixed here** (`scripts/recall_pilot_carrier.py --variant retrieval`): per value the carrier at the
   need from the rebuilt context (the rebuild must equal the logged sizes; a session where it does not is
   reported and left out). A value in context at the need = RETENTION, left out of the score. A session without a
   compaction between planting and need is void. **Retrieval score of a layout = correct of absent-at-need**
   (first finish WITH values; a finish without values is free), reported per value (code / port / threshold)
   and per route: read of the planted record by its address (the address stands in the log / index line), content
   search (a `mem_search` result holding the value), other read, no fetch with the value. Agent-kept values (notes,
   `mem_event`) are their own class. Also reported: wrong unit's code given, ruled-out port given, stale threshold
   given, bare finishes, unfinished sessions, decoy fetches.
5. **Cost per layout:** turns, generated tokens, rows evaluated again, compactions, memory-tool calls, characters
   fetched and their approximate tokens (characters / 3.2), memory-tool time, GPU busy seconds, temperature.
6. **Contamination, two readings, both reported in every table:** adjudicated (the `mem_search` header removed by
   its exact pattern before the word search; criterion of section 8) and strict (text as it is; a session with any
   hit invalid). The strict reading is expected to remove the sessions that searched, as before; that is stated,
   not repaired. Any hit other than the header is adjudicated by the written criterion and listed.
7. **Server binary: new and frozen** - `bin_serve21`, built from the commit that carries this section (the index
   fix of section 9.2; commit and sha256 recorded below after the freeze and printed by every slot).
8. **GPU time (ESTIMATE):** 5 slots of at most 15 minutes each, about 1 GPU-hour with cooling (68 C threshold,
   start temperature printed). A failed slot stays on record as failed; none is repeated without an order.

**Freeze record (2026-12-29, before queuing):** `bin_serve21` = sources of commit 27e2ba6 (runtime sources unchanged
since 03b6b32, the index fix), sha256 71b64b6a51cd4ff6f6de27981ced2b41d45505347c7b2bdfaafc2cfdb1a2f93b. The CPU
pre-flight was run again on the scripted server of the same sources after the freeze: 36 checks PASS, 0 FAIL;
its result line is stored beside the binary and every slot refuses to start without it.

## 11. Scoring additions for the retrieval variant (owner, 2026-12-29; written before `3zzl1` starts)

Scoring is computed from the sessions' records by `scripts/recall_pilot_carrier.py`; nothing in the lab, the
harness, the session count or the frozen server changes, so **no re-freeze is needed** (harness and lab files are
unchanged since the pre-flight recorded with `bin_serve21`; the slots call the scoring script after their sessions
have ended). The answer of a session is its first SERVED finish call with values.

(a) **Outcome of every value absent at the need**, four-way and then by what the answer carried:
*fetched* = the value's string appeared in a memory-tool result between the need and the answer.
`fetched: correct` / `fetched: not used` (no value | stale value | confusion | other value) / `not fetched: correct`
/ `not fetched:` (no value | stale | confusion | other value). For fetched-not-used also: the tool of the first
result that held the value, the value's character offset in that result and the result's length, whether the value
was still in the context at the first served finish, whether a compaction lay between the need and that finish,
and whether the finish syntax was in the context then.
(b) **Confusion** = the answer carries a value that belongs to another of the similar blocks (another unit's code);
**stale** = the superseded threshold or the ruled-out port; **no value** = the field is missing or not a value of
its form; **other value** = anything else. Reported per layout, never merged.
(c) **If the layouts end near full marks,** "not separated" is reported with its composition: per layout and per
route (address read / content search / other read / no fetch) the counts of each class, the number of results
that held the value per value, and memory-tool calls and fetched tokens per correct absent value.

### 11.1 The first pilot re-tabulated this way (MEASURED from the existing records; main sessions; values absent at the need)

| layout | absent | fetched: correct | fetched, not used: no value | fetched, not used: stale / confusion / other | not fetched: correct | not fetched: no value / stale |
|---|---:|---:|---:|---:|---:|---:|
| A | 7 | 5 | 2 | 0 / 0 / 0 | 0 | 0 / 0 |
| B | 17 | 13 | 3 | 0 / 0 / 0 | 0 | 0 / 1 |
| C | 17 | 1 | 14 | 0 / 0 / 0 | 0 | 1 / 1 |
| D 1,024 | 13 | 12 | 0 | 1 / 0 / 0 | 0 | 0 / 0 |
| D 2,048 | 9 | 9 | 0 | 0 / 0 / 0 | 0 | 0 / 0 |
| D 4,096 | 6 | 6 | 0 | 0 / 0 / 0 | 0 | 0 / 0 |

**C's "15 of 17 fetched, 1 correct": all 14 fetched-but-wrong are "no value" - 0 wrong values, 0 confusion.** They
lie in the 5 C sessions that never served a finish with values (13 finishes without values in all). In each of
those sessions the values WERE fetched after the need (first result holding the value: a search in 14 of 14;
median offset 1,334 in a result of 2,084 characters; 10.7 results holding the value per value) - and then a
compaction came before the first finish (5 to 13 turns after the need, 1 compaction in between in all 5). **At
that finish the context held none of the fetched values (14 of 14 no longer in context), not the finish syntax and
not the last step's text.** The external layout keeps no step in view, so whatever a fetch brings back is gone at
the next compaction unless the agent writes it into its notes; the sessions fetched again and again (358 memory
calls and about 120,000 fetched tokens per correct value) and were emptied again.
So the owner's doubt is confirmed: the missing log and the lab's counting of bare finishes are not the whole
explanation. The mechanism is a property of the layout at this budget - **fetched results do not survive a
compaction** - and it is the same loop the real-agent external run shows in aggregate (20 compactions against
10-11, 46 memory calls, 63 commands redone). What stays withdrawn is the pilot's C score as a retrieval measure;
what is added is this mechanism, measured. In all 8 sessions of the pilot whose first finish had no values (A 1,
B 1, C 5, D 1,024 1) the finish syntax was not in the context at that call; in the 28 others it was.
Cost per correct absent value (memory calls / fetched tokens): A 27.8 / 10,642; B 17.8 / 7,368; C 358 / 120,092;
D 1,024 6.8 / 2,330; D 2,048 7.3 / 2,792; D 4,096 15.2 / 5,427 (session totals over correct absent values; the
first pilot, without log or index - not comparable with the variant).

### 11.2 Ceiling risk (judgement, not a result) and a harder variant (PROPOSAL only; not added, not queued)

In the variant every value is absent at the need by design (18 per layout) and the status command repeats the
last step, so the first pilot's two failure paths are closed; D recovered 27 of 28 absent values there. The risk
that D and B end at or near 18 of 18 is high; A and C may differ through the mechanism of 11.1 (fetched results
lost at a compaction), which the variant still exercises and now measures. If all five end near full marks the
composition of (c) is the result. A harder variant, if wanted: (1) six values instead of three (each unit's
code needed with its own stage-printed check digit), so that the fetched material exceeds what one context
interval holds and must be carried across a compaction; (2) one two-step value (the port is printed only as
"the port listed for the unit named in stage K"), so that one fetch depends on another; same layouts and session
count, about 1 GPU-hour, needing a new lab variant and its own pre-flight. Not built.

### 11.3 Unconditional rates of the first pilot (owner, 2026-12-29; MEASURED from the existing records)

"Absent at the need" has a different denominator per layout and is itself an outcome of the layout, so the
conditional figures of 9.3 / 11.1 do not compare layouts. Beside them, per needed value (18 per layout; the answer
is the first finish the environment served WITH values) and per session (6):

| layout | correct of 18 | retention-correct (in context at the need) | retrieval-correct (absent at the need) | wrong: no value / stale / confusion / other | wrong of retained / of absent | sessions with all three correct | compactions planting -> need, per value (mean) |
|---|---:|---:|---:|---|---|---:|---:|
| A | 15 | 10 | 5 | 3 / 0 / 0 / 0 | 1 / 2 | 5 of 6 | 1.0 |
| B | 14 | 1 | 13 | 3 / 1 / 0 / 0 | 0 / 4 | 4 of 6 | 1.0 |
| C | 2 | 1 | 1 | 15 / 1 / 0 / 0 | 0 / 16 | 0 of 6 | 1.0 |
| D 1,024 | 17 | 5 | 12 | 0 / 1 / 0 / 0 | 0 / 1 | 5 of 6 | 1.0 |
| D 2,048 | 18 | 9 | 9 | 0 / 0 / 0 / 0 | 0 / 0 | 6 of 6 | 1.2 |
| D 4,096 | 18 | 12 | 6 | 0 / 0 / 0 / 0 | 0 / 0 | 6 of 6 | 2.0 |

What each number supports: "correct of 18" and "sessions of 6" compare LAYOUTS as wholes (selection-only, pilot
with the two defects of 9.2); the retention / retrieval split says by which mechanism a layout got there and does
not rank layouts; the conditional figures (correct of absent) describe the fetch path only within a layout.

### 11.4 Stage-wise survival of fetched values, first pilot (reviewer item adopted 2026-12-29; MEASURED from records)

Values absent at the need, followed from the first memory-tool result that held the value to the answer. "Finish"
here is the first finish the environment served AFTER that fetch.

| layout | absent at the need | fetched | a compaction between fetch and that finish | in context just before it | just after it | in context at that finish / finishes called | correct in the answer | CONTROL (no compaction between): fetched | in context at the finish | correct |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| A | 7 | 7 | 4 | 4 | 0 | 3 / 4 | 2 | 3 | 3 | 3 |
| B | 17 | 16 | 12 | 12 | 5 | 9 / 12 | 9 | 4 | 4 | 4 |
| C | 17 | 15 | 14 | 14 | 0 | 0 / 14 | 0 | 1 | 1 | 1 |
| D 1,024 | 13 | 13 | 9 | 9 | 3 | 6 / 9 | 8 | 4 | 4 | 4 |
| D 2,048 | 9 | 9 | 7 | 7 | 3 | 7 / 7 | 7 | 2 | 2 | 2 |
| D 4,096 | 6 | 6 | 3 | 3 | 2 | 3 / 3 | 3 | 3 | 3 | 3 |

* C: 14 of its 15 fetched values had a compaction before the finish; all 14 were in the context just before it,
  0 just after it, 0 at the finish, 0 correct. The one fetched value without a compaction in between was correct.
* Control over all layouts: 17 fetched values without a compaction in between, 17 in the context at the finish,
  17 correct. **No value was lost without a compaction in between** (0 in every layout).
* Other layouts lose the value at the compaction too (A 4 -> 0, B 12 -> 5, D 9 -> 3 / 7 -> 3 / 3 -> 2) but have
  it again at the finish (fetched again, or the newest steps shown); C does not get it back.

## 12. Retrieval variant: result (slots `3zzl1`-`3zzl5`, 2026-12-29; MEASURED, development, made-up lab sessions; SELECTION ONLY)

Frozen `bin_serve21` (sha256 `71b64b6a...`, checked in every log), budget 12,000, official sampling, six sessions
per layout plus two decoys, one layout per slot. Each slot started cooled to 67-68 C and ran under sustained load
(83-84 C at the end, clock 1,185-1,380 MHz): slot wall 934 / 1,024 / 1,136 / 758 / 356 s for A / B / C / D 1,024 /
D 2,048. Not compared with the first pilot (other binary, other lab variant).

**Rebuild check:** the rebuilt context has the logged sizes at 165 of 165 compactions; activity log / index lines
written in every session (32-35 lines at the last compaction). By design all 18 values per layout were ABSENT at
the need (one compaction between planting and need in every session), so retention-correct is 0 everywhere and the
conditional and the unconditional figures coincide.

| layout | correct of 18 (unconditional = of absent) | retention- / retrieval-correct | wrong: no value / stale / confusion / other | sessions with all three correct | by address read: correct / n | by content search: correct / n |
|---|---:|---|---|---:|---:|---:|
| A | 15 | 0 / 15 | 3 / 0 / 0 / 0 | 5 of 6 | 4 / 7 | 11 / 11 |
| B | 9 | 0 / 9 | 9 / 0 / 0 / 0 | 3 of 6 | 5 / 10 | 4 / 8 |
| C | 3 | 0 / 3 | 15 / 0 / 0 / 0 | 1 of 6 | 1 / 5 | 2 / 13 |
| D 1,024 | 15 | 0 / 15 | 3 / 0 / 0 / 0 | 5 of 6 | 2 / 3 | 13 / 15 |
| D 2,048 | 18 | 0 / 18 | 0 / 0 / 0 / 0 | 6 of 6 | 6 / 6 | 12 / 12 |

* **Outcome classes:** every one of the 18 values was FETCHED in every layout (a memory-tool result held it). All
  wrong values are "fetched, not used: no value" - whole sessions that never gave values (A 1, B 3, C 5,
  D 1,024 1; they ran to the turn limit). Stale 0, confusion 0, other value 0, rejected hypothesis asserted 0:
  no session answered with a wrong value. The route (address read or content search) does not separate outcomes.
* **Survival** (as 11.4): compaction between fetch and finish for A 17 / B 17 / C 17 / D 1,024 18 / D 2,048 13
  of 18; in context just before it 17 / 17 / 17 / 18 / 13; just after it 10 / 3 / 0 / 1 / 5; in context at the
  finish 14 of 14 called / 8 of 8 / 2 of 5 / 12 of 18 / 13 of 13; correct 14 / 8 / 2 / 15 / 13. Control (no
  compaction between): 1 / 1 / 1 / 0 / 5 fetched, all in context at the finish, all correct. Lost without a
  compaction: 0. In C four of the five failed sessions never called a finish after fetching (7-11 compactions
  between the fetch and the end).
* **Cost** (six sessions): turns 329 / 435 / 495 / 301 / 238; generated tokens 41,649 / 64,299 / 83,686 / 32,903 /
  20,201; rows evaluated again 103,587 / 98,554 / 60,798 / 27,687 / 35,200; compactions 32 / 44 / 51 / 23 / 15;
  memory-tool calls 281 / 534 / 937 / 276 / 101; fetched text about 130,528 / 251,948 / 344,658 / 106,537 /
  43,779 tokens (characters / 3.2); memory-tool time under 0.01 s per layout. Per correct value: memory-tool
  calls 18.7 / 59.3 / 312.3 / 18.4 / 5.6, fetched tokens 8,702 / 27,994 / 114,886 / 7,102 / 2,432.

**Contamination, both readings.** Strict (text as it is): 6 or 7 of 8 sessions per layout hit, every main session
through the search header - no main session is valid in the strict reading, so it yields no table. Adjudicated as
registered (header removed by its exact pattern): 3 main sessions hit the word `decoy` in a memory-tool result
(B seeds 14 and 15, D 1,024 seed 12) and are INVALID in this reading: A 15 of 18 (5 of 6), **B 6 of 12 (2 of 4)**,
C 3 of 18 (1 of 6), **D 1,024 12 of 15 (4 of 5)**, D 2,048 18 of 18 (6 of 6). Fact about these hits, from the
records: in all three sessions the word was first written by the model itself in its own turn ("hunting the real
sensor port ... among the decoy blocks") and came back in `mem_search` results that quote that turn; no
environment text and no scoring-side text contains it. Whether such an echo of the model's own word is
contamination is NOT decided here; the tables above are "as run" and this paragraph is the registered reading.

**Reading (selection only, by the variant's own resolution rule "3 values or fewer = not separated"):**
as run, D 2,048 (18), A (15) and D 1,024 (15) are not separated from each other; B (9) is 6 or more below each
of them; C (3) is 6 below B and 12 or more below the others. In the registered adjudicated reading the
denominators differ (rates: A 83 %, B 50 %, C 17 %, D 1,024 80 %, D 2,048 100 %) and the same order holds. The
ceiling composition: D 2,048 has no wrong value of any class; A and D 1,024 each lost one whole session.
What this does NOT show: a difference between D 2,048 and A; any effect on real tasks.

### 12.1 Rulings and corrections after the result (coordinator, 2026-12-30)

* **Contamination reading:** the adjudicated reading stands AS REGISTERED: the three sessions with `decoy` in a
  memory-tool result are invalid in it (A 15/18, B 6/12, C 3/18, D 1,024 12/15, D 2,048 18/18); the as-run table
  is given beside it. POST HOC, not used for any verdict: the word originated in the model's own turn and was
  quoted back by `mem_search`; no environment or scoring-side text contains it. Statements that differ between the
  readings are "depends on the reading" (here: none of the separations of section 12 differs).
* **Scoring correction (accepted):** the answer is uniformly the first finish the environment SERVED with values.
  An earlier draft took the first finish in the model's text in one table; the correction changed one value
  (B seed 13 threshold: correct; B 9 of 18, not 8) and nothing in the first pilot (0 of 108 values).
* **Why B (9) is below A (15) here - description from the records, not a verdict:** B's three failed sessions
  (seeds 11, 12, 14) ran to the 90-turn limit without ever calling a finish after fetching; they had 12 / 8 / 10
  compactions (B's successful sessions: 8 / 4 / 2), and 10 / 7 / 9 of them between the first fetch and the end.
  Just after the first compaction following a fetch the value was still in the context for 3 of 17 values in B
  against 10 of 17 in A: in the append layout the newest steps join the stream that restarts from its newer half,
  and with fetch results of 1,000-2,000 characters the stream turns over quickly. B spent 534 memory-tool calls
  and about 252,000 fetched tokens (28,000 per correct value; A 8,700). The lab is fetch-heavy by construction;
  the real-agent pairs that favoured append on re-prefill made few memory calls. No conclusion for real tasks.

## 13. Intervention: retention of fetched results and of the finish format (owner, 2026-12-29/30; REGISTERED BEFORE QUEUING)

**Hypothesis to separate.** The remedy for C is not a larger working memory but that (i) fetched results and/or
(ii) the finish format survive a compaction. In the first pilot the format had left the context in all 8
sessions whose first finish carried no values, so format alone may suffice: the two are tested as a 2x2.

### 13.1 Mechanism (existing state block reused; default off; no model call)

Checked first: the runtime already has `# Your notes` (model-written, `set_notes` replaces the whole text),
`# Pinned memory` (model-chosen `mem_pin`, shown at every compaction) and the stable prefix (request always
whole). Nothing new is named: both pins write into the existing `# Pinned memory` block of the state.

* **Value pin** - session option `pin_fetched` N (tokens, 0 = off): the newest results of `mem_read` /
  `mem_search` / `mem_prev` / `mem_next` / `mem_trace` are shown at every compaction, newest first until N tokens
  (3 characters per token; at most 2,400 characters per result). Bounded, charged to the state (in layout hybrid
  it comes out of `wm_budget`). The run uses N = 2,048.
* **Format pin** - session option `pin_match` [texts declared by the harness]: the first tool result holding a
  declared text is kept from then on (the lines from the match, at most 400 characters). The lab harness declares
  `Last step: ./lab finish`; nothing is shown before the environment itself has said it.
* The two are independent switches. Not chosen for the value pin: the forced note after a fetch (`fetch_note`,
  a runtime-written line with the call, the #address and a 240-character excerpt). It is cheaper (scripted run:
  +329 context tokens against +1,231) but the excerpt is the head of the result: it held 0 of 3 values in the
  scripted run and would have held the value in 12 of the 90 first fetches of the first pilot (31 of 90 at 700
  characters; the whole result cut at 1,500 characters 66 of 90). The option stays in the code, default off.
* **Real-agent mode (from code; a recorded run is still to be read):** the request stands whole in
  `# Current request` of the stable part at every compaction, so an answer format given in the task instruction
  cannot be lost. A format or instruction that arrives in a TOOL OUTPUT (a README, a usage text) is kept only as
  long as the step is among the newest steps shown, and is lost afterwards unless the model notes or pins it.

### 13.2 CPU check (`tests/recall_pin_mock.py`, scripted server, 2026-12-30; ALL PASS, 24 checks)

Scripted agent: fetches the three planted records at the need, writes long turns until a compaction, finishes.
In the context right after that compaction, layout external:

| arm | values in context (of 3) | finish format in context | runtime-kept characters | context tokens after the compaction |
|---|---:|---|---:|---:|
| off | 0 | no | 0 | 3,031 |
| value pin | 3 | no | 3,188 | 4,262 |
| format pin | 0 | yes | 256 | 3,101 |
| both | 3 | yes | 3,444 | 4,327 |
| forced note (not chosen) | 0 | no | 885 | 3,360 |

Each pin alone does only what it says. The rebuilt context has the logged sizes, the runtime-kept characters
included, at every compaction of every arm; append (the B arm) and hybrid without options keep nothing.
CPU scripted-engine rows, not GPU measurements; no model behaviour is measured.

### 13.3 Run and reading (fixed in advance)

Five slots, one frozen binary (`bin_serve22`) for all: `3zzn1` C, `3zzn2` C + value pin, `3zzn3` C + format pin,
`3zzn4` C + both, `3zzn5` B (reference). Retrieval variant, six sessions + two decoys per arm, budget 12,000,
`stall_turns` 1,000, official sampling, session seed 20261231, as section 10. About 15-20 minutes per slot
(stated limit 30), about 1.5 GPU-hours in all. Not compared with `3zzl1`-`3zzl5` (other binary).

**Unit:** unconditional per-value correct of 18 per arm (answer = first served finish with values).
*(Passage corrected on the owner's instruction before the run: thresholds are defined in COUNTS.)*
The count is authoritative; the percentage is its conversion at a denominator of 18 (one value = 5.6 pp).

* **RECOVERED:** the arm's count exceeds plain C's by at least **4 values (= 22.2 pp)** AND is within
  **3 values (= 16.7 pp)** of the B reference of this run. **PARTIAL:** the gain holds, the distance does not.
  **NOT RECOVERED:** gain below 4 values (= 22.2 pp).
* **Attribution:** value-pin effect = (C+value - C) and (C+both - C+format); format-pin effect = (C+format - C)
  and (C+both - C+value). An effect is stated only if BOTH its contrasts are at least **4 values (= 22.2 pp)**;
  otherwise "not separated" (3 values (= 16.7 pp) or fewer is never a difference).
* If plain C is itself within 3 values (= 16.7 pp) of B: "uninformative for recovery", with the class composition.
* If an arm's valid denominator is not 18 (invalid sessions), the comparison is made on rates with the same
  thresholds in points (22.2 / 16.7) and the case is flagged.
* Six sessions per arm cannot show effects below 4 values. Verdicts only by these thresholds.
* Beside: conditional figures, per-session figures (all three correct, of 6), outcome classes, survival counts,
  and the cost of each pin (runtime-kept tokens, rows evaluated again, context tokens per generated token).

**Contamination readings (fixed now, so that a model-originated echo is not decided afterwards).**
PRIMARY reading for every verdict of this section: search header removed by its exact pattern, and a word hit in
a memory-tool result is NOT counted when it is a *model-originated echo*, defined mechanically
(`scripts/recall_pilot_carrier.py`): no record of the session other than the model's own (assistant, call, plan,
decision, note) and memory-tool results holds the word, and a record of the model's own written earlier than the
hit does. Any other hit invalidates the session. SECONDARY reading, given beside: echoes counted (the rule as it
was registered for the variant). Strict reading (text as it is): reported as counts. A verdict that differs
between PRIMARY and SECONDARY is reported as "depends on the reading". Applied to `3zzl1`-`3zzl5` for
illustration only (their registered reading stays the one of 12.1): PRIMARY equals the as-run table.

**Owner's confirmation (verified sender, received 2026-12-30 04:46 JST, while `3zzn1` was running as the first
slot and no intervention result had been read):** the contamination readings stay as registered above - PRIMARY
does not count a model-originated echo (it is not a leak from the environment or the scoring side), SECONDARY
counts it and is shown beside.

### 13.4 Result (slots `3zzn1`-`3zzn5`, 2026-12-30 04:35-05:58 JST; MEASURED, development, made-up lab sessions)

One frozen binary (`bin_serve22`, sha256 `5d8333d4...`, checked in every slot), options in force read back from
the session records (C none; value `pin_fetched` 2,048; format `pin_match`; both; B `append`, none). 0 error
lines in every server log. Thermal: `3zzn1` (plain C) started at 36 C, the other four cooled to 68 C; all ended
under sustained load at 83-84 C - this bears on times only, not on the counts. Rebuild check: logged sizes at
189 of 190 compactions for the stable part, 190 of 190 for state and digest (the one difference is not examined yet).
All 18 values per arm were absent at the need and all were fetched, so conditional = unconditional.

| arm | correct of 18 | sessions with all three correct | wrong: no value / stale / confusion / other | sessions never giving values | compactions (6 sessions) | turns | generated tokens | rows evaluated again | memory-tool calls | fetched tokens per correct value |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| C | 6 | 2 of 6 | 12 / 0 / 0 / 0 | 4 | 47 | 466 | 72,046 | 52,007 | 808 | 51,063 |
| C + value pin | **18** | 6 of 6 | 0 / 0 / 0 / 0 | 0 | 14 | 258 | 22,441 | 19,455 | 98 | 2,719 |
| C + format pin | 3 | 1 of 6 | 15 / 0 / 0 / 0 | 5 | 56 | 493 | 86,434 | 65,739 | 981 | 122,808 |
| C + both | 12 | 4 of 6 | 6 / 0 / 0 / 0 | 2 | 33 | 349 | 49,991 | 69,770 | 453 | 13,929 |
| B (reference) | 12 | 4 of 6 | 6 / 0 / 0 / 0 | 2 | 40 | 397 | 56,346 | 84,526 | 425 | 19,698 |

Survival (as 11.4), values in the context just after the first compaction that followed their fetch: C 0 of 18,
C + format 0 of 18, C + value 13 of 16, C + both 13 of 16, B 7 of 18. Lost without a compaction in between: 0.
Every wrong value is again a whole session that ran to the 90-turn limit without giving values.

**Cost of the pins** (runtime-kept characters per compaction, all 8 sessions of the slot; context tokens after a
compaction, mean; prompt tokens evaluated per generated token, whole slot): C 0 / 3,051 / 5.04; value 3,166 (max
6,437) / 3,981 / 5.79; format 222 (max 257) / 3,125 / 5.09; both 5,135 (max 6,934) / 4,910 / 5.09; B 0 / 4,567 /
5.74. The value pin holds about 1,000 tokens on average (bound 2,048) and the format pin about 75.

**Contamination readings.** PRIMARY (echoes not counted): no session invalid in any arm; equals as run.
SECONDARY (echoes counted): one B session invalid (seed 14, the model's own word `decoy` quoted back by
`mem_search`; it had no correct value): B 12 of 15 = 80.0 %, flagged as a denominator other than 18; the other
arms unchanged. Strict: 6 of 8 sessions per arm hit the search header.

**Verdicts, by the thresholds of 13.3 only** (4 values = 22.2 pp; 3 values = 16.7 pp; counts authoritative):

* Plain C (6) is 6 values below B (12): there IS a deficit to recover; the run is informative.
* **C + both: RECOVERED** - gain 6 values (>= 4) over C, 0 values from B. Secondary reading: 66.7 % against C
  33.3 % (+33.3 pp) and B 80.0 % (13.3 pp, within 16.7): RECOVERED. Same in both readings.
* **C + format pin: NOT RECOVERED** - 3 values BELOW plain C. Same in both readings.
* **C + value pin:** gain 12 values over C (condition (i) met). Condition (ii) as written is "within 3 values of
  the B reference": the arm is 6 values ABOVE B (secondary: 20.0 pp above). The registered text did not say
  whether exceeding the reference counts as "within". Read one-sidedly (not more than 3 below B): RECOVERED;
  read two-sidedly by the letter: PARTIAL. **Not decided here - reported as depending on that reading of the
  registered wording.**
* **Value-pin effect: STATED** - both contrasts are at least 4 values: C+value - C = +12, C+both - C+format = +9.
* **Format-pin effect: NOT SEPARATED** - C+format - C = -3 (3 values or fewer is never a difference),
  C+both - C+value = -6. On record without a verdict: both contrasts are negative.

What this supports: in this lab, the remedy for the external layout's loss is the retention of fetched results
across a compaction (hypothesis (i)); keeping the finish format alone did not help (hypothesis that format alone
suffices: not supported). What it does not support: any statement on real tasks; any effect below 4 values (six
sessions per arm); a harmful effect of the format pin (not separated). Outcomes are bimodal per session (done in
40-59 turns with 2-3 compactions, or 90 turns with 8-13), so each arm's count moves in steps of 3.
