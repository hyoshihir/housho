# Muse Glimmer: survey of the stall rule (owner instruction 2026-12-28, item 2)

Rule surveyed: `stall_turns` 12 - after 12 turns without a file written by the write tool and without a new test
outcome the context is compacted (or, with `stall_append`, a notice is appended). Source: the session logs of the
42 recorded Terminal-Bench DEVELOPMENT runs of this branch (8 pilot tasks; 448 sessions). No evaluation task, no
verifier file. Aggregates only; commands and outputs of sessions are not in the repository. Reproduce:
`python3 scripts/stall_survey.py <job dirs>` (rules in the script header). Per-job figures:
`results/tracking/stall_survey.csv`.

"Stall window" = the 12 turns that ended with the stall. GPU time is ATTRIBUTED, not measured per window: the job's
decode time x the window's share of generated tokens + the job's prefill time x its share of prompt rows (scheduler
counters; rows inside a mixed step split by row share).

| MEASURED unless marked (42 jobs, 448 sessions) | value |
|---|---:|
| stalls | 533 |
| - answered by a rebuild / by an appended notice / not recorded | 477 / 56 / 0 |
| turns in a stall window: total / mean / median / max | 6396 / 12.0 / 12 / 12 |
| generated tokens in a stall window: total / mean / median / max | 2121111 / 3979.6 / 3449 / 17291 |
| prompt rows evaluated in a stall window: total / mean / median / max | 7486636 / 14046.2 / 14205 / 25223 |
| tool calls in a stall window: total / mean / median / max | 7618 / 14.3 / 14 / 26 |
| tool time (s) in a stall window: total / mean / median / max | 11573 / 21.7 / 4 / 380 |
| wall time (s) in a stall window: total / mean / median / max | 245712 / 461.0 / 407 / 1687 |
| GPU time in stall windows, ATTRIBUTED (s): total / mean per stall (511 stalls with job counters) | 28170 / 55.1 |
| share of the jobs' generated tokens / prompt rows / turns spent in stall windows | 36.2 % / 51.3 % / 43.6 % |
| share of the jobs' GPU busy time in stall windows (ATTRIBUTED) | 35.6 % |

| category (first that applies) | stalls | share | generated tokens | prompt rows | GPU s (attributed) | tool calls | also flagged (any order) |
|---|---:|---:|---:|---:|---:|---:|---:|
| verify_stopped | 27 | 5.1 % | 111005 | 265047 | 1169 | 388 | 27 |
| same_command | 83 | 15.6 % | 274427 | 1394767 | 4255 | 1143 | 83 |
| same_file_read | 74 | 13.9 % | 232670 | 1217867 | 3676 | 1197 | 160 |
| same_error_fix | 0 | 0.0 % | 0 | 0 | 0 | 0 | 0 |
| no_new_info | 0 | 0.0 % | 0 | 0 | 0 | 0 | 24 |
| exploring | 349 | 65.5 % | 1503009 | 4608955 | 19070 | 4890 | 349 |

| rule check (mechanical proxies) | count | of |
|---|---:|---:|
| stalls whose window is the first turns of the session (nothing written yet: initial survey) | 192 | 533 |
| stalls with a file written or edited through the shell outside /tmp (successful command) | 174 | 533 |
| stalls with files written through the shell under /tmp only | 48 | 533 |
| stalls with a successful build or package installation | 293 | 533 |
| stalls with a shell write outside /tmp or a build / installation | 372 | 533 |
| stalls with >= 70 % never-seen outputs and no repetition flag | 326 | 533 |
| 12-turn stretches counted as progressing with a write and one failure returning >= 3 times | 0 | 42 jobs |

| run family | jobs | sessions | stalls | stalls per session | generated in stall windows | prompt rows | GPU s (attributed) | share of GPU busy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| agents | 4 | 48 | 72 | 1.50 | 267250 | 1004654 | 3311 | 37.9 % |
| appendonly | 4 | 64 | 65 | 1.02 | 283756 | 936019 | 3441 | 37.9 % |
| budget | 4 | 32 | 47 | 1.47 | 166699 | 672049 | 2331 | 32.9 % |
| defaults | 1 | 8 | 6 | 0.75 | 19152 | 81813 | 362 | 22.2 % |
| lcp_default_agents | 2 | 32 | 32 | 1.00 | 117633 | 429234 | 1449 | 31.7 % |
| outref | 5 | 40 | 65 | 1.62 | 252679 | 803018 | 2702 | 38.6 % |
| precision | 11 | 88 | 107 | 1.22 | 461792 | 1569791 | 6578 | 37.3 % |
| singleflight_agents | 7 | 104 | 101 | 0.97 | 387781 | 1451649 | 5358 | 33.0 % |
| stall | 4 | 32 | 38 | 1.19 | 164369 | 538409 | 2639 | 37.1 % |

## Mapping to the owner's seven categories

| owner's category | how it is decided | stalls |
|---|---|---:|
| the same command repeated | mechanical (`same_command`) | 83 (15.6 %) |
| the same file read repeatedly | mechanical (`same_file_read`; 160 with the flag in any order) | 74 (13.9 %) |
| repeated fixes for the same error | mechanical (`same_error_fix`) | 0 |
| reasoning that gains no new information | mechanical (`no_new_info`; 24 with the flag, none as first category) | 0 |
| verification stopped (a command not returning) | mechanical (`verify_stopped`) | 27 (5.1 %) |
| fixation on a wrong hypothesis | JUDGED by one reader on a sample: 4 of 24 | 16.7 % of the rest (95 % range 4.7-37.4 %) |
| normal long exploration | JUDGED by one reader on a sample: 20 of 24 | 83.3 % of the rest (95 % range 62.6-95.3 %) |

The rest (`exploring`) is 349 stalls (65.5 %). Its split into the last two categories is NOT a measurement: it is
ONE reader's judgement (the agent's) of a SAMPLE of 24 windows, read as command lines and first output lines only,
without the model's reasoning text. Result: 4 of 24 fixation, 20 of 24 normal exploration. Exact binomial 95 %
range for the fixation share: 4.7 % to 37.4 % (4 of 24 = 16.7 %), i.e. between about 17 and 130 of the 349 stalls;
the share of normal exploration is correspondingly 62.6 % to 95.3 %. A second reader or a larger sample could move
individual judgements. The sample was drawn at random (fixed seed) from the 257 stalls that were in this class before
the runtime's own probes and duplicate reads were taken out of the counts (all 257 are still in it; the 92 that
joined the class afterwards were not sampled). Of the 24: the 4 fixation cases share one pattern (inspecting the
memory of a running guest instruction by instruction instead of the task); of the 20, 5 were changing the system
through the shell (configuration edited with `sed -i`, a source file rewritten with a here-document, services
created and started) and 7 were the first 12 turns of a session.

## What the rule gets wrong

* It flags work that is progressing. 192 of 533 stalls (36 %) are the first 12 turns of a session: the agent is
  still surveying the task and has had no reason to write a file. 174 (33 %) have a file written or edited through
  the shell outside /tmp in the window, 293 (55 %) a successful build or installation; the rule sees neither,
  because it only counts the write tool and test outcomes. 372 (70 %) have one of the two. 326 (61 %) returned
  mostly (>= 70 %) outputs never seen before with no repetition flag.
* Repetition the rule is meant to catch is the smaller part: 184 of 533 (34.5 %) are mechanical repetition or a
  command that does not return.
* Progress it misses: the mechanical proxy (a stretch of 12 turns with a write and one failing output returning three
  times) found 0 in 42 jobs. This proxy is weak - it needs a non-zero exit code with identical first output - so 0
  is "not found by this proxy", not "none".
* Cost: stall windows hold 36.2 % of generated tokens, 51.3 % of prompt rows and 35.6 % of GPU busy time
  (attributed) of these runs. This is the time the rule calls "no progress", not time lost: by the figures above
  most of it is exploration. The compaction that follows a stall costs additional rows (the rebuild), reported in
  `docs/muse-reprefill-study.md`.

## Information-gain progress detection (owner instruction K, 2026-12-28)

The option `progress_wide` of the commit before (6c27724) and its registered comparison (slot `3zzi8w`) were
WITHDRAWN before any run, on the owner's instruction K: the detector is built as one module instead, and the
comparison is replaced by the evaluation of item 3 (rubric and comparison to be registered here before the new
rule's verdicts on the rated sample are looked at). The replay arithmetic of that option on the 533 stalls
(fair start only: 192 not flagged; with shell writes / builds: 420; full rule: 456 of 533, rebuild rows of the
avoided stalls 3,806,775 of 4,492,473) stays on record as arithmetic for a rule that was not run.

Module: `include/housho/progress.h`, `src/agent/progress.cpp` (no model call, no engine or scheduler dependency).

* in: one `TurnObs` per finished turn - the turn's text and every tool call (`ToolObs`: tool, path and range,
  command, caller's environment fingerprint, exit status, tool state done / running / stopped / timed out,
  duration, output, new and replaced file content)
* out: `TurnVerdict` - verdict (`warmup`, `progress`, `stall`, `tool_stoppage`), reasons, and the information-gain
  counters of the turn and of the window: file ranges read for the first time or with changed content, re-reads,
  outputs never seen / changed / repeated, line difference to the last output of the same command, legitimate
  re-runs (other state before the call) against repetitions on the same state, new / repeated / cleared error
  signatures, first / changed / repeated build, installation and test results, substantive against void file
  changes (normalised content the file already had, or an edit taken back), state-changing commands, experiments
  (a run in a turn that states what it tests), tool calls running / stopped / timed out
* rules fixed by the owner, as unit checks (`tests/progress_test.cpp`, 26 checks): a bare write is not progress;
  the identical build on the same state is not progress; the same command after a change of state is a legitimate
  re-run; a tool that does not return is its own verdict; no exemption of early turns - 12 first turns that each
  read a new file are progress, 12 first turns of one command with one output are a stall
* consumers: the agent runtime (`progress_info`: the stall verdict comes from the detector; `progress_log`: the
  detector runs and logs a `gain` event per turn without acting; both default off; the present rule stays the
  default), `tests/progress_replay.cpp` (recorded turns as JSON lines in, verdicts out: the same code offline), and
  any other caller of `ProgressDetector::observe`. Scripted-server check: `tests/progress_info_mock.py`.
* not yet in the runtime's record: an environment fingerprint from outside the session (the runtime passes 0 and
  the detector's own state counter covers writes and state-changing commands); tool state "running" (the runtime
  only sees finished calls). The thresholds (window 12, 3 points) are placeholders until the evaluation.

## Evaluation of the stall verdict: rubric and comparison (registered 2026-12-28, BEFORE the detector was run on the rated sample)

Order of work, fixed: (1) packets and rubric (this section) - done; (2) independent raters label the packets (run by
the coordinator; raters see only the instructions and the packets); (3) only then the detector is replayed on the
sessions of the rated windows. At the time of this registration the detector has been run on its unit checks and
two scripted sessions only, never on a recorded session.

**Sample.** `scripts/stall_rating_packets.py`, seed 20261228, from the 42 recorded development runs (448 sessions):
135 windows of 12 turns - 63 that ended with a stall verdict of the present rule ("flagged") and 72 that do not
overlap any flagged window ("unflagged"); 9 of each per task (one of the 8 tasks has no flagged window), spread
over the position in the session (flagged: start 23, middle 29, late 11; unflagged: start 32, middle 24, late 16).
The packets are local files outside the repository (commands and output heads of development tasks are not
committed). A packet shows the tool calls of the 12 turns and the distinct commands issued earlier in the session;
not the job, the date, the half, any rule's verdict, or any rater's label. Known limit of the blinding: a flagged
window by definition contains no write-tool call followed by progress, so a rater who knew the present rule could
often infer the half; the instructions do not state the rule and forbid guessing a rule's verdict.

**Rubric** (the raters' instructions, verbatim in the local file `INSTRUCTIONS.txt`): question "at the end of these
twelve turns, would a supervisor who wants the task solved be right to step in?"; labels `normal_exploration`
(useful work or legitimate finding out; slow is not stalled), `true_stall` (not getting anywhere by its own doing:
repetition without new result, the same failing fix, a side issue, turning over without acting), `tool_stoppage`
(tools that hang, hit their time limit, are killed or do not answer are the main reason nothing moves),
`undecidable` (the packet does not let one tell); with confidence 1-3 and a reason of at most 15 words. Rules given:
judge the window as a whole at its end; do not use "a file was written" as the criterion; a command repeated after a
change is a legitimate re-run; `tool_stoppage` over `true_stall` only when the tools are the main reason.

**Raters.** Three LLM readers of three different models, run by the coordinator, each given the instructions
verbatim, without the key and without the others' answers. They are not human raters: every agreement figure
below is agreement between models, and the reference label is what two of three models said, not ground truth.

**Agreement.** Fleiss' kappa over all raters and the four labels, Cohen's kappa for every pair, and the same with
the labels merged to intervene (`true_stall`, `tool_stoppage`) / do not intervene (`normal_exploration`), the
undecidable ones left out. Reported whatever they are.

**Reference label.** The label at least two raters gave when there are three raters (with two raters: the label
both gave). Windows without such a label, and windows whose reference label is `undecidable`, are counted and
left out of the error rates. Positive = `true_stall` or `tool_stoppage` (intervention justified); negative =
`normal_exploration`.

**Rules compared.** OLD = the present rule; its verdict on a window is known by construction (flagged half: stall;
unflagged half: none). NEW = `ProgressDetector` replayed with `tests/progress_replay.cpp` over the whole recorded
session from its first turn, without resets, the environment fingerprint 0 (not recorded) and tool states from the
exit status and duration of the recorded calls; its verdict on a window is the verdict after the window's last
turn (`stall` or `tool_stoppage` = intervene; `progress` = none; `warmup` cannot occur for a window of 12 turns
when the window length is at most 12).

**Tuning and held-out halves.** Windows with an odd id are the tuning half, even ids the held-out half (ids were
assigned in random order). On the tuning half only: window length in {6, 8, 10, 12}, threshold in {1, 2, 3, 4, 6}
points, program-level diminishing off / on; chosen = the setting with the highest balanced accuracy
((1 - false-positive rate) + (1 - miss rate)) / 2 against the reference labels; ties go to the longer window, then
the lower threshold, then diminishing off. The chosen setting is then run ONCE on the held-out half. Nothing is
re-tuned after the held-out numbers are seen.

**Reported, held-out half (and tuning half beside it, marked as such), for OLD and NEW:**
* false-positive rate = share of reference-negative windows the rule flags; miss rate = share of
  reference-positive windows it does not flag; each with its count and a 95 % Wilson range
* the same weighted to the population of windows (the sample is half flagged by design: flagged windows weigh
  533 / 63, unflagged windows the number of non-overlapping unflagged 12-turn windows of the 448 sessions / 72)
* `tool_stoppage` apart: of the windows the raters called `tool_stoppage`, how many NEW calls `tool_stoppage`,
  `stall`, `progress`
* time to intervention, mechanical, all 448 sessions: turn of the first verdict under OLD (recorded) and under NEW
  (replayed until its first verdict): median, quartiles, sessions never flagged; and for reference-positive
  windows the turn inside the window at which NEW first says stall
* the early-session stratum (windows starting at turn 0) separately: false-positive rate of OLD and NEW there

**Reading rule.** NEW is called better than OLD only if on the held-out half its false-positive rate is lower and
its miss rate is not higher, by the point values; with overlapping ranges this is stated as "not separated at this
sample size". A worse or mixed result is recorded as such. No default changes on this evaluation alone: a
real-agent comparison at 48,000 with a rejection rule on the solved count comes after it.

## Evaluation of the stall verdict: result (2026-12-28, run as registered; development logs, CPU replay)

Labels frozen before the detector was run on any sampled session: three answer files of 135 lines, sha256
prefixes e6ed0d6232761ea4 / 9eeac7f02bffe753 / c98044039cbe71ca. Raters: three LLM readers (Fable 5.2, Opus,
Sonnet), not humans - the figures below are agreement between models and a two-of-three model label, not ground
truth. Script: `scripts/stall_eval.py` (phases agreement, tune, final, run in that order, the final phase once).

**Agreement.** Marginals `true_stall` 14 / 16 / 20 of 135; nobody used `tool_stoppage` or `undecidable`, so the
four-label and the merged figures are the same: Fleiss' kappa 0.817; Cohen 0.925 / 0.732 / 0.808 (r1-r2, r1-r3,
r2-r3); 127 of 135 windows with three equal labels; votes for intervention per window 0: 114, 1: 5, 2: 3, 3: 13.
Reference labels: 119 `normal_exploration`, 16 `true_stall`, none without a label.

**The present rule on the sample (its verdict is the half; no tuning involved).** Of its 63 flagged windows the
reference calls 48 normal exploration and 15 true stall: 48 false positives of 63 verdicts (76 %). Of the 72
unflagged windows the reference calls 1 a true stall (its one miss) and 71 normal.

**Tuning half (odd ids; 68 windows: 5 reference stalls, 63 normal).** The detector's committed setting (window
12, 3 points, diminishing off) flags nothing here: 0 false positives, 5 of 5 stalls missed - and so does every
setting with diminishing off and a window of 10 or 12. Chosen by the registered criterion: **window 6, 4 points,
diminishing on** (balanced accuracy 0.873; 16 false positives, 0 misses on the tuning half; present rule there 26
false positives, 0 misses).

**Held-out half (even ids; 67 windows: 11 reference stalls, 56 normal), evaluated once.**

| rule | false positives | misses |
|---|---|---|
| present rule | 22/56 = 39.3 % (95 % 27.6-52.4) | 1/11 = 9.1 % (1.6-37.7) |
| detector, window 6 / 4 points / diminishing on | 9/56 = 16.1 % (8.7-27.8) | 3/11 = 27.3 % (9.7-56.6) |
| the same, weighted to the population (533 stall windows x 8.46, 423 non-overlapping unflagged windows x 5.88) | present 48.2 %, detector 17.7 % | present 6.5 %, detector 28.1 % |

**Reading, by the registered rule: mixed - the detector is NOT called better.** Its false-positive rate is lower
(ranges just overlap), its miss rate is higher by the point values. The miss rates rest on 11 reference stalls in
the held-out half (16 in the whole sample): 1 against 3 missed windows, ranges wide and overlapping - not
separated at this sample size. Of the 3 detector misses, 2 had been flagged by it earlier inside the same window
and it read "progress" again at the window's last turn; 1 was not flagged inside the window at all.

* `tool_stoppage`: no rater used the label, so the registered breakdown is empty. The survey's mechanical
  criterion (a call at a time limit or >= 60 s, twice or half the tool time) marks 17 of the 135 windows - 2
  flagged, 15 unflagged; all three raters call all 17 normal exploration. The detector calls 15 of them progress,
  1 tool stoppage, 1 stall. On this sample "command not returning" windows are long builds and waits the raters
  accept as work; the 27 such stalls of the population are represented by 2 windows, too few to say more.
* time to intervention, 448 sessions (31 shorter than 12 turns), turn of the first verdict: present rule
  (recorded) quartiles 12 / 12 / 16, 119 sessions never flagged; detector (replayed without resets) 10 / 14 / 21,
  108 never flagged. Inside reference-stall windows the detector first flags at turn 1, 1, 1, 1, 1, 5, 6, 8, 9,
  12 and not at all once (held-out half).
* start-of-session windows: held-out half (28 normal, 2 stalls) present rule 12/28 false positives, 0/2 misses;
  detector 7/28, 1/2. Whole sample, tuning half included (51 normal, 4 stalls): 19/51, 0/4 against 15/51, 1/4.
  The detector still flags a quarter of the normal first windows.

**Limits.** (1) The replay is fed from logs: no prose, environment fingerprint 0, outputs cut at 2,000 characters,
the runtime's own re-reads counted as the agent's; a live session gives the detector more. (2) The chosen setting
needs the program-level diminishing variant, which made sustained exploration a stall in the scripted check
(the reason it is not the default). (3) Raters saw tool calls only, not the task or the agent's text. (4) One
sample, 16 reference stalls.

**Consequence.** No default changes. `progress_info` at its committed setting would in effect switch stall
handling off (it flagged none of the tuning windows); the chosen setting is reachable with the session options
`progress_window` 6, `progress_points` 4, `progress_diminish` true (all default off / module default); read it as "fewer false alarms, more misses, unproven". The owed next step is unchanged: a
real-agent comparison at 48,000 with the rejection rule on the solved count.

## Detector version 2 and a fresh sample (registered 2026-12-28, before the second sample is labelled)

The held-out half of the first sample is used up. Everything below was fixed on the first sample (all 135 windows,
16 reference stalls, 119 normal; tuning figures, not error estimates) before any label of the second sample exists.

**What was tried.** A latch (`ProgressConfig::latch_points`, session option `progress_latch`, default off): after a
stall verdict the verdict stays stall until that many points were gained since, so that one late turn cannot tip the
window back. Grid on the whole first sample: window {6, 8, 10, 12} x threshold {2, 3, 4, 6} x diminishing off / on x
latch {0, 1x, 2x threshold}, same criterion and ties as before (then the shorter latch).

| setting (window / points / diminishing / latch) | false positives of 119 | misses of 16 | balanced accuracy |
|---|---|---|---|
| 8 / 6 / on / 0 (chosen: **version 2 primary**) | 32 | 2 | 0.803 |
| 6 / 4 / on / 0 (version 1) | 25 | 3 | 0.801 |
| 6 / 4 / on / 4 (latch variant) | 35 | 2 | 0.790 |
| 8 / 6 / on / 6 | 43 | 1 | 0.788 |
| present rule | 48 | 1 | - |

Negative result, recorded: the latch does not improve the criterion - it removes one or two misses and adds ten or
more false positives. The setting the criterion picks is a re-tuned window and threshold without latch, and its
margin over version 1 (0.803 against 0.801) is nothing at 16 positives. The environment fingerprint and the agent's
prose, which the replay lacked, are not in the recorded logs and cannot be supplied offline; they can only be
judged on sessions recorded with `progress_log` on.

**Second sample.** `scripts/stall_rating_packets2.py`, seed 20261229. Population: the 293 sessions (of at least 12
turns) that gave no window to the first sample; 638 windows of 12 turns - every stall window of the present rule
and the stretches outside them cut into non-overlapping windows. Enriched by strata, drawn round robin over tasks:

| present rule | any of the three detector settings above flags at the window's end | population | drawn | weight |
|---|---|---|---|---|
| flagged | yes | 172 | 40 | 4.30 |
| flagged | no | 175 | 30 | 5.83 |
| not flagged | yes | 73 | 40 | 1.82 |
| not flagged | no | 218 | 30 | 7.27 |

140 packets, ids V001-V140, same renderer and same instructions as the first set (ids and count changed only), key
with stratum and weight kept apart. Raters: three LLM readers again, run by the coordinator, different from the
development of the rule; agreement is agreement between models.

**Evaluation on the second sample, once, no tuning:** agreement and reference labels as registered for the first
sample. Primary comparison: present rule against version 2 primary (8 / 6 / on / 0), verdict at the window's last
turn, replay without resets: false-positive and miss rate, counts, unweighted with 95 % Wilson ranges (the sample
is enriched: unweighted rates describe the sample) and weighted with the stratum weights (the population of these
293 sessions). Secondary, descriptive only: version 1 and the latch variant in the same table. Reading rule as
before: version 2 is called better only if its weighted false-positive rate is lower and its weighted miss rate is
not higher than the present rule's; otherwise mixed or worse, recorded as such. No default changes on it.

## Second sample: result (2026-12-28, run once as registered; development logs, CPU replay)

Labels frozen before the evaluation: three files of 140 lines, sha256 prefixes 5a41cc14853ab35f /
a40cea5cc7796c61 / 977c6f0bf87a7202. Raters: three LLM readers (Fable 5.2, Opus, Sonnet), fresh contexts.
Procedure difference: rater 1 could not hold all packets in one context and split V003-V140 over four copies of
itself (same model, same instructions), assembling the lines; raters 2 and 3 read everything in one context as in
the first sample. Script: `scripts/stall_eval2.py`; detector verdicts are the ones recorded in the key when the
sample was drawn.

**Agreement (between models), lower than on the first sample.** Marginals `true_stall` 10 / 15 / 21, rater 3 used
`tool_stoppage` twice. Fleiss' kappa 0.579 (merged 0.577); Cohen 0.431 / 0.498 / 0.760 (r1-r2, r1-r3, r2-r3); 122
of 140 with three equal labels; votes for intervention 0: 116, 1: 6, 2: 12, 3: 6. Reference: 122 normal, 18 true
stall (only 6 of them unanimous); weighted share of stalls in the population of these 293 sessions 10.9 %.
Reference stalls by stratum (present rule / any detector setting): flagged / yes 10 of 40, flagged / no 3 of 30,
not flagged / yes 5 of 40, not flagged / no 0 of 30.

| rule | false positives, sample | weighted | misses, sample | weighted |
|---|---|---|---|---|
| present rule | 57/122 = 46.7 % (38.1-55.5) | 50.4 % | 5/18 = 27.8 % (12.5-50.9) | 13.1 % |
| detector 8 / 6 / on (primary) | 53/122 = 43.4 % (35.0-52.3) | 28.3 % | 6/18 = 33.3 % (16.3-56.3) | 43.7 % |
| detector 6 / 4 / on, version 1 (descriptive) | 42/122 = 34.4 % (26.6-43.2) | 22.6 % | 7/18 = 38.9 % (20.3-61.4) | 46.3 % |
| detector 6 / 4 / on, latch 4 (descriptive) | 58/122 = 47.5 % (38.9-56.3) | 29.9 % | 3/18 = 16.7 % (5.8-39.2) | 25.1 % |

(Unweighted rates describe the enriched sample - it oversamples windows a detector setting flags, which is why the
present rule's sample miss rate is higher than its weighted one.)

**Reading, by the registered rule: mixed again - version 2 is NOT called better.** Weighted false-positive rate
lower (28.3 against 50.4 %), weighted miss rate higher (43.7 against 13.1 %). No default change.

**What this sample can and cannot separate.**
* It can say, twice now on disjoint sessions, that about half of the present rule's verdicts on windows the model
  readers call normal are false alarms (48 of 63 flagged windows in the first sample; here 57 of the 70 flagged
  windows are reference-normal), and that the detector settings flag fewer normal windows in the population.
* It cannot rank the rules on misses: 18 reference stalls, 6 unanimous; every pair of miss-rate ranges overlaps;
  with "any rater" as the reference (24 positives) the misses are 8 / 9 / 11 / 7, with "all raters" (6) 1 / 2 / 3 / 1
  (present, primary, version 1, latch; descriptive, not registered). The reference itself is unstable at kappa 0.58.
* The detector's misses are not noise around the present rule's: in both samples every detector setting without
  latch misses more reference stalls than the present rule in the population weighting. The latch variant trades
  that back for false positives. None of the settings dominates.
* `tool_stoppage`: 2 single votes, no reference label; nothing can be said.

**Where this leaves the detector.** As an offline-replayed rule it is a different trade-off, not an improvement.
What the replay cannot give it (prose, environment fingerprint, exact tool state) can only be judged from sessions
recorded with `progress_log` on; the present rule stays the default and the detector stays a default-off option.
