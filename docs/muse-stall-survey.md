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

## A wider progress signal: option `progress_wide` (default off)

Rule of the option (`include/housho/agent.h`, `Agent::stall_due`): progress is, besides a file written by the write
tool and a new test outcome, a successful shell command not issued before that writes or edits a file outside /tmp
or builds / installs (text rules, the same as in the survey script). A turn whose tool output was never seen in
the session defers the verdict, for at most 24 turns without other progress. Repetition (one call at least 3 times
and at least a quarter of the window's calls) is a stall at 12 turns as before. No verdict in the first 24 turns
of a session. The set of seen outputs is `out_seen_`, the signal branch `tts-eval` uses for branch scoring (same
name, same expression: one detector after a merge). CPU check: `tests/progress_wide_mock.py` (first stall after
turn 12 without the option, 24 with it).

Replayed on the 533 recorded stalls (ARITHMETIC on recorded windows: what a session does after a verdict that is
not given is unknown, and a stall avoided at one point can still come later):

| rule | still a stall | not a stall | rebuild rows of the avoided stalls (of 4,492,473) |
|---|---:|---:|---:|
| fair start only | 341 | 192 (36.0 %) | 1,193,019 |
| + new successful shell write outside /tmp or build / installation | 113 | 420 (78.8 %) | 3,436,642 |
| + never-seen output defers for at most 24 turns | 42 | 491 (92.1 %) | 4,115,132 |
| + a window with a repetition flag stays a stall | 77 | 456 (85.6 %) | 3,806,775 |

The last row is the option, except that the survey's "command not returning" flag is not tested by the runtime.
Of the 77 that remain: 30 same command, 15 same file read, 5 command not returning, 27 of the unclassified rest
(24 or more turns with no progress other than new output). Generated tokens in the windows of the 456: 1,835,112.

### Real-agent comparison (registered 2026-12-28, before the run)

Terminal-Bench development measurement, 8 pilot tasks x 1, 8 concurrent, `context_budget` 48,000,
`compact_target` 0.25, `stable_prefix`, `--snapshots 4`, official sampling, `HOUSHO_PREFIX_AUTO_LCP` unset (default
on). A = the current rule: job `muse_sa48k_A_p8` (slot `3zzi8`, server `bin_serve17`), which is also the A of the
`stall_append` comparison. W = the same options plus `"progress_wide": true` (slot `3zzi8w`, job
`muse_pw48k_W_p8`, server `bin_serve18` = `bin_serve17` plus this default-off option; the two binaries differ in
nothing an A run executes). Earlier current-rule runs of this configuration solved 4, 4, 4, 5, 5 of 8 (precision
fast arm x 4, budget sweep at 48,000; before the AUTO_LCP default; listed for the range only, not pooled).

* REJECTED, whatever its re-prefill share: solved(W) < 4 (below the range of the current rule) or
  solved(W) < solved(A) - 1.
* Taken forward as a candidate only if not rejected AND re-prefill share of wall(W) < that of A AND solved per
  GPU-hour(W) >= that of A. A candidate changes no default: a second W run confirming it is required first.
* Otherwise: recorded as "no benefit shown".
* Reported besides: stalls and compactions by cause, rows evaluated again, generated tokens, turns, GPU time in
  stall windows, progress events by kind (`shell_change`), agent time-outs, wall. A failed run stays on record as
  failed; blanks, not zeros.

No default is changed: the current rule stays in force until the comparison above is run and read by its rule.
