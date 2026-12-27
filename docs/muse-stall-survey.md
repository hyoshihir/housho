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
| fixation on a wrong hypothesis | JUDGED by reading: 4 of a sample of 24 | about 17 % of the rest (sample) |
| normal long exploration | JUDGED by reading: 20 of a sample of 24 | about 83 % of the rest (sample) |

The rest (`exploring`) is 349 stalls (65.5 %). The sample of 24 was drawn at random (fixed seed) from the 257 stalls
that were in this class before the runtime's own probes and duplicate reads were taken out of the counts (all 257
are still in it); it was read as command lines and first output lines only, by one reader (the agent). Of the 24:
4 fixation (all the same pattern: inspecting the memory of a running guest instruction by instruction instead of
the task), 20 exploration, of which 5 were changing the system through the shell (configuration edited with
`sed -i`, a source file rewritten with a here-document, services created and started) and 7 were the first 12 turns
of a session. A sample of 24 gives a rough share only (4 of 24: 5-37 % at 95 %).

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

Not done here: no change of the rule, no new progress signal. Candidates that follow from the counts (HYPOTHESIS,
to be registered before any run): do not count the first window of a session; count shell writes outside /tmp and
successful builds as progress; trigger on repetition flags instead of on the absence of writes.
