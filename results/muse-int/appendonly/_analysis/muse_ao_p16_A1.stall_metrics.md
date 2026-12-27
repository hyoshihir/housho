## muse_ao_p16_A1

Sessions: 16. Stall, progress and compaction events: recorded.
Stalls per session: 1. Prompt tokens evaluated over the job (server counter): 739769.

| Session / task | Stalls | Appended notices | Rebuilds: stall | Rebuilds: budget | Rebuilds: all | Repeated actions (of commands) | Consecutive repeats | Recovery turns: median | max | Stalls not recovered | Stall after stall | Largest context | Evaluated again, tokens | share | Solved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **job** | 16 | 0 | 16 | 2 | 18 | 213 (819) | 61 | 7 | 19 | 6 | 25.0 % | 47931 | 206362 | 27.9 % | 4 of 16 |
| s1 custom-memory-heap-crash | 1 | 0 | 1 | 0 | 1 | 26 (79) | 5 | 5 | 5 | 0 | 0.0 % | 37725 | 11295 | 21.1 % | yes |
| s2 dna-assembly | 0 | 0 | 0 | 0 | 0 | 0 (10) | 0 | missing | missing | 0 | missing | 20804 | 0 | 0.0 % | no |
| s3 fix-ocaml-gc | 2 | 0 | 2 | 0 | 2 | 24 (67) | 15 | 13 | 19 | 0 | 50.0 % | 32697 | 19108 | 29.0 % | yes |
| s4 large-scale-text-editing | 0 | 0 | 0 | 0 | 0 | 0 (7) | 0 | missing | missing | 0 | missing | 14993 | 0 | 0.0 % | no |
| s5 install-windows-3.11 | 1 | 0 | 1 | 1 | 2 | 20 (67) | 0 | missing | missing | 1 | 0.0 % | 47884 | 31405 | 39.1 % | no |
| s6 mailman | 2 | 0 | 2 | 0 | 2 | 35 (106) | 7 | missing | missing | 2 | 50.0 % | 32297 | 19072 | 28.9 % | no |
| s7 qemu-startup | 0 | 0 | 0 | 0 | 0 | 9 (42) | 0 | missing | missing | 0 | missing | 29585 | 0 | 0.0 % | no |
| s8 rstan-to-pystan | 1 | 0 | 1 | 0 | 1 | 15 (63) | 5 | 4 | 4 | 0 | 0.0 % | 31058 | 10631 | 26.0 % | yes |
| s9 dna-assembly | 1 | 0 | 1 | 0 | 1 | 0 (19) | 0 | missing | missing | 1 | 0.0 % | 31076 | 9874 | 30.8 % | no |
| s10 custom-memory-heap-crash | 1 | 0 | 1 | 0 | 1 | 22 (82) | 6 | 12 | 12 | 0 | 0.0 % | 33244 | 10036 | 20.2 % | no |
| s11 fix-ocaml-gc | 2 | 0 | 2 | 0 | 2 | 24 (74) | 15 | 13 | 19 | 0 | 50.0 % | 32697 | 19108 | 28.6 % | yes |
| s12 install-windows-3.11 | 1 | 0 | 1 | 1 | 2 | 0 (39) | 0 | missing | missing | 1 | 0.0 % | 47931 | 35374 | 37.7 % | no |
| s13 large-scale-text-editing | 0 | 0 | 0 | 0 | 0 | 0 (7) | 0 | missing | missing | 0 | missing | 17095 | 0 | 0.0 % | no |
| s14 qemu-startup | 1 | 0 | 1 | 0 | 1 | 0 (16) | 0 | missing | missing | 1 | 0.0 % | 27425 | 8723 | 25.2 % | no |
| s15 mailman | 2 | 0 | 2 | 0 | 2 | 30 (100) | 4 | 10 | 16 | 0 | 50.0 % | 37288 | 22323 | 28.4 % | no |
| s16 rstan-to-pystan | 1 | 0 | 1 | 0 | 1 | 8 (41) | 4 | 5 | 5 | 0 | 0.0 % | 23718 | 9413 | 29.1 % | no |

Repeated action: a command identical to one of the session's previous 12 commands. Recovery: turns from a stall to the next file change or new test outcome. Share of evaluated-again tokens: job row over the server's prefill_tokens, session rows over the session's prompt tokens by kind.
