## muse_ao_p16_B1

Sessions: 16. Stall, progress and compaction events: recorded.
Stalls per session: 1.3. Prompt tokens evaluated over the job (server counter): 513686.

| Session / task | Stalls | Appended notices | Rebuilds: stall | Rebuilds: budget | Rebuilds: all | Repeated actions (of commands) | Consecutive repeats | Recovery turns: median | max | Stalls not recovered | Stall after stall | Largest context | Evaluated again, tokens | share | Solved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **job** | 21 | 21 | 0 | 7 | 7 | 109 (662) | 44 | 4 | 16 | 5 | 14.3 % | 48352 | 93414 | 18.2 % | 10 of 16 |
| s1 custom-memory-heap-crash | 2 | 2 | 0 | 1 | 1 | 19 (73) | 5 | 3.5 | 6 | 0 | 0.0 % | 46745 | 12961 | 22.5 % | yes |
| s2 dna-assembly | 1 | 1 | 0 | 0 | 0 | 0 (12) | 0 | missing | missing | 1 | 0.0 % | 29091 | 0 | 0.0 % | no |
| s3 fix-ocaml-gc | 2 | 2 | 0 | 1 | 1 | 13 (48) | 8 | 10 | 16 | 0 | 50.0 % | 47926 | 12030 | 24.4 % | yes |
| s4 install-windows-3.11 | 2 | 2 | 0 | 1 | 1 | 12 (74) | 1 | 1 | 1 | 1 | 0.0 % | 48352 | 15674 | 26.6 % | no |
| s5 large-scale-text-editing | 0 | 0 | 0 | 0 | 0 | 0 (10) | 0 | missing | missing | 0 | missing | 16944 | 0 | 0.0 % | yes |
| s6 mailman | 3 | 3 | 0 | 1 | 1 | 5 (60) | 4 | 4 | 16 | 0 | 33.3 % | 47848 | 11923 | 22.1 % | yes |
| s7 qemu-startup | 0 | 0 | 0 | 0 | 0 | 8 (37) | 0 | missing | missing | 0 | missing | 20804 | 0 | 0.0 % | no |
| s8 rstan-to-pystan | 1 | 1 | 0 | 0 | 0 | 2 (35) | 2 | 2 | 2 | 0 | 0.0 % | 32526 | 0 | 0.0 % | yes |
| s9 custom-memory-heap-crash | 0 | 0 | 0 | 0 | 0 | 8 (36) | 6 | missing | missing | 0 | missing | 26434 | 0 | 0.0 % | yes |
| s10 dna-assembly | 1 | 1 | 0 | 0 | 0 | 0 (12) | 0 | missing | missing | 1 | 0.0 % | 22297 | 0 | 0.0 % | no |
| s11 fix-ocaml-gc | 2 | 2 | 0 | 1 | 1 | 16 (49) | 9 | 10 | 16 | 0 | 50.0 % | 47924 | 12366 | 24.3 % | yes |
| s12 install-windows-3.11 | 3 | 3 | 0 | 1 | 1 | 6 (63) | 0 | 2.5 | 4 | 1 | 0.0 % | 48064 | 17266 | 27.2 % | no |
| s13 large-scale-text-editing | 0 | 0 | 0 | 0 | 0 | 0 (8) | 0 | missing | missing | 0 | missing | 16659 | 0 | 0.0 % | yes |
| s14 mailman | 2 | 2 | 0 | 1 | 1 | 17 (92) | 6 | 5 | 7 | 0 | 0.0 % | 47892 | 11194 | 18.7 % | yes |
| s15 qemu-startup | 1 | 1 | 0 | 0 | 0 | 0 (14) | 0 | missing | missing | 1 | 0.0 % | 19921 | 0 | 0.0 % | no |
| s16 rstan-to-pystan | 1 | 1 | 0 | 0 | 0 | 3 (39) | 3 | 5 | 5 | 0 | 0.0 % | 37490 | 0 | 0.0 % | yes |

Repeated action: a command identical to one of the session's previous 12 commands. Recovery: turns from a stall to the next file change or new test outcome. Share of evaluated-again tokens: job row over the server's prefill_tokens, session rows over the session's prompt tokens by kind.
