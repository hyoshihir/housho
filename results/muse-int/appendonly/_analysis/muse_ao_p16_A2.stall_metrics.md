## muse_ao_p16_A2

Sessions: 16. Stall, progress and compaction events: recorded.
Stalls per session: 0.9. Prompt tokens evaluated over the job (server counter): 645858.

| Session / task | Stalls | Appended notices | Rebuilds: stall | Rebuilds: budget | Rebuilds: all | Repeated actions (of commands) | Consecutive repeats | Recovery turns: median | max | Stalls not recovered | Stall after stall | Largest context | Evaluated again, tokens | share | Solved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **job** | 14 | 0 | 14 | 2 | 16 | 195 (791) | 45 | 10 | 18 | 5 | 21.4 % | 48519 | 176915 | 27.4 % | 7 of 16 |
| s1 custom-memory-heap-crash | 1 | 0 | 1 | 0 | 1 | 19 (68) | 5 | missing | missing | 1 | 0.0 % | 38770 | 11052 | 22.4 % | yes |
| s2 dna-assembly | 0 | 0 | 0 | 0 | 0 | 0 (17) | 0 | missing | missing | 0 | missing | 25612 | 0 | 0.0 % | no |
| s3 fix-ocaml-gc | 2 | 0 | 2 | 0 | 2 | 18 (55) | 10 | 10 | 16 | 0 | 50.0 % | 33876 | 19580 | 29.7 % | yes |
| s4 large-scale-text-editing | 0 | 0 | 0 | 0 | 0 | 1 (14) | 0 | missing | missing | 0 | missing | 15721 | 0 | 0.0 % | yes |
| s5 install-windows-3.11 | 2 | 0 | 2 | 0 | 2 | 7 (54) | 0 | 12 | 18 | 0 | 50.0 % | 39898 | 28040 | 34.9 % | no |
| s6 qemu-startup | 1 | 0 | 1 | 0 | 1 | 0 (13) | 0 | missing | missing | 1 | 0.0 % | 15510 | 5599 | 45.0 % | no |
| s7 mailman | 1 | 0 | 1 | 1 | 2 | 30 (96) | 4 | 6 | 6 | 0 | 0.0 % | 47256 | 21997 | 25.8 % | no |
| s8 rstan-to-pystan | 1 | 0 | 1 | 0 | 1 | 13 (47) | 3 | 6 | 6 | 0 | 0.0 % | 23685 | 9375 | 30.3 % | yes |
| s9 custom-memory-heap-crash | 0 | 0 | 0 | 1 | 1 | 30 (102) | 8 | missing | missing | 0 | missing | 48519 | 13759 | 26.7 % | no |
| s10 dna-assembly | 1 | 0 | 1 | 0 | 1 | 0 (12) | 0 | missing | missing | 1 | 0.0 % | 19271 | 5770 | 46.5 % | no |
| s11 install-windows-3.11 | 2 | 0 | 2 | 0 | 2 | 7 (54) | 0 | missing | missing | 2 | 50.0 % | 41466 | 33380 | 47.5 % | no |
| s12 fix-ocaml-gc | 1 | 0 | 1 | 0 | 1 | 7 (47) | 3 | 10 | 10 | 0 | 0.0 % | 43241 | 7749 | 15.6 % | yes |
| s13 large-scale-text-editing | 0 | 0 | 0 | 0 | 0 | 5 (19) | 0 | missing | missing | 0 | missing | 18412 | 0 | 0.0 % | yes |
| s14 qemu-startup | 0 | 0 | 0 | 0 | 0 | 24 (58) | 1 | missing | missing | 0 | missing | 19376 | 0 | 0.0 % | no |
| s15 mailman | 1 | 0 | 1 | 0 | 1 | 26 (85) | 9 | 10 | 10 | 0 | 0.0 % | 44249 | 10908 | 17.3 % | no |
| s16 rstan-to-pystan | 1 | 0 | 1 | 0 | 1 | 8 (50) | 2 | 11 | 11 | 0 | 0.0 % | 29808 | 9706 | 24.7 % | yes |

Repeated action: a command identical to one of the session's previous 12 commands. Recovery: turns from a stall to the next file change or new test outcome. Share of evaluated-again tokens: job row over the server's prefill_tokens, session rows over the session's prompt tokens by kind.
