## muse_ao_p16_B2

Sessions: 16. Stall, progress and compaction events: recorded.
Stalls per session: 0.9. Prompt tokens evaluated over the job (server counter): 590178.

| Session / task | Stalls | Appended notices | Rebuilds: stall | Rebuilds: budget | Rebuilds: all | Repeated actions (of commands) | Consecutive repeats | Recovery turns: median | max | Stalls not recovered | Stall after stall | Largest context | Evaluated again, tokens | share | Solved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **job** | 14 | 13 | 1 | 7 | 8 | 148 (749) | 45 | 6.5 | 17 | 2 | 14.3 % | 48513 | 103700 | 17.6 % | 6 of 16 |
| s1 custom-memory-heap-crash | 1 | 1 | 0 | 1 | 1 | 22 (83) | 7 | missing | missing | 1 | 0.0 % | 47376 | 14475 | 22.9 % | no |
| s2 dna-assembly | 0 | 0 | 0 | 0 | 0 | 0 (9) | 0 | missing | missing | 0 | missing | 24246 | 0 | 0.0 % | no |
| s3 fix-ocaml-gc | 2 | 2 | 0 | 1 | 1 | 16 (64) | 6 | 11 | 17 | 0 | 50.0 % | 47848 | 10895 | 19.8 % | yes |
| s4 install-windows-3.11 | 1 | 1 | 0 | 1 | 1 | 7 (50) | 0 | 1 | 1 | 0 | 0.0 % | 47807 | 14987 | 25.9 % | no |
| s5 large-scale-text-editing | 0 | 0 | 0 | 0 | 0 | 0 (10) | 0 | missing | missing | 0 | missing | 19123 | 0 | 0.0 % | yes |
| s6 mailman | 2 | 1 | 1 | 0 | 1 | 17 (91) | 4 | 9.5 | 10 | 0 | 0.0 % | 46711 | 10620 | 17.3 % | no |
| s7 rstan-to-pystan | 1 | 1 | 0 | 0 | 0 | 6 (41) | 5 | 8 | 8 | 0 | 0.0 % | 34830 | 0 | 0.0 % | yes |
| s8 qemu-startup | 0 | 0 | 0 | 0 | 0 | 4 (30) | 0 | missing | missing | 0 | missing | 33508 | 0 | 0.0 % | no |
| s9 dna-assembly | 0 | 0 | 0 | 0 | 0 | 0 (11) | 0 | missing | missing | 0 | missing | 27561 | 0 | 0.0 % | no |
| s10 custom-memory-heap-crash | 1 | 1 | 0 | 1 | 1 | 23 (78) | 5 | 1 | 1 | 0 | 0.0 % | 48513 | 12937 | 23.2 % | no |
| s11 install-windows-3.11 | 1 | 1 | 0 | 1 | 1 | 9 (68) | 1 | 2 | 2 | 0 | 0.0 % | 48144 | 16232 | 24.9 % | no |
| s12 fix-ocaml-gc | 2 | 2 | 0 | 1 | 1 | 16 (64) | 6 | 11 | 17 | 0 | 50.0 % | 47848 | 12066 | 21.5 % | yes |
| s13 large-scale-text-editing | 0 | 0 | 0 | 0 | 0 | 0 (7) | 0 | missing | missing | 0 | missing | 14130 | 0 | 0.0 % | yes |
| s14 qemu-startup | 1 | 1 | 0 | 0 | 0 | 0 (13) | 0 | missing | missing | 1 | 0.0 % | 15283 | 0 | 0.0 % | no |
| s15 mailman | 1 | 1 | 0 | 1 | 1 | 13 (82) | 4 | 5 | 5 | 0 | 0.0 % | 46682 | 11488 | 20.1 % | no |
| s16 rstan-to-pystan | 1 | 1 | 0 | 0 | 0 | 15 (48) | 7 | 8 | 8 | 0 | 0.0 % | 33103 | 0 | 0.0 % | yes |

Repeated action: a command identical to one of the session's previous 12 commands. Recovery: turns from a stall to the next file change or new test outcome. Share of evaluated-again tokens: job row over the server's prefill_tokens, session rows over the session's prompt tokens by kind.
