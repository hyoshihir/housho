# /dev/shm in our recorded sessions, by task (counts only)

Which development tasks' recorded sessions touched /dev/shm (a snapshot does not carry it; design note, T10)? From our own recorded sessions only (what the agent ran and saw: the server's segment log and the relay's session record); counts per task, no text printed. A MENTION is any occurrence of the path (often the output of `df` or `mount`); a WRITE is a command form that writes there (redirect, cp / mv / tee / touch / mkdir / install / ln / rsync, dd of=, open(..., "w" / "a" / "x"), TMPDIR / -o / --output pointing there). Not visible to this search: a program that uses shared memory without naming the path (POSIX shm_open, Python multiprocessing). Tasks we never ran are UNKNOWN.

Slots 48, sessions 180, bytes searched 60,039,419; sessions with a mention 23, with a write form 2.

| Task | Sessions | with a mention of /dev/shm | with a write form under /dev/shm (matches) |
|---|---|---|---|
| bn-fit-modify | 14 | 0 | 0 (0) |
| build-pov-ray | 14 | 6 | 0 (0) |
| compile-compcert | 14 | 7 | 0 (0) |
| custom-memory-heap-crash | 14 | 0 | 0 (0) |
| distribution-search | 2 | 0 | 0 (0) |
| dna-assembly | 12 | 0 | 0 (0) |
| feal-differential-cryptanalysis | 2 | 0 | 0 (0) |
| feal-linear-cryptanalysis | 2 | 0 | 0 (0) |
| fix-ocaml-gc | 14 | 0 | 0 (0) |
| install-windows-3.11 | 12 | 6 | 0 (0) |
| llm-inference-batching-scheduler | 2 | 0 | 0 (0) |
| mailman | 14 | 2 | 2 (2) |
| make-mips-interpreter | 2 | 0 | 0 (0) |
| mteb-leaderboard | 2 | 0 | 0 (0) |
| mteb-retrieve | 14 | 1 | 0 (0) |
| path-tracing | 14 | 0 | 0 (0) |
| portfolio-optimization | 2 | 0 | 0 (0) |
| protein-assembly | 14 | 0 | 0 (0) |
| reshard-c4-data | 2 | 0 | 0 (0) |
| rstan-to-pystan | 14 | 1 | 0 (0) |

Tasks with any write form: mailman.
Tasks run by us: 20 of the 87 of the development pool; the other 67 are UNKNOWN.
