# Docker objects of our harness: what is there, what the next stage needs (read-only listing, 2026-12-29)

Nothing was removed, pruned or re-tagged. Source: `docker image ls`, `docker system df -v`, `docker buildx du --verbose`,
`docker ps -a`, read after the dry run of section 9 of the design note had ended (0 objects with label `housho.seal`).
Docker root: 28.80 GB free. Docker keeps no "last used" for images; the column says whether this lane's records of 2026-12-29 name the task.
Sizes are Docker's; layers shared between an image and the build cache are counted in both of Docker's totals, so
every sum below is ARITHMETIC on Docker's figures - what a removal really frees is known only by measuring it.

## A. Images pulled by our harness for Terminal-Bench 2.0 development tasks (name pattern `alexgshaw/<task>:20251031`)

Pulled by Harbor from the task definitions' declared image; no label of ours; no container attached. 22 images,
43.06 GB (40.98 GB not shared with another image). "Needed" = one of the 17 train and pilot candidates of option A
(official agent limit of 1,800 s or more, not on the live-state list).

| Image | Size | Unique | Last used by us | Next stage (option A) |
|---|---|---|---|---|
| mteb-leaderboard | 12.6 GB | 12.52 GB | an earlier stage (date not looked up) | needed |
| mteb-retrieve | 12.6 GB | 12.47 GB | 2026-12-29, sealed dry run | needed |
| custom-memory-heap-crash | 4.23 GB | 4.16 GB | 2026-12-29, sealed dry run | needed |
| reshard-c4-data | 2.74 GB | 2.62 GB | an earlier stage (date not looked up) | needed |
| make-mips-interpreter | 1.56 GB | 1.44 GB | an earlier stage (date not looked up) | needed |
| fix-ocaml-gc | 1.14 GB | 1.06 GB | 2026-12-29, sealed dry run | needed |
| path-tracing | 1.08 GB | 1.00 GB | 2026-12-29, sealed dry run | needed |
| portfolio-optimization | 580 MB | 0.46 GB | an earlier stage (date not looked up) | needed |
| build-pov-ray | 388 MB | 0.31 GB | 2026-12-29, sealed dry run | needed |
| distribution-search | 412 MB | 0.29 GB | an earlier stage (date not looked up) | needed |
| feal-linear-cryptanalysis | 395 MB | 0.27 GB | an earlier stage (date not looked up) | needed |
| rstan-to-pystan | 141 MB | 0.06 GB | 2026-12-29, sealed dry run | needed |
| feal-differential-cryptanalysis | 138 MB | 0.02 GB | an earlier stage (date not looked up) | needed |
| llm-inference-batching-scheduler, protein-assembly, dna-assembly, compile-compcert | 78-120 MB each | 0.00 GB (base layers only) | 2026-12-29 (three of the four); llm-inference-batching-scheduler: an earlier stage | needed |
| **17 needed** | **38.40 GB** | **36.68 GB** | | removal frees nothing net: each would be pulled again |
| qemu-startup | 1.79 GB | 1.79 GB | an earlier stage (date not looked up) | not a candidate (limit below 1,800 s) |
| install-windows-3.11 | 1.55 GB | 1.47 GB | 2026-12-29, sealed dry run | not a candidate (live-state list) |
| bn-fit-modify | 651 MB | 0.57 GB | 2026-12-29, sealed dry run | not a candidate (live-state list); used by our plumbing and dry runs |
| mailman | 421 MB | 0.34 GB | 2026-12-29, sealed dry run | not a candidate (live-state list) |
| large-scale-text-editing | 252 MB | 0.13 GB | an earlier stage (date not looked up) | not a candidate (limit below 1,800 s) |
| **5 not needed** | **4.66 GB** | **4.30 GB** | | removal would free about 4.3 GB; a re-pull only if a later stage or option B takes them |

The 10 ladder candidates of option A (circuit-fibsqrt, schemelike-metacircular-eval, dna-insert, mcmc-sampling-stan,
regex-chess, path-tracing-reverse, winning-avg-corewars, video-processing, sam-cell-seg, train-fasttext) have NO image
here: screening them adds pulls of unmeasured size to the disk in use (missing values, not zeros).

## B. Images built on this host for the nine Terminal-Bench 4.1 DEVELOPMENT tasks of the preliminary stage (name pattern `tbpre-<task>:latest`)

Tagged 2026-12-20 (five) and 2026-12-26 (four); no label of ours; no container attached. The names are the nine
development tasks of the preliminary stage; the script that built them is not in this worktree (origin by name and date:
HYPOTHESIS). 22.76 GB, 22.48 GB unique: takens-embedding-lean 10.65, layout-config-recreation 4.93, coq-block-bound
3.44, wdm-design 1.78, roy-polymorph-cn 0.81, ks-solver-cpp 0.30, bun-sourcemap-leak 0.27, glycan-ms2-elucidation
0.17, interleaved-vigenere 0.13 GB. **The next stage needs none of them** (it runs on Terminal-Bench 2.0 tasks).
Their layers are build-cache records as well (the "shared" records of C): removing the images alone frees little
until the cache is pruned too. Whether another lane still uses them is not known to this lane.
**Not a removal candidate** (owner's ruling, 2026-12-29): name and date do not distinguish them from other work;
they stay out of every removal figure until ownership and non-use are confirmed.

## C. Build cache (457 records, 86.53 GB; Docker: 28.9 GB reclaimable)

| Created | Shared with an image: records, GB | Private (reclaimable): records, GB | Last used | Whose |
|---|---|---|---|---|
| 2025-11-18 to 11-20 | 109, 36.9 | 0, 0 | 13 months ago (one group 11 days ago) | not ours: another project's image builds (speech-synthesis and web images of November 2025) |
| 2026-12-18 | 7, 1.35 | 3, 0.00 | 11 days ago | within this project's period |
| 2026-12-19 | 45, 14.77 | 69, 16.08 | 3-9 days ago | within this project's period |
| 2026-12-20 | 23, 0.24 | 118, 10.52 | 3-9 days ago | within this project's period |
| 2026-12-24 | 0, 0 | 20, 0.85 | 4 days ago | within this project's period |
| 2026-12-25 | 33, 4.36 | 30, 1.45 | 3 days ago | within this project's period |

All 28.9 GB that Docker calls reclaimable were created 2026-12-18 to 12-25. By their recorded build steps (a Lean
cache download of 10.24 GB, an opam/Coq set-up, a font download, rustup, conda, pip, apt) they are image builds of
benchmark tasks: the `tbpre-*` builds of B and, possibly, builds by other lanes - this lane did not open any
evaluation task's files to tell the two apart, and has no build of its own in these records (the sealed harness and
its tests build nothing: they use declared, pulled images and `docker commit`). One 10.24 GB record of 2026-12-19 is
taken as private because only so do the records sum to Docker's 28.9 GB. **The next stage needs none of the cache.**
Its removal would make the next build of any Terminal-Bench 4.1 task image start cold.

## D. Other objects

* `python:3.12-slim` (120 MB; our seal tests and sandboxes) and `ubuntu:24.04` (78 MB): needed, small.
* Label `housho.seal` (the only objects the sealed harness creates and removes itself): 0 images, 0 containers.
* NOT ours, not to be touched by this lane: 23 images (105.8 GB, 51.1 GB unique; among them one of 28.9 GB), 9
  containers (one running), 5 volumes (49.44 GB, all in use), the build cache of November 2025.

## E. What removal would free, net of re-pulls (ARITHMETIC on Docker's figures; NOTHING is removed - the owner has not approved any deletion)

| If removed | Frees about | Cost |
|---|---|---|
| nothing | 0: 28.8 GB free, first screening pass of option A planned at 14 slots | - |
| private build cache (C): 240 records | 28.9 GB by arithmetic -> about 57.7 GB free, 8 slots; shared layers may free less | cold rebuild of Terminal-Bench 4.1 task images later (other lanes) |
| the five task images not needed (A) | 4.3 GB | re-pull if a later stage takes them |
| the 17 needed task images (A) | 0 net | 36.7 GB would be pulled again before the screen |
| `tbpre-*` images (B) | not a candidate | ownership and non-use not confirmed |

The earlier row "cache, `tbpre-*` and the five images: about 84 GB, 5 slots" is WITHDRAWN.

## F. Procedure for the build cache, PREPARED AND NOT EXECUTED (waits for the owner's personal approval, relayed explicitly)

Dry listing taken 2026-12-29 with `scripts/tts_build_cache_listing.py before <dir>` (read-only; the script holds no
prune call): of 457 records, the TARGET is **240 records, 28.90 GB** - exactly the records that are private (not
shared with any image), reclaimable (not in use) and created 2026-12-18 to 12-25 UTC (204 regular, 36 local-source;
last used 3-11 days ago). KEPT: 217 records, 57.63 GB - all 109 records of November 2025 and every record shared
with an image (the `tbpre-*` layers among them). No kept record has a target as its parent; 18 targets have a kept
parent, which stays.

1. **Before.** `python3 -I scripts/tts_build_cache_listing.py before <dir>` again, immediately before: saves
   `docker system df -v`, `docker buildx du --verbose` (id, created, last used, size, shared, reclaimable, parents,
   usage count per record), every image with its layers, every container with its image, the free bytes of the
   Docker root, `target_ids.txt` and `keep_ids.txt`. The target list is the one approved, not a fresh guess: if it
   differs from the listing shown to the owner, stop.
2. **Removal, one record per call, by exact id:**
   `while read -r id; do docker buildx prune --force --filter "id=$id"; done < <dir>/target_ids.txt`
   Why this cannot touch anything else: the `id` filter matches one record (checked read-only:
   `docker buildx du --filter id=<id>` lists exactly that record; two `id` filters in one call are rejected with
   "filters expect only one value"), no `--all`, no age or size option, no image, container or volume command. A
   creation-time filter does not exist, and the age filter `until=` selects by last use and takes the November 2025
   records first (checked read-only: `docker buildx du --filter until=240h` lists them) - it is NOT used. Not
   testable without pruning, hence checked in step 3: whether a call also drops records beyond the one named.
3. **After.** `python3 -I scripts/tts_build_cache_listing.py after <dir>`: saves the same listings again and reports
   target records removed and left, records NOT on the target list that are gone (must be none; the script exits 1
   if any), and "actually freed" = free bytes of the Docker root after minus before, beside the 28.9 GB arithmetic.
   A removed cache record cannot be restored, only rebuilt.
