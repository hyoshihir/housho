# Global / Local K/V: dynamic division of the memory (design note)

Branch `muse-kvalloc`. Every new behaviour is behind a switch that is OFF by default; no default changed.
Marks: **MEASURED-GPU**, **MEASURED-CPU** (the engine's page manager on the CPU, no model), **ARITHMETIC**,
**HYPOTHESIS**. Synthetic workloads; not Terminal-Bench. Results: `results/kvalloc/README.md`.

## 1. What exists

Muse Glimmer 1.5 30B: 52 layers, 13 global (whole context) and 39 local (2,048 window). K/V is float16 in pages
of 64 positions, one `KvManager` per pool (`include/housho/native/cuda/kv.h`, `src/native/cuda/kv.cu`):

| | planes | page bytes | holds per sequence |
|---|---:|---:|---|
| Global pool | 13 | 851,968 | `ceil(n / 64)` pages, for ever |
| Local pool | 39 | 2,555,904 | at most 33 pages between steps (window), whatever its length |

* **Allocation.** Each manager `cudaMalloc`s its whole pool in its constructor (`kv.cu:35`) and starts with every
  page on its free list. `alloc_gpu` (`kv.cu:480`) pops the free list; with the host tier it first evicts the least
  recently used sequence outside the step. Nothing grows or shrinks after start.
* **The split** (`muse_model.cu:110-156`, arithmetic now in `kv_arena.h:39`): the budget (`HOUSHO_NATIVE_KV_GIB`)
  is divided so that the number of sequences of ONE reference length (`HOUSHO_MUSE_KV_REF_CTX`, default the slot's
  maximum) is largest; `HOUSHO_MUSE_KV_SPLIT_SURPLUS` hands a capped Global pool's surplus to Local.
* **References / copy on write / snapshots.** `ref_[handle]` counts the slots holding a page; `fork` (`kv.cu:711`)
  copies the page list; `append` (`kv.cu:669`) copies a shared last page before writing; a snapshot is a fork that
  is not stepped. A page reaches the free list only in `unref` (`kv.cu:549`) when the last reference goes.
* **Ring.** `trim` (`kv.cu:645`) drops the stepping slot's references to Local pages wholly outside its window.
* **Host tier.** A GPU page leaves through `pending_` and becomes free in `reap` (`kv.cu:367`) only when the CUDA
  event of the copy (or of the kernels enqueued so far) has completed.
* **Admission.** `step_fits` (`kv.cu:794`) per pool; the scheduler refuses a prompt with "KV cache is full" when
  nothing is running and no waiting prompt fits beside what idle contexts hold (`scheduler.cpp:1731`).

**The observation that makes the cheap scheme possible** (ARITHMETIC, from the table): a Local page is exactly
**3** Global pages (39 = 3 x 13 planes, same row width). And a kernel addresses a row as
`base + ((page * n_planes + plane) * 64 + row) * width` (`muse_attn.cu:56`, `muse_layer.cu:134,168`). If both pools
are given the SAME base pointer into ONE buffer, Local page `c` and Global pages `3c, 3c+1, 3c+2` are the same bytes.
"Which pool has chunk `c`" is then host bookkeeping: there is no boundary to move and no kernel to change.

## 2. Candidate schemes, cheapest first

| # | scheme | what changes | cost | status |
|---|---|---|---|---|
| 0 | fixed split, another reference length | an environment variable | none | existing (128 / 128 at 16K, MEASURED-GPU) |
| 1 | **start-up automatic split** from a declared or observed mix of lengths | pool sizes at start (`kv_arena.h:83`) | ~25 lines, sizes only | prototyped: `HOUSHO_MUSE_KV_SPLIT_AUTO` |
| 2 | **shared arena, chunk = 1 Local page = 3 Global pages** | where the free pages come from; no kernel, no copy | ~150 lines in `kv.cu`, ~60 in `muse_model.cu` | prototyped: `HOUSHO_MUSE_KV_SHARED` |
| 3 | 2 + eviction across pools (evict idle Global pages to host to make chunks for Local, and the reverse) | victim choice across managers | medium; needs the host tier | not built (section 6) |
| 4 | movable boundary between two contiguous pools | page indices near the boundary must be free or copied | copies live K/V or waits indefinitely | rejected: 2 gives the same without copies |
| 5 | per-plane pages (1 plane = 65,536 B) with one free list | every kernel's addressing (page per plane), page tables x 52 | large redesign | rejected up front |
| 6 | compaction of Global holes by copying pages | copies live K/V | forbidden by the instruction ("without copying") | not built |

Scheme 2 in one paragraph: `KvArena` (`kv_arena.h:109`) owns a list of free chunks and, per chunk, which pool has
it. A manager built with an arena has no buffer and no page of its own; when its free list is empty it takes a chunk
(`arena_take`, `kv.cu:129`: 3 pages for Global, 1 for Local), and the moment every page of a chunk is back on its
free list the chunk returns to the arena (`free_push`, `kv.cu:107`). Handles, reference counts, copy on write, trims,
tiers and events are the same code as before, untouched.

## 3. Compatibility

| existing mechanism | why it still holds on the arena |
|---|---|
| reference counts, forks, snapshots | a chunk leaves a pool only when all its pages are on the free list, and a page gets there only through `unref` at reference count 0 (unchanged). A page any fork or snapshot holds pins its chunk. |
| copy on write | allocates the private page through the same `alloc()`; source and target are pages of the same pool |
| ring (window trims) | `trim` frees through `unref`; a freed Local page is a whole chunk and can serve either pool at once |
| host tier, CUDA events | a GPU page still becomes free only in `reap` after its event completed; the chunk moves after that, so the other pool's transfer stream can never meet a copy in flight. Host pages stay per pool (they are not GPU memory). |
| strict page table, `HOUSHO_MUSE_KV_CHECK` | page indices are per pool as before (index space = chunks x pages per chunk); the check kernel is unchanged |
| poison on allocation / on free | per page, unchanged; a chunk that changes pool is poisoned by its new owner's `alloc()` |
| "a step cannot fail after admission" | admission is joint (`muse_kv_pools.h`, `muse_kv_joint`): both shortfalls in chunks must fit the arena together; while the Global pool allocates, the chunks promised to Local are held (`muse_model.cu:308`) |
| logical vs physical position | untouched: the device page table maps logical page -> physical page per pool |
| disk tier | the ring has none (unchanged); the arena requires the ring |

Output: the kernels read the same rows through a page table with other numbers in it. Reply hashes must be equal to
the fixed path's wherever both complete (pass rule in `benchmarks/coop/PROTOCOL-kvalloc.md`).

## 4. Minimum reservation, different page sizes, fragmentation

* **Minimum reservation.** `KvArena::set_min`: chunks the other pool can never take. Defaults: Local = one window +
  a step's headroom (`lps + headroom` pages), Global = one sequence of the maximum length + headroom; override with
  `HOUSHO_MUSE_KV_SHARED_MIN_LOCAL` / `_MIN_GLOBAL` (pages). A reservation is a floor on what a pool can get, not
  memory it holds: an idle pool holds nothing.
* **Page sizes.** Handled by the 3:1 ratio. The switch is ignored (with a message) for a model whose plane counts
  are not a whole ratio. General sizes would need scheme 5.
* **Fragmentation exposure.** Local: none (page = chunk). Global: a chunk returns only when all 3 of its pages are
  free; pages of sequences that prefill together are interleaved, so a chunk can be pinned by one page of a
  long-lived sequence. Bounds (ARITHMETIC): at most 2 free pages per held chunk are stranded, i.e. Global holds at
  most 3x the bytes it uses, and the stranded pages remain usable BY Global (holes are filled before the pool grows,
  `kv.cu:480`); they are lost only to Local. Measured as `global holes / global pages held` (`frag_max`).
* **Counter-measure tried.** `HOUSHO_MUSE_KV_SHARED_AFFINITY=1`: a slot uses the remaining pages of the chunk taken
  for it before any other free page. **Failed first version, kept on record:** it took a NEW chunk instead of a hole
  in another sequence's chunk; under the host tier the Global pool then held 342 of 360 chunks with a quarter of its
  pages in use and Local was refused 9,505 of 16,466 steps (MEASURED-CPU, `kv_arena_test --host 1 --affinity 1`,
  seed 3). The fix is that holes are always used before the pool grows; affinity only orders the free pages.

* **Arena size.** The fixed split never allocates more than its pools could reference (`max_positions` per slot);
  the first arena took the whole budget: few_long at 48 GiB, reserved VRAM 64,267 MiB against 33,767 MiB
  (MEASURED-GPU) with the same 4.44 GB of K/V in use. `HOUSHO_MUSE_KV_SHARED_CAP=1` (default off, `kv_arena.h`
  `muse_kv_arena_chunks`): chunks = min(budget, ceil(Gcap / 3) + Lcap), the two caps of the fixed split. Safe
  because the Global pool grows only when every page it holds is in use, so it never holds more than
  ceil(peak in use / 3) chunks. CPU: all slots at maximum length fit with 0 refused steps (negative control with
  fewer chunks refuses); few_long at 48 GiB 19.553 GB of pools against 51.537 (ARITHMETIC; fixed 19.551). Not yet
  measured on the GPU. With the host tier a page is not free until its event completes, so a transient shortfall
  the uncapped arena would not have is possible in principle (0 in the CPU test at event lag 0 - 3).

## 5. What was prototyped first, and why

1. **Scheme 1** first: sizes only, no new state, and it answers "is knowing the mix at start enough?".
2. **Scheme 2** next: the smallest change that removes the split altogether, with no copy of live K/V.
3. Before any GPU time: the page manager itself is compiled for the CPU against a shim of the 20 CUDA calls it makes
   (`tests/cuda_shim/`, `tests/kv_cpu.cpp`), so that ownership is tested on the real code:
   `tests/kv_arena_test.cpp` (random steps / forks / snapshots / releases / evictions / prefetches; every row a step
   may read compared with what was written; fixed vs arena; a negative control that must fail), and the scripted
   engine gets a Muse page model driven like `MuseGpu` (`HOUSHO_MOCK_KV_MUSE_GIB`), on which `hier_bench --mode kvmix`
   replays the GPU workloads in seconds. Check of the model against the GPU: 120 x 2K + 8 x 32K at 48 GiB gives
   99 / 128 (default), 57 / 128 (64K reference), 128 / 128 (16K reference) on the CPU page model, and the pool sizes
   4,640 / 46,572; the GPU measured 99 / 128, 128 / 128 and the same sizes.

## 6. Not done, and limits

* **Eviction across pools (scheme 3).** With the host tier each pool still evicts only its own pages. A step whose
  Local shortfall could be met by sending idle Global pages to the host is refused (conservatively, before anything
  changes). The shim cannot show stream-ordering errors, so this needs GPU slots of its own.
* **Observed mix.** The automatic split takes a declared mix; "observed" is the same variable fed from the previous
  run's summary (`kvmix.py`), not an on-line estimator.
* The CPU page model has no clock: its times are not measurements.
