# Plumbing slot through the sealed harness (addendum 5c): `6s01_tts_KS_seal_plumbing`, 2026-12-29

A PLUMBING RUN on development tasks: in no table of any arm, not compared with K-Ia, not official. One slot, six
sessions at once (two each of three tasks, both sessions of a task with seed 9404), K3 settings, `HOUSHO_SEAL=1`,
frozen binary of K-Ia. Script 21:02:34-21:20:32 JST (18.0 min, cool-down 121 s included); GPU 83 C before
cool-down, 68 C at start, 85 C maximum. MEASURED, single run.

| Session | Reward | Seal outcome | Writable layer | Changed paths | Commit s | Whole seal s | Free disk before / after commit (GB) | Scoring paths at start / at seal / created | /dev/shm files | Cut at budget |
|---|---|---|---|---|---|---|---|---|---|---|
| bn-fit-modify 1 | 1.0 | ok | 423 MB | 11,005 | 1.66 | 3.73 | 25.57 / 25.12 | none / none / 0 | 0 | no |
| bn-fit-modify 2 | 1.0 | ok | 423 MB | 11,005 | 1.54 | 3.44 | 26.02 / 25.57 | none / none / 0 | 0 | no |
| mteb-retrieve 1 | 1.0 | ok | 194 MB | 176 | 0.27 | 2.99 | 23.51 / 23.25 | none / none / 0 | 0 | no |
| mteb-retrieve 2 | 1.0 | ok | 194 MB | 176 | 0.27 | 2.21 | 25.36 / 25.17 | none / none / 0 | 0 | no |
| rstan-to-pystan 1 | 1.0 | ok | 2.85 GB | 35,566 | 8.39 | 11.19 | 24.61 / 21.67 | none / none / 0 | 0 | no |
| rstan-to-pystan 2 | 1.0 | ok | 2.89 GB | 36,573 | 7.37 | 9.91 | 25.84 / 22.86 | none / none / 0 | 0 | no |

* Reward 1 arrived through the sealed path on a benchmark task: 6 of 6 (a plumbing fact; no rate).
* Every seal was triggered by the session's own end; no session reached the budget, so the cut-at-budget path
  was NOT exercised on a real session (fields recorded as "no", 0 commands in flight). Pause 0.20-0.28 s after
  the session's end; verifier started 2.4-11.4 s after the seal; limits equal in all six; counters final.
* Disk (Docker root sampled every 5 s, 191 samples): 28.82 GB free at the start, **12.49 GB at the lowest**,
  28.82 GB after the slot: peak use 16.33 GB for six sessions. The six writable layers sum to 6.97 GB; each
  commit took its layer once more (0.19-2.98 GB, seen in the before/after figures) until the agent's container
  was removed; never more than one container was paused at a time. The remainder of the peak is not decomposed
  by these records (the verifier containers' own writes are a candidate; HYPOTHESIS). The disk guard (10 GB
  must remain free after the layer) did not fire; its margin at the lowest sample was 2.5 GB.
* Checks: contamination search 6 sessions, 1,877 kB of agent-visible records, 0 hits; no verifier file older
  than the agent's end; nothing with our label left; no server error line. The slot watcher stopped with
  "6 trials for 3 tasks": that is its own expectation of one trial per task, and two per task were registered.
  The contamination script's timing check flagged 2 trials for the same reason (it pairs sessions by task name);
  re-checked per trial by the ledger's trial identifier: session end -> seal 0.0-0.1 s, seal before the verifier
  in all six.
