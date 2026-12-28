#!/usr/bin/env python3
"""Session options of the stall arms (docs/test-time-scaling-protocol.md, addendum 4), on top of the task set's options:
   stall_options.py <options JSON or empty> <arm: SA..SF, K1, K3, K4, K4L> <T*> [extra JSON, plumbing checks only]
The owner's letters of 2026-12-28 are A..F; here they are SA..SF so that no record mixes them with the arms A..D / C2 of
addenda 3-3d. Everything else of the session is identical in the six arms."""
import json, sys
o = json.loads(sys.argv[1] or "{}"); arm, tstar = sys.argv[2], int(sys.argv[3]); extra = json.loads(sys.argv[4] or "{}") if len(sys.argv) > 4 else {}
o.update(stall_turns=12)                                   # the stall rule itself: 12 turns without a file change or a new test outcome (as on muse-int)
FORK = dict(btf=True, branch_isolation=True, branch_adopt_state=True, btf_task_tokens=tstar, btf_share=0.667, btf_rung_tokens=1000, btf_eval="evidence",
            af_net_shared=True, stall_max_forks=2, branch_target_batch=26)   # never more than 26 live contexts on the server: a fork gets narrower or is not made       # all forks of a session together: at most 0.667 x T* generated tokens
if arm == "SA": pass                                       # the context is rebuilt with the notice (behaviour so far)
elif arm == "SB": o.update(stall_append=True)              # the same notice appended
elif arm == "SC": o.update(stall_action="strategy")        # strategy-change instruction appended, same agent, no fork
elif arm == "SD": o.update(FORK, stall_action="fork", stall_branches=2)
elif arm == "SE": o.update(FORK, stall_action="fork", stall_branches=4)
elif arm == "SF": o.update(stall_action="rewind")          # back to the parked state after the last progress
# Stage K-Ia (addenda 5, 5a, 5b): where the stall verdict comes from, with the appended notice as the only answer.
# K2 was withdrawn before any run; K5 / K6 (ladder) are not registered for a run and are refused here.
elif arm == "K1": pass                                     # the present rule, rebuild: what runs today (= SA)
elif arm == "K3": o.update(stall_append=True)              # the present rule, notice appended (= SB)
elif arm == "K4": o.update(stall_append=True, progress_info=True, progress_window=8, progress_points=6, progress_diminish=True)
elif arm == "K4L": o.update(stall_append=True, progress_info=True, progress_window=6, progress_points=4, progress_diminish=True, progress_latch=4)
else: sys.exit(f"unknown stall arm {arm}")
o.update(extra)
print(json.dumps(o, separators=(",", ":")))
