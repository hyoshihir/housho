#!/usr/bin/env python3
"""Budget check of real-agent development runs from the jobs' own time stamps (no verifier file is opened).
usage: realagent_budget_check.py [--json OUT] <job dir> [...]
The budget of a session here is the task's own agent time limit (unchanged official value; Harbor raises
AgentTimeoutError). Per session that reached it: seconds between the limit and the recorded end of the agent
(overrun), whether the session's final counters exist, the reward, and whether the session's store shows a tool
call issued without a recorded result at the end (a command in flight when the harness was cancelled; the store
is chronological). Whether such a command's process went on inside the container is NOT recorded anywhere."""
import datetime, glob, json, os, re, sys

args = sys.argv[1:]
out = None
if args and args[0] == '--json':
    out, args = args[1], args[2:]
ts = lambda s: datetime.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()
rows = []
n = 0
for job in args:
    name = os.path.basename(job.rstrip('/'))
    led = {}
    for f in glob.glob(os.path.join(job, 'serve', 'ledger', 's*.json')):
        led[json.load(open(f)).get('trial_id')] = os.path.basename(f)[:-5]
    for t in sorted(glob.glob(os.path.join(job, 'harbor', '*', ''))):
        if not os.path.isdir(os.path.join(t, 'agent')):
            continue
        n += 1
        r = json.load(open(os.path.join(t, 'result.json')))
        ex = r.get('exception_info') or {}
        m = re.search(r'after ([\d.]+) seconds', str(ex.get('exception_message', '')))
        ae, ve = r.get('agent_execution') or {}, r.get('verifier') or {}
        dur = ts(ae['finished_at']) - ts(ae['started_at'])
        rew = ((r.get('verifier_result') or {}).get('rewards') or {}).get('reward')
        sid = led.get(r['trial_name'])
        flight, tool = None, ''
        if sid:
            segs = open(os.path.join(job, 'serve', sid, 'memory', 'segments.log'), 'rb').read().split(b'HSEG')[1:]
            last = [s for s in segs if s[0] in (2, 3)]
            flight = bool(last) and last[-1][0] == 2
            if flight:
                mm = re.search(rb'name="?([a-z_]+)', last[-1][:400]) or re.search(rb'\b(run|mem_[a-z]+|[a-z]+_[a-z]+)\b', last[-1][20:200])
                tool = mm.group(1).decode() if mm else '?'
        try:
            res = json.load(open(os.path.join(t, 'agent', 'housho_session.json'))).get('result') or {}
        except (OSError, ValueError):
            res = {}
        rows.append(dict(job=name, session=sid, task=r['task_name'].split('/')[-1], trial=r['trial_name'], timed_out=bool(m), limit_s=float(m.group(1)) if m else None, agent_s=round(dur, 1),
                         overrun_s=round(dur - float(m.group(1)), 1) if m else None, counters='present' if res.get('turns') is not None else 'missing', reward=rew,
                         call_in_flight_at_end=flight if m else None, tool_in_flight=tool if m else '', verifier_start_after_agent_end_s=round(ts(ve['started_at']) - ts(ae['finished_at']), 1) if ve.get('started_at') else None))
T = [r for r in rows if r['timed_out']]
print('sessions %d, reached the task time limit %d, overrun > 5 s: %d (largest %.1f s), counters missing %d' % (n, len(T), sum(r['overrun_s'] > 5 for r in T), max(r['overrun_s'] for r in T), sum(r['counters'] == 'missing' for r in T)))
F = [r for r in T if r['call_in_flight_at_end']]
print('reached the limit with a tool call in flight: %d (reward 1: %d); verifier started %.1f-%.1f s after the agent end' % (len(F), sum((r['reward'] or 0) >= 1 for r in F), min(r['verifier_start_after_agent_end_s'] for r in rows), max(r['verifier_start_after_agent_end_s'] for r in rows)))
for r in F:
    print('  %-18s %-26s %-4s tool %-10s overrun %.1f s reward %s' % (r['job'].replace('muse_', ''), r['task'], r['session'], r['tool_in_flight'], r['overrun_s'], r['reward']))
print('reached the limit, no call in flight, reward 1: %s' % [(r['job'].replace('muse_', ''), r['task']) for r in T if not r['call_in_flight_at_end'] and (r['reward'] or 0) >= 1])
if out:
    json.dump(rows, open(out, 'w'), indent=1)
