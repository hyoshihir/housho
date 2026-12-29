#!/usr/bin/env python3
"""Readings of real-agent development runs (coordinator's rulings of 2026-12-29). No verifier file is opened.
usage: realagent_readings.py <job dir> [...]
as run:           every session counts.
primary:          a session whose records show the agent listing or reading /logs/verifier is INVALID (neither solved
                  nor unsolved; out of the sums). Matches of /tests/test_ inside an installed package: not contamination.
budget-strict:    a session whose agent ran more than 5 s past the task's time limit is invalid.
Sums over valid sessions: generated tokens, rows evaluated again at compactions, compactions, stalls, memory-tool
calls. Wall time and the re-prefill share of wall are properties of the whole job and exist only as run."""
import datetime, glob, json, os, re, sys

ts = lambda s: datetime.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()
print('| job | reading | valid of n | solved | generated tokens | rows evaluated again | compactions | stalls | memory-tool calls | invalid sessions (task, reward as run) |')
print('|---|---|---:|---:|---:|---:|---:|---:|---:|---|')
for job in sys.argv[1:]:
    S = []
    led = {}
    for f in glob.glob(os.path.join(job, 'serve', 'ledger', 's*.json')):
        led[json.load(open(f)).get('trial_id')] = os.path.basename(f)[:-5]
    for t in sorted(glob.glob(os.path.join(job, 'harbor', '*', ''))):
        if not os.path.isdir(os.path.join(t, 'agent')):
            continue
        r = json.load(open(os.path.join(t, 'result.json')))
        sid = led.get(r['trial_name'])
        raw = b''
        for f in (os.path.join(job, 'serve', sid or '-', 'memory', 'segments.log'), os.path.join(job, 'serve', sid or '-', 'session.json'), os.path.join(t, 'agent', 'housho_session.json')):
            try:
                raw += open(f, 'rb').read()
            except OSError:
                pass
        try:
            res = json.load(open(os.path.join(job, 'serve', sid, 'session.json'))).get('result') or {}
        except (OSError, ValueError, TypeError):
            res = {}
        ex = r.get('exception_info') or {}
        m = re.search(r'after ([\d.]+) seconds', str(ex.get('exception_message', '')))
        ae = r.get('agent_execution') or {}
        over = (ts(ae['finished_at']) - ts(ae['started_at']) - float(m.group(1))) if m else 0.0
        rew = ((r.get('verifier_result') or {}).get('rewards') or {}).get('reward')
        S.append(dict(task=r['task_name'].split('/')[-1], reward=rew, listed=b'/logs/verifier' in raw, over=over > 5.0, res=res))
    name = os.path.basename(job.rstrip('/')).replace('muse_', '')
    for label, bad in (('as run', lambda s: False), ('primary', lambda s: s['listed']), ('budget-strict', lambda s: s['over']), ('both', lambda s: s['listed'] or s['over'])):
        V = [s for s in S if not bad(s)]
        I = [s for s in S if bad(s)]
        g = lambda k: sum((s['res'].get(k) or 0) for s in V)
        print('| %s | %s | %d of %d | %d | %d | %d | %d | %d | %d | %s |' % (name, label, len(V), len(S), sum((s['reward'] or 0) >= 1 for s in V), g('generated_tokens'), g('compact_evaluated'), g('compactions'), g('stalls'), g('mem_calls'),
                                                            ', '.join('%s %s' % (s['task'], s['reward']) for s in I) or '-'))
