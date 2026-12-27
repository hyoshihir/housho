#!/usr/bin/env python3
"""Compaction rebuild rows of two real-agent jobs, decomposed from their existing logs (no replay, no GPU).

usage: compaction_decomp.py <job dir A> <job dir B> [-o out.md]

Reads (never writes into a job directory, never opens harbor/ or any verifier file):
  serve/ledger/s*.json           task grouping only (the id is replaced by T01, T02, ... in the output)
  serve/ledger/s*.turns.jsonl    number of finished turns
  serve/ledger/s*.events.jsonl   compaction events: reason, evaluated, reused, context_len_before/after, turn, t
  serve/s*/session.json          result.rebuild_s, result.wall_s
  stats_before.json / stats_after.json   scheduler counters (prefill_again_rows, snapshot_hits, cached_tokens, ...)

Writes counts only: no task id, no trial id, no command, no text of a session.

The decomposition of the difference in rebuild rows (B - A), with n = compactions and m = mean rows per compaction:
  count term           (nB - nA) * mA     more or fewer compactions (agent behaviour: the stall rule counts turns)
  per-compaction term  nB * (mB - mA)     longer or shorter rebuilt contexts, or a different reused part
The two terms sum to the difference exactly (ARITHMETIC on MEASURED counters).
"""
import argparse
import collections
import glob
import json
import os


def load(job):
    sessions = []
    for f in sorted(glob.glob(os.path.join(job, 'serve/ledger/s*.json'))):
        j = json.load(open(f))
        s = j['session_id']
        base = os.path.join(job, 'serve/ledger', s)
        ev = [json.loads(l) for l in open(base + '.events.jsonl') if l.strip()] if os.path.exists(base + '.events.jsonl') else []
        turns = sum(1 for l in open(base + '.turns.jsonl') if l.strip()) if os.path.exists(base + '.turns.jsonl') else 0
        res = {}
        p = os.path.join(job, 'serve', s, 'session.json')
        if os.path.exists(p):
            res = json.load(open(p)).get('result', {})
        sessions.append(dict(task=j.get('task_id', ''), turns=turns, comp=[e for e in ev if e.get('event') == 'compaction'],
                             rebuild_s=res.get('rebuild_s'), wall_s=res.get('wall_s')))
    st = {}
    try:
        a = json.load(open(os.path.join(job, 'stats_after.json')))
        b = json.load(open(os.path.join(job, 'stats_before.json')))
        for k in ('prefill_rows', 'prefill_again_rows', 'cached_tokens', 'snapshot_hits', 'snapshot_misses', 'snapshot_evictions', 'prefix_waits', 'prefix_wait_timeouts'):
            if isinstance(a.get(k), (int, float)):
                st[k] = a[k] - (b.get(k) or 0)
    except (OSError, ValueError):
        pass
    return sessions, st


def summary(sessions):
    c = [e for s in sessions for e in s['comp']]
    n = len(c)
    d = dict(n=n, turns=sum(s['turns'] for s in sessions), sessions=len(sessions), sessions_without=sum(1 for s in sessions if not s['comp']))
    for k in ('evaluated', 'reused', 'context_len_before', 'context_len_after'):
        d[k] = sum(e[k] for e in c)
    d['stall'] = sum(1 for e in c if e['reason'] == 'stall')
    d['stall_rows'] = sum(e['evaluated'] for e in c if e['reason'] == 'stall')
    d['budget'] = n - d['stall']
    d['budget_rows'] = d['evaluated'] - d['stall_rows']
    d['not_closed'] = sum(1 for e in c if e['context_len_after'] != e['evaluated'] + e['reused'])   # rebuild rows that are neither evaluated nor reused
    base = min((e['reused'] for e in c), default=0)                                                  # the shortest reused part: the system prefix
    d['base'] = base
    d['longer'] = sum(1 for e in c if e['reused'] > base)
    d['longer_rows'] = sum(e['reused'] - base for e in c)
    first = sum(1 for s in sessions if s['comp'])
    d['later'] = n - first                                                                           # second and later compactions of a session
    d['later_longer'] = sum(1 for s in sessions for e in s['comp'][1:] if e['reused'] > base)
    d['first_longer'] = sum(1 for s in sessions if s['comp'] and s['comp'][0]['reused'] > base)
    d['rebuild_s'] = sum(s['rebuild_s'] or 0 for s in sessions)
    d['wall_s'] = sum(s['wall_s'] or 0 for s in sessions)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('-o')
    ap.add_argument('--labels', default='A,B')
    args = ap.parse_args()
    la, lb = args.labels.split(',')
    (sa, sta), (sb, stb) = load(args.a), load(args.b)
    A, B = summary(sa), summary(sb)
    out = []
    w = out.append
    w('| MEASURED (event logs, scheduler counters) | %s | %s |' % (la, lb))
    w('|---|---:|---:|')
    rows = [('sessions', 'sessions'), ('finished turns', 'turns'), ('compactions', 'n'), ('- cause stall', 'stall'), ('- cause budget', 'budget'),
            ('sessions without a compaction', 'sessions_without'), ('rows evaluated at compactions', 'evaluated'), ('- at stall compactions', 'stall_rows'),
            ('- at budget compactions', 'budget_rows'), ('rows taken from a snapshot at compactions', 'reused'),
            ('compactions where evaluated + reused != length after', 'not_closed'), ('shortest reused part (system prefix)', 'base'),
            ('compactions that reused more than the system prefix', 'longer'), ('- of them a first compaction of its session', 'first_longer'),
            ('second and later compactions of a session', 'later'), ('- of them reused more than the system prefix', 'later_longer'),
            ('rows reused beyond the system prefix', 'longer_rows')]
    for name, k in rows:
        w('| %s | %d | %d |' % (name, A[k], B[k]))
    for name, k in (('mean length before', 'context_len_before'), ('mean length after', 'context_len_after'), ('mean rows evaluated', 'evaluated'), ('mean rows reused', 'reused')):
        w('| %s (per compaction) | %.0f | %.0f |' % (name, A[k] / max(1, A['n']), B[k] / max(1, B['n'])))
    w('| share of the rebuilt context taken from a snapshot | %.1f %% | %.1f %% |' % (100.0 * A['reused'] / max(1, A['context_len_after']), 100.0 * B['reused'] / max(1, B['context_len_after'])))
    w('| rebuild time, summed over sessions (s) | %.1f | %.1f |' % (A['rebuild_s'], B['rebuild_s']))
    for k in sorted(set(sta) | set(stb)):
        w('| scheduler: %s | %s | %s |' % (k, sta.get(k, ''), stb.get(k, '')))
    w('')
    mA, mB = A['evaluated'] / max(1, A['n']), B['evaluated'] / max(1, B['n'])
    diff = B['evaluated'] - A['evaluated']
    w('| decomposition of the difference in rebuild rows (ARITHMETIC) | rows | share |')
    w('|---|---:|---:|')
    w('| difference %s - %s | %+d | 100.0 %% |' % (lb, la, diff))
    ct, pt = (B['n'] - A['n']) * mA, B['n'] * (mB - mA)
    w('| count term: (%d - %d) compactions x %.0f rows | %+.0f | %.1f %% |' % (B['n'], A['n'], mA, ct, 100.0 * ct / diff if diff else 0))
    w('| per-compaction term: %d x (%.0f - %.0f) rows | %+.0f | %.1f %% |' % (B['n'], mB, mA, pt, 100.0 * pt / diff if diff else 0))
    la_, lr_ = (B['context_len_after'] / max(1, B['n']) - A['context_len_after'] / max(1, A['n'])), (B['reused'] / max(1, B['n']) - A['reused'] / max(1, A['n']))
    w('| - of it longer rebuilt context: %d x %+.0f | %+.0f | |' % (B['n'], la_, B['n'] * la_))
    w('| - of it smaller reused part: %d x %+.0f | %+.0f | |' % (B['n'], -lr_, -B['n'] * lr_))
    w('')
    ta, tb = collections.defaultdict(list), collections.defaultdict(list)
    for s in sa:
        ta[s['task']].append(s)
    for s in sb:
        tb[s['task']].append(s)
    w('| task (trials summed) | trials | turns %s | turns %s | compactions %s | compactions %s | rows %s | rows %s | difference |' % (la, lb, la, lb, la, lb))
    w('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i, t in enumerate(sorted(set(ta) | set(tb))):
        x, y = ta.get(t, []), tb.get(t, [])
        rx, ry = sum(e['evaluated'] for s in x for e in s['comp']), sum(e['evaluated'] for s in y for e in s['comp'])
        w('| T%02d | %d/%d | %d | %d | %d | %d | %d | %d | %+d |' % (i + 1, len(x), len(y), sum(s['turns'] for s in x), sum(s['turns'] for s in y),
                                                                 sum(len(s['comp']) for s in x), sum(len(s['comp']) for s in y), rx, ry, ry - rx))
    text = '\n'.join(out) + '\n'
    if args.o:
        open(args.o, 'w').write(text)
    print(text, end='')


if __name__ == '__main__':
    main()
