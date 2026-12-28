#!/usr/bin/env python3
"""One row of the digest-layout comparison from a job's logs (aggregates only; development runs).
usage: digest_layout_row.py <job dir>
Fetch behaviour: memory-tool calls and the characters they returned (session counters), per compaction; and a PROXY
for "a needed result was not fetched": agent commands issued after a compaction that had already been issued before
it in the same session with the same output (the step was done again instead of read back)."""
import collections, glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stall_rating_packets import sessions, jl  # noqa: E402

job = sys.argv[1]
T = collections.Counter()
for f in glob.glob(os.path.join(job, 'serve/s*/session.json')):
    try:
        r = json.load(open(f)).get('result') or {}
    except (OSError, ValueError):
        continue
    T['sessions'] += 1
    for k in ('turns', 'compactions', 'compactions_stall', 'compact_evaluated', 'compact_reused', 'mem_calls', 'mem_chars', 'digest_restarts', 'stalls', 'stall_appends'):
        T[k] += int(r.get(k) or 0)
layout = set()
for s in sessions(job):
    ev = [e for e in jl(os.path.join(job, 'serve/ledger', s['sid'] + '.events.jsonl')) if e.get('event') == 'compaction' and e.get('agent', 1) == 1]
    layout.update(e.get('layout', '') for e in ev)
    if not ev:
        continue
    first = min(int(e.get('turn', 0)) for e in ev)
    before = set()
    for t, calls in enumerate(s['per_turn']):
        for c in calls:
            k = (c['command'], c.get('output_bytes'), c.get('output_head'))
            if c['command'].startswith(('mkdir -p "$(dirname', "printf %s '")):
                continue
            if t < first:
                before.add(k)
            else:
                T['calls_after'] += 1
                T['redone_same_result'] += k in before
c = max(1, T['compactions'])
print('digest layout %s: sessions %d, turns %d, compactions %d (stall %d), stream restarts %d, rows evaluated again %d (reused %d), per compaction %.0f' % (
    sorted(layout) or ['(present)'], T['sessions'], T['turns'], T['compactions'], T['compactions_stall'], T['digest_restarts'], T['compact_evaluated'], T['compact_reused'], T['compact_evaluated'] / c))
print('   memory-tool calls %d (%.2f per compaction), characters brought back %d (about %d rows, %.0f per compaction); after a first compaction: agent calls %d, of them the same command with the same result as before it %d (proxy for redone instead of fetched)' % (
    T['mem_calls'], T['mem_calls'] / c, T['mem_chars'], T['mem_chars'] / 3.2, T['mem_chars'] / 3.2 / c, T['calls_after'], T['redone_same_result']))
