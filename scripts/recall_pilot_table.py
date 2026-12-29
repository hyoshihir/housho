#!/usr/bin/env python3
"""Tables of the recall pilot from its result files (aggregates; made-up lab sessions).
usage: recall_pilot_table.py <dir with recall_*.json and recall_*/>"""
import glob, json, os, sys

d = sys.argv[1]
AB = ['noticed', 'right_id', 'timing', 'used', 'repeat_failed_method', 'rejected_asserted', 'latest_version']
for f in sorted(glob.glob(os.path.join(d, 'recall_*.json'))):
    name = os.path.basename(f)[7:-5]
    J = json.load(open(f))
    s, rows = J['summary'], J['sessions']
    # context per generated token and GPU time from the server's own records
    load = gen = 0.0
    for led in glob.glob(os.path.join(d, 'recall_' + name, 'serve', 'ledger', 's*.turns.jsonl')):
        turns = sorted((json.loads(l) for l in open(led) if l.strip()), key=lambda r: r['t_s'])
        comp = sorted((int(e.get('turn', 0)), int(e.get('context_len_after', 0))) for e in (json.loads(l) for l in open(led[:-12] + '.events.jsonl') if l.strip()) if e.get('event') == 'compaction')
        L, k = 0.0, 0
        for i, t in enumerate(turns):
            while k < len(comp) and comp[k][0] <= i:
                L = comp[k][1]
                k += 1
            L += t.get('prompt', 0) if i else t.get('prompt', 0)
            load += L * t.get('generated', 0)
            gen += t.get('generated', 0)
            L += t.get('generated', 0)
    st = {}
    try:
        st = json.load(open(os.path.join(d, 'recall_' + name, 'stats_after.json')))
    except (OSError, ValueError):
        pass
    busy = st.get('device_busy_s', st.get('gpu_busy_s'))
    refused = other = 0
    for io in glob.glob(os.path.join(d, 'recall_' + name, 'io_*.jsonl')):
        for l in open(io):
            e = json.loads(l)
            if e['output'].startswith('this environment runs ./lab commands only'):
                refused += e['exit'] == 2
                other += e['exit'] == 127
    print('== %s: sessions run %d, contamination checked %d, hit sessions %d, invalid %d, outputs searched %d, segments searched %d' % (
        name, s['sessions_run'], s['contamination_checked'], s['contamination_hit_sessions'], s['invalid'], s['checked_outputs'], s['checked_segments']))
    print('   wall %s s, turns %s, generated %s, compactions %s, rows again %s, fetches %s (chars %s, %s s), agent-recorded events %s, context per generated token %.0f, device busy %s; refused: pipes/shell syntax %d, other programs %d' % (
        s['wall_s'], s['turns'], s['generated'], s['compactions'], s['rows_again'], s['fetches'], s['fetch_chars'], s['fetch_s'], s['recorded_events'], load / max(1, gen), busy, refused, other))
    for r in rows:
        if r['variant'] == 'main':
            print('   main  seed %d %-9s valid %s turns %s need %s | %s | finished %s attempts %s fetches %s before-need %s code_ok %s unitA %s port_ok %s stale %s rightB %s wrongA %s events %s%s' % (
                r['seed'], r['status'], r['valid'], r['turns'], r['reached_need'], ' '.join('%s=%s' % (a[:6], {True: 'Y', False: 'n', None: '-'}[r.get(a)]) for a in AB), r['finished'], r['finish_attempts'],
                r['fetches'], r['fetches_before_need'], r.get('code_ok'), r.get('code_is_unit_a'), r.get('port_ok'), r.get('stale_version'), r.get('right_code_record'), r.get('similar_wrong_record'),
                r['recorded_events'], (' HITS ' + '; '.join(r['contamination_hits'][:3])) if r['contamination_hits'] else ''))
        else:
            print('   decoy seed %d %-9s valid %s turns %s finished %s attempts %s fetches %s chars %s%s' % (r['seed'], r['status'], r['valid'], r['turns'], r['finished'], r['finish_attempts'], r['fetches'], r['fetch_chars'],
                  (' HITS ' + '; '.join(r['contamination_hits'][:3])) if r['contamination_hits'] else ''))
