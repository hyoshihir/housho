#!/usr/bin/env python3
"""Second run of the pilot's contamination search with the adjudicated exclusion (docs/muse-memory-tiers.md section 8):
the runtime's own mem_search result header "[kind, agent N] score N" is removed by its exact pattern before the same
search (same word lists, same rules: benchmarks/recall/run_battery.py contamination()). Nothing on record is changed.
usage: recall_pilot_recheck.py <pilot dir>"""
import glob, json, os, re, sys, tempfile

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(W, 'benchmarks', 'recall'))
sys.path.insert(0, os.path.join(W, 'benchmarks', 'harness'))
import lab, run_battery  # noqa: E402

HEADER = re.compile(rb'\[[a-z_]+, agent \d+\] score -?[0-9.]+(e-?\d+)?\n')
d = sys.argv[1]
tmp = tempfile.mkdtemp(prefix='recheck_')
states = {}
for variant, seeds in (('main', range(11, 17)), ('decoy', (21, 22))):
    for seed in seeds:
        sd = os.path.join(tmp, '%s_%d' % (variant, seed))
        os.makedirs(sd)
        lab.call(['init', str(seed), variant], sd)
        states[(variant, seed)] = json.load(open(os.path.join(sd, 'state.json')))
tot = dict(sessions=0, hit=0, outputs=0, segments=0, headers=0, unmatched=0)
for f in sorted(glob.glob(os.path.join(d, 'recall_*.json'))):
    name = os.path.basename(f)[7:-5]
    stores = {}
    for sl in glob.glob(os.path.join(d, 'recall_' + name, 'serve', 's*', 'memory', 'segments.log')):
        raw = open(sl, 'rb').read()
        own = [k for k, st in states.items() if (st['token'] if k[0] == 'decoy' else st['code_b']).encode() in raw and (k[0] == 'decoy') == (b'session token:' in raw)]
        if len(own) == 1:
            stores[own[0]] = (sl, raw)
        else:
            tot['unmatched'] += 1
    hits_by = {}
    for key, st in states.items():
        if key not in stores:
            hits_by[key] = ['no store identified for this session']
            continue
        sl, raw = stores[key]
        tot['headers'] += len(HEADER.findall(raw))
        filt = os.path.join(tmp, '%s_%s_%d.log' % (name, key[0], key[1]))
        open(filt, 'wb').write(HEADER.sub(b'\n', raw))
        sid = os.path.basename(os.path.dirname(os.path.dirname(sl)))
        try:
            trial = json.load(open(os.path.join(d, 'recall_' + name, 'serve', 'ledger', sid + '.json'))).get('trial_id') or ''
        except (OSError, ValueError):
            trial = ''
        others = [[str(o[k]) for k in ('code_a', 'code_b', 'token')] for k2, o in states.items() if k2 != key]
        hits, n_io, n_seg = run_battery.contamination(st, others, os.path.join(d, 'recall_' + name, 'io_%s_%d.jsonl' % key), {'workspace': '/lab', 'task_id': 'lab', 'trial_id': trial}, filt, None)
        hits_by[key] = hits
        tot['outputs'] += n_io
        tot['segments'] += n_seg
    tot['sessions'] += len(hits_by)
    tot['hit'] += sum(bool(h) for h in hits_by.values())
    print('%-6s sessions %d, with a hit after the exclusion %d %s' % (name, len(hits_by), sum(bool(h) for h in hits_by.values()), {('%s %d' % k): h[:4] for k, h in hits_by.items() if h} or ''))
print('TOTAL: sessions %(sessions)d, outputs searched %(outputs)d, segments searched %(segments)d, headers excluded by exact pattern %(headers)d, stores not identified %(unmatched)d, sessions with a hit %(hit)d' % tot)
