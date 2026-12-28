#!/usr/bin/env python3
"""Second set of rating packets (fresh sample for detector version 2), enriched for likely stalls.

usage: stall_rating_packets2.py --out DIR --key-out FILE --exclude-key key1.csv --replay build/progress_replay
                                [--per-stratum 40,30,40,30] [--seed 20261229] <job dir> [...]

Population: the sessions that gave NO window to the first sample (--exclude-key). Windows of 12 turns:
  flagged     every recorded stall window of the present rule
  unflagged   the stretches outside those, cut into non-overlapping windows from the start of each stretch
Each window gets the verdict of the detector at its last turn (replay of the whole session, no resets) under the
three settings registered for version 2 (primary, version 1, latch variant); "new" = flagged by any of them.
Strata: present rule flagged x new flagged. A fixed number is drawn per stratum (as many as there are, if fewer),
round robin over the tasks; the key records stratum, its population, the number drawn and the weight
(population / drawn) for population weighting. Packets are the same as in the first set (same renderer), ids V###,
random order; they do not show the stratum or any verdict. The key goes to --key-out, away from the packets.
"""
import argparse, collections, csv, json, os, random, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stall_rating_packets import sessions, render  # noqa: E402
from progress_adapter import tools_of  # noqa: E402

SETTINGS = [('primary', 8, 6, True, 0), ('v1', 6, 4, True, 0), ('latch', 6, 4, True, 4)]     # window, points, diminishing, latch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--key-out', required=True)
    ap.add_argument('--exclude-key', required=True)
    ap.add_argument('--replay', required=True)
    ap.add_argument('--per-stratum', default='40,30,40,30')   # old+new, old only, new only, neither
    ap.add_argument('--seed', type=int, default=20261229)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    excl = set((r['job'], r['session']) for r in csv.DictReader(open(a.exclude_key)))
    ses = {}
    for job in a.jobs:
        for s in sessions(job):
            if (s['job'], s['sid']) not in excl:
                ses[s['job'] + '/' + s['sid']] = s
    lines = ''.join(json.dumps({'session': k, 'turn': t + 1, 'prose': '', 'tools': tools_of(s['per_turn'][t], 120.0)}) + '\n' for k, s in sorted(ses.items()) for t in range(len(s['turns'])))
    verd = {}
    for name, w, p, d, l in SETTINGS:
        out = subprocess.run([a.replay, '--window', str(w), '--min-points', str(p), '--diminish' if d else '--no-diminish', '--latch', str(l)], input=lines, capture_output=True, text=True, check=True).stdout
        v = collections.defaultdict(dict)
        for ln in out.splitlines():
            r = json.loads(ln)
            v[r['session']][r['turn']] = r['verdict'] in ('stall', 'tool_stoppage')
        verd[name] = v
    wins = []                                                 # (session key, first turn, old flagged)
    for k, s in sorted(ses.items()):
        n = len(s['turns'])
        covered = set()
        for lo, T in s['stalls']:
            if T - lo == 12:
                wins.append((k, lo, True))
            covered.update(range(lo, T))
        run = []
        for t in range(n + 1):
            if t < n and t not in covered:
                run.append(t)
            else:
                for j in range(0, len(run) - 11, 12):
                    wins.append((k, run[j], False))
                run = []
    strata = collections.defaultdict(list)
    for k, lo, of in wins:
        nf = {name: verd[name][k].get(lo + 12, False) for name, *_ in SETTINGS}
        strata[(of, any(nf.values()))].append((k, lo, of, nf))
    want = dict(zip([(True, True), (True, False), (False, True), (False, False)], [int(x) for x in a.per_stratum.split(',')]))
    chosen = []
    for st in sorted(want, reverse=True):
        by = collections.defaultdict(list)
        for x in strata[st]:
            by[ses[x[0]]['task']].append(x)
        for v in by.values():
            rnd.shuffle(v)
        got, tasks = [], sorted(by)
        while len(got) < want[st] and any(by[t] for t in tasks):
            for t in tasks:
                if by[t] and len(got) < want[st]:
                    got.append(by[t].pop())
        chosen += [(st, len(strata[st]), len(got)) + g for g in got]
        print('stratum present-rule %-5s new %-5s: population %d, drawn %d, weight %.2f, tasks %d' % (st[0], st[1], len(strata[st]), len(got), len(strata[st]) / max(1, len(got)), len(set(ses[g[0]]['task'] for g in got))))
    rnd.shuffle(chosen)
    os.makedirs(os.path.join(a.out, 'packets'), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.key_out)), exist_ok=True)
    with open(a.key_out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'half', 'task', 'job', 'session', 'first_turn', 'position', 'session_turns', 'new_primary', 'new_v1', 'new_latch', 'stratum_population', 'stratum_drawn', 'weight'])
        for i, (st, npop, ndrawn, k, lo, of, nf) in enumerate(chosen):
            s = ses[k]
            n = len(s['turns'])
            wid = 'V%03d' % (i + 1)
            open(os.path.join(a.out, 'packets', wid + '.txt'), 'w').write(render(s, lo, wid))
            w.writerow([wid, 'flagged' if of else 'unflagged', s['task'], s['job'], s['sid'], lo, 'start' if lo == 0 else 'middle' if lo < 2 * n / 3 else 'late', n,
                        int(nf['primary']), int(nf['v1']), int(nf['latch']), npop, ndrawn, '%.4f' % (npop / ndrawn)])
    print('sessions in the population %d, windows %d, packets %d' % (len(ses), len(wins), len(chosen)))


if __name__ == '__main__':
    main()
