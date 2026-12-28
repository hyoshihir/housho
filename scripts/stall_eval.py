#!/usr/bin/env python3
"""The registered old-vs-new comparison of the stall verdict (docs/muse-stall-survey.md, registration of 2026-12-28).

usage: stall_eval.py --key key.csv --answers DIR --replay build/progress_replay [--phase agreement|tune|final] <job dir> [...]

Phases, in the registered order (each prints aggregates only; nothing of the packets is printed):
  agreement  kappa and reference labels; the detector is not run
  tune       + the grid on the tuning half (odd ids); prints the chosen setting; the held-out half is not evaluated
  final      + ONE evaluation of the chosen setting on the held-out half (even ids), population weighting, time to
             intervention over all sessions, the start-of-session windows
Key and answers are local files outside the repository.
"""
import argparse, collections, csv, glob, itertools, json, math, os, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stall_rating_packets import sessions, jl  # noqa: E402
from progress_adapter import tools_of  # noqa: E402

LABELS = ['normal_exploration', 'true_stall', 'tool_stoppage', 'undecidable']
POS = ('true_stall', 'tool_stoppage')


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def rate(k, n):
    lo, hi = wilson(k, n)
    return '%d/%d' % (k, n) + (' = %.1f %% (95 %% %.1f-%.1f)' % (100.0 * k / n, 100 * lo, 100 * hi) if n else ' (no cases)')


def cohen(a, b):
    n = len(a)
    if n == 0:
        return float('nan')
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')


def fleiss(rows):                                            # rows: per item the list of labels (same number of raters)
    rows = [r for r in rows if r]
    N, n = len(rows), len(rows[0])
    cats = sorted(set(x for r in rows for x in r))
    pj = {c: sum(r.count(c) for r in rows) / (N * n) for c in cats}
    P = sum((sum(r.count(c) ** 2 for c in cats) - n) / (n * (n - 1)) for r in rows) / N
    Pe = sum(v * v for v in pj.values())
    return (P - Pe) / (1 - Pe) if Pe < 1 else float('nan')


def replay(binary, lines, window, points, dim, latch=0):
    out = subprocess.run([binary, '--window', str(window), '--min-points', str(points), '--diminish' if dim else '--no-diminish', '--latch', str(latch)],
                         input=lines, capture_output=True, text=True, check=True).stdout
    v = collections.defaultdict(dict)
    for l in out.splitlines():
        r = json.loads(l)
        v[r['session']][r['turn']] = r['verdict']
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs', nargs='+')
    ap.add_argument('--key', required=True)
    ap.add_argument('--answers', required=True)
    ap.add_argument('--replay', required=True)
    ap.add_argument('--phase', default='agreement', choices=['agreement', 'tune', 'final', 'tune2'])
    a = ap.parse_args()
    key = {r['id']: r for r in csv.DictReader(open(a.key))}
    ids = sorted(key)
    raters = []
    for f in sorted(glob.glob(os.path.join(a.answers, 'rater*.csv'))):
        lab = {}
        for l in open(f):
            p = l.strip().split(',', 3)
            if len(p) >= 2 and p[0] in key:
                lab[p[0]] = p[1].strip()
        raters.append(lab)
    R = len(raters)
    print('raters %d, windows %d (flagged %d, unflagged %d)' % (R, len(ids), sum(key[i]['half'] == 'flagged' for i in ids), sum(key[i]['half'] == 'unflagged' for i in ids)))
    for k, lab in enumerate(raters):
        print('  rater %d marginals: %s' % (k + 1, dict(collections.Counter(lab[i] for i in ids))))
    # agreement
    print('AGREEMENT (between LLM readers)')
    print('  four labels: Fleiss kappa %.3f; Cohen %s' % (fleiss([[lab[i] for lab in raters] for i in ids]),
          ', '.join('r%d-r%d %.3f' % (x + 1, y + 1, cohen([raters[x][i] for i in ids], [raters[y][i] for i in ids])) for x, y in itertools.combinations(range(R), 2))))
    binl = lambda l: 'intervene' if l in POS else 'no' if l == 'normal_exploration' else None
    keep = [i for i in ids if all(binl(lab[i]) for lab in raters)]
    print('  merged intervene / not (undecidable left out: %d windows left): Fleiss kappa %.3f; Cohen %s' % (len(keep), fleiss([[binl(lab[i]) for lab in raters] for i in keep]),
          ', '.join('r%d-r%d %.3f' % (x + 1, y + 1, cohen([binl(raters[x][i]) for i in keep], [binl(raters[y][i]) for i in keep])) for x, y in itertools.combinations(range(R), 2))))
    print('  all raters the same label: %d of %d; votes for intervene per window: %s' % (sum(len(set(lab[i] for lab in raters)) == 1 for i in ids), len(ids),
          dict(sorted(collections.Counter(sum(lab[i] in POS for lab in raters) for i in ids).items()))))
    # reference labels
    ref = {}
    for i in ids:
        c = collections.Counter(lab[i] for lab in raters).most_common(1)[0]
        ref[i] = c[0] if c[1] >= (2 if R >= 3 else R) else None
    print('REFERENCE LABELS: %s; without a label %d' % (dict(collections.Counter(v for v in ref.values() if v)), sum(v is None for v in ref.values())))
    usable = [i for i in ids if ref[i] in POS or ref[i] == 'normal_exploration']
    pos = lambda i: ref[i] in POS
    old = {i: key[i]['half'] == 'flagged' for i in ids}
    tune = [i for i in usable if int(i[1:]) % 2 == 1]
    held = [i for i in usable if int(i[1:]) % 2 == 0]

    def table(name, S, verdict):
        P, N = [i for i in S if pos(i)], [i for i in S if not pos(i)]
        fp, miss = sum(verdict[i] for i in N), sum(not verdict[i] for i in P)
        print('    %-4s false positives %s; misses %s' % (name, rate(fp, len(N)), rate(miss, len(P))))
        return fp, len(N), miss, len(P)
    print('OLD RULE ON THE WHOLE SAMPLE (its verdict is the half): of the %d flagged windows the reference calls %s; of the %d unflagged windows %s' % (
        sum(old.values()), dict(collections.Counter(str(ref[i]) for i in ids if old[i])), sum(not v for v in old.values()), dict(collections.Counter(str(ref[i]) for i in ids if not old[i]))))
    # tool stoppage: mechanical criterion of the survey on the sampled windows (no detector involved)
    allses = {}
    for job in a.jobs:
        for s in sessions(job):
            allses[(s['job'], s['sid'])] = s
    slow_ids = []
    for i in ids:
        s = allses[(key[i]['job'], key[i]['session'])]
        lo = int(key[i]['first_turn'])
        wc = [c for k in range(lo, lo + 12) for c in s['per_turn'][k]]
        slow = [c for c in wc if c.get('exit_code') in (124, 137, -1) or float(c.get('dur_s') or 0) >= 60]
        tool_s = sum(float(c.get('dur_s') or 0) for c in wc)
        if slow and (len(slow) >= 2 or sum(float(c.get('dur_s') or 0) for c in slow) >= 0.5 * tool_s):
            slow_ids.append(i)
    print('WINDOWS WITH COMMANDS NOT RETURNING (survey criterion verify_stopped, mechanical): %d of %d (flagged %d, unflagged %d); rater labels on them: %s; reference: %s' % (
        len(slow_ids), len(ids), sum(old[i] for i in slow_ids), sum(not old[i] for i in slow_ids),
        [dict(collections.Counter(lab[i] for i in slow_ids)) for lab in raters], dict(collections.Counter(str(ref[i]) for i in slow_ids))))
    if a.phase == 'agreement':
        return
    # the detector, replayed on the sessions of the sampled windows
    samp = sorted(set((key[i]['job'], key[i]['session']) for i in ids))
    lines = ''.join(json.dumps({'session': '%s/%s' % k, 'turn': t + 1, 'prose': '', 'tools': tools_of(allses[k]['per_turn'][t], 120.0)}) + '\n' for k in samp for t in range(len(allses[k]['turns'])))

    def new_verdicts(w, p, d, latch=0):
        v = replay(a.replay, lines, w, p, d, latch)
        return {i: v['%s/%s' % (key[i]['job'], key[i]['session'])][int(key[i]['first_turn']) + 12] for i in ids}
    if a.phase == 'tune2':                                    # version 2 (latch), fixed on ALL windows of the first sample before a second sample is labelled
        P, N = [i for i in usable if pos(i)], [i for i in usable if not pos(i)]
        print('VERSION 2 TUNING, whole first sample: %d usable windows, reference positive %d, negative %d' % (len(usable), len(P), len(N)))
        res = []
        for w in (6, 8, 10, 12):
            for p in (2, 3, 4, 6):
                for d in (False, True):
                    for lf in (0, 1, 2):
                        nv = new_verdicts(w, p, d, lf * p)
                        fp = sum(nv[i] in ('stall', 'tool_stoppage') for i in N)
                        miss = sum(nv[i] not in ('stall', 'tool_stoppage') for i in P)
                        ba = ((1 - fp / len(N)) + (1 - miss / len(P))) / 2
                        res.append(((round(ba, 9), w, -p, not d, -lf), w, p, d, lf * p, fp, miss, ba))   # ties: longer window, lower threshold, diminishing off, shorter latch
        res.sort(reverse=True)
        for _, w, p, d, l, fp, miss, ba in res[:12]:
            print('    window %2d  points %d  diminishing %-3s  latch %2d  false positives %2d/%d  misses %2d/%d  balanced accuracy %.3f' % (w, p, 'on' if d else 'off', l, fp, len(N), miss, len(P), ba))
        print('  for comparison: version 1 setting (6 / 4 / on, no latch): %s; present rule: false positives %d/%d, misses %d/%d' % (
            ['false positives %d/%d, misses %d/%d' % (r[5], len(N), r[6], len(P)) for r in res if r[1:5] == (6, 4, True, 0)][0], sum(old[i] for i in N), len(N), sum(not old[i] for i in P), len(P)))
        print('  CHOSEN: window %d, threshold %d points, diminishing %s, latch %d points' % (res[0][1], res[0][2], 'on' if res[0][3] else 'off', res[0][4]))
        return
    print('TUNING HALF (odd ids): %d usable windows, reference positive %d, negative %d' % (len(tune), sum(pos(i) for i in tune), sum(not pos(i) for i in tune)))
    best, grid = None, []
    for w in (6, 8, 10, 12):
        for p in (1, 2, 3, 4, 6):
            for d in (False, True):
                nv = new_verdicts(w, p, d)
                P, N = [i for i in tune if pos(i)], [i for i in tune if not pos(i)]
                fp = sum(nv[i] in ('stall', 'tool_stoppage') for i in N)
                miss = sum(nv[i] not in ('stall', 'tool_stoppage') for i in P)
                ba = ((1 - fp / len(N)) + (1 - miss / len(P))) / 2 if N and P else float('nan')
                grid.append((w, p, d, fp, miss, ba))
                rank = (round(ba, 9), w, -p, not d)              # ties: longer window, lower threshold, diminishing off
                if best is None or rank > best[0]:
                    best = (rank, w, p, d)
    for w, p, d, fp, miss, ba in grid:
        print('    window %2d  points %d  diminishing %-3s  false positives %2d  misses %2d  balanced accuracy %.3f' % (w, p, 'on' if d else 'off', fp, miss, ba))
    _, w, p, d = best
    print('  CHOSEN: window %d, threshold %d points, diminishing %s' % (w, p, 'on' if d else 'off'))
    print('  tuning half, for the record:')
    nvt = new_verdicts(w, p, d)
    newb = {i: nvt[i] in ('stall', 'tool_stoppage') for i in ids}
    table('OLD', tune, old)
    table('NEW', tune, newb)
    if a.phase == 'tune':
        return
    print('HELD-OUT HALF (even ids), evaluated once: %d usable windows, reference positive %d, negative %d' % (len(held), sum(pos(i) for i in held), sum(not pos(i) for i in held)))
    table('OLD', held, old)
    table('NEW', held, newb)
    print('    NEW verdicts on the held-out half: %s; of them on reference positives: %s' % (dict(collections.Counter(nvt[i] for i in held)), dict(collections.Counter(nvt[i] for i in held if pos(i)))))
    # population weighting
    n_sessions = n_short = pop_unfl = pop_fl = 0
    first_old = []
    for job in a.jobs:
        for led in sorted(glob.glob(os.path.join(job, 'serve/ledger/s*.turns.jsonl'))):
            turns = [r for r in jl(led) if r.get('branch_id', 'a1') == 'a1']
            if not turns:
                continue
            n_sessions += 1
            n_short += len(turns) < 12
            st = sorted(int(e.get('turn', 0)) for e in jl(led[:-len('.turns.jsonl')] + '.events.jsonl') if e.get('event') == 'stall' and e.get('agent', 1) == 1)
            pop_fl += len(st)
            first_old.append(st[0] if st else None)
    for s in allses.values():
        covered = set()
        for lo, T in s['stalls']:
            covered.update(range(lo, T))
        run = 0
        for k in range(len(s['turns']) + 1):
            if k < len(s['turns']) and k not in covered:
                run += 1
            else:
                pop_unfl += run // 12
                run = 0
    nf, nu = sum(old.values()), sum(not v for v in old.values())
    wt = lambda i: pop_fl / nf if old[i] else pop_unfl / nu
    print('POPULATION WEIGHTING: sessions %d (%d shorter than 12 turns), stall windows %d (weight %.2f), non-overlapping unflagged 12-turn windows %d (weight %.2f)' % (
        n_sessions, n_short, pop_fl, pop_fl / nf, pop_unfl, pop_unfl / nu))
    for name, verdict in (('OLD', old), ('NEW', newb)):
        P, N = [i for i in held if pos(i)], [i for i in held if not pos(i)]
        fpw, nw = sum(wt(i) for i in N if verdict[i]), sum(wt(i) for i in N)
        mw, pw = sum(wt(i) for i in P if not verdict[i]), sum(wt(i) for i in P)
        print('    %-4s held-out half, weighted: false-positive rate %.1f %%, miss rate %s' % (name, 100 * fpw / nw, '%.1f %%' % (100 * mw / pw) if pw else '(no cases)'))
    print('    weighted share of windows the reference calls positive (held-out half): %.1f %%' % (100 * sum(wt(i) for i in held if pos(i)) / sum(wt(i) for i in held)))
    # tool stoppage labels
    ts = [i for i in ids if ref[i] == 'tool_stoppage']
    print('TOOL STOPPAGE: reference tool_stoppage windows %d; NEW on them: %s; NEW on the mechanically slow windows: %s' % (
        len(ts), dict(collections.Counter(nvt[i] for i in ts)), dict(collections.Counter(nvt[i] for i in slow_ids))))
    # time to intervention, all sessions, no resets
    all_lines = ''.join(json.dumps({'session': '%s/%s' % k, 'turn': t + 1, 'prose': '', 'tools': tools_of(s['per_turn'][t], 120.0)}) + '\n' for k, s in sorted(allses.items()) for t in range(len(s['turns'])))
    va = replay(a.replay, all_lines, w, p, d)
    first_new = [next((t for t in sorted(v) if v[t] in ('stall', 'tool_stoppage')), None) for v in va.values()] + [None] * (n_sessions - len(va))

    def q(xs):
        xs = sorted(x for x in xs if x is not None)
        if not xs:
            return 'none'
        g = lambda f: xs[min(len(xs) - 1, int(f * (len(xs) - 1) + 0.5))]
        return 'first quartile %d, median %d, third quartile %d (n %d)' % (g(0.25), g(0.5), g(0.75), len(xs))
    print('TIME TO INTERVENTION (turn of the first verdict; %d sessions):' % n_sessions)
    print('    OLD (recorded): %s; never flagged %d' % (q(first_old), sum(x is None for x in first_old)))
    print('    NEW (replayed without resets): %s; never flagged %d' % (q(first_new), sum(x is None for x in first_new)))
    vs = replay(a.replay, lines, w, p, d)
    for name, S in (('held-out half', held), ('whole sample', usable)):
        inside = []
        for i in S:
            if pos(i):
                v = vs['%s/%s' % (key[i]['job'], key[i]['session'])]
                lo = int(key[i]['first_turn'])
                inside.append(next((t - lo for t in range(lo + 1, lo + 13) if v[t] in ('stall', 'tool_stoppage')), None))
        print('    reference-positive windows, %s: turn inside the window at which NEW first flags: %s' % (name, sorted(x if x is not None else 99 for x in inside)) + ' (99 = not inside)')
    # start of session
    for name, S in (('held-out half', held), ('whole sample (tuning half included)', usable)):
        st = [i for i in S if int(key[i]['first_turn']) == 0]
        print('START-OF-SESSION WINDOWS, %s: %d usable, reference positive %d' % (name, len(st), sum(pos(i) for i in st)))
        table('OLD', st, old)
        table('NEW', st, newb)


if __name__ == '__main__':
    main()
