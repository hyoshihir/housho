#!/usr/bin/env python3
"""The registered evaluation on the second, enriched sample (docs/muse-stall-survey.md, "Detector version 2 and a
fresh sample"). One run, no tuning.   usage: stall_eval2.py --key key2.csv --answers DIR
The detector's verdicts at each window's last turn are the ones recorded in the key when the sample was drawn (the
same replay, settings fixed before the labels existed); weights are the stratum weights of the key."""
import argparse, collections, csv, glob, itertools, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stall_eval import wilson, cohen, fleiss, POS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--key', required=True)
    ap.add_argument('--answers', required=True)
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
    print('raters %d, windows %d' % (R, len(ids)))
    for k, lab in enumerate(raters):
        print('  rater %d marginals: %s (missing %d)' % (k + 1, dict(collections.Counter(lab.get(i) for i in ids)), sum(i not in lab for i in ids)))
    pairs = list(itertools.combinations(range(R), 2))
    print('AGREEMENT (between LLM readers): four labels Fleiss kappa %.3f; Cohen %s' % (fleiss([[lab[i] for lab in raters] for i in ids]),
          ', '.join('r%d-r%d %.3f' % (x + 1, y + 1, cohen([raters[x][i] for i in ids], [raters[y][i] for i in ids])) for x, y in pairs)))
    b = lambda l: 'intervene' if l in POS else 'no' if l == 'normal_exploration' else None
    keep = [i for i in ids if all(b(lab[i]) for lab in raters)]
    print('  merged intervene / not (%d windows): Fleiss kappa %.3f; Cohen %s' % (len(keep), fleiss([[b(lab[i]) for lab in raters] for i in keep]),
          ', '.join('r%d-r%d %.3f' % (x + 1, y + 1, cohen([b(raters[x][i]) for i in keep], [b(raters[y][i]) for i in keep])) for x, y in pairs)))
    print('  three equal labels: %d of %d; votes for intervene per window: %s' % (sum(len(set(lab[i] for lab in raters)) == 1 for i in ids), len(ids),
          dict(sorted(collections.Counter(sum(lab[i] in POS for lab in raters) for i in ids).items()))))
    ref = {}
    for i in ids:
        c = collections.Counter(lab[i] for lab in raters).most_common(1)[0]
        ref[i] = c[0] if c[1] >= 2 else None
    print('REFERENCE LABELS: %s; without a label %d' % (dict(collections.Counter(v for v in ref.values() if v)), sum(v is None for v in ref.values())))
    use = [i for i in ids if ref[i] in POS or ref[i] == 'normal_exploration']
    pos = lambda i: ref[i] in POS
    w = lambda i: float(key[i]['weight'])
    rules = [('present rule', lambda i: key[i]['half'] == 'flagged'), ('detector 8/6/on (PRIMARY)', lambda i: key[i]['new_primary'] == '1'),
             ('detector 6/4/on, version 1 (descriptive)', lambda i: key[i]['new_v1'] == '1'), ('detector 6/4/on latch 4 (descriptive)', lambda i: key[i]['new_latch'] == '1')]
    P, N = [i for i in use if pos(i)], [i for i in use if not pos(i)]
    print('USABLE %d: reference positive %d, negative %d; weighted share positive in the population of these sessions %.1f %%' % (len(use), len(P), len(N), 100 * sum(map(w, P)) / sum(map(w, use))))
    print('  by stratum (present rule, any detector setting): ' + '; '.join('%s/%s: %d positive of %d' % (h, d, sum(pos(i) for i in S), len(S)) for (h, d), S in sorted(
        {(h, d): [i for i in use if key[i]['half'] == h and (('1' in (key[i]['new_primary'], key[i]['new_v1'], key[i]['new_latch'])) == d)] for h in ('flagged', 'unflagged') for d in (True, False)}.items(), reverse=True)))
    for name, f in rules:
        fp, miss = sum(f(i) for i in N), sum(not f(i) for i in P)
        lo1, hi1 = wilson(fp, len(N))
        lo2, hi2 = wilson(miss, len(P))
        print('  %-42s false positives %2d/%d = %4.1f %% (95 %% %.1f-%.1f), weighted %4.1f %%; misses %2d/%d = %4.1f %% (95 %% %.1f-%.1f), weighted %4.1f %%' % (
            name, fp, len(N), 100 * fp / len(N), 100 * lo1, 100 * hi1, 100 * sum(w(i) for i in N if f(i)) / sum(map(w, N)),
            miss, len(P), 100 * miss / max(1, len(P)), 100 * lo2, 100 * hi2, 100 * sum(w(i) for i in P if not f(i)) / max(1e-9, sum(map(w, P)))))
    ts = [i for i in ids if any(lab[i] == 'tool_stoppage' for lab in raters)]
    print('TOOL STOPPAGE: windows with at least one tool_stoppage label %d; their labels %s; reference %s; present rule flagged %s; detector primary %s' % (
        len(ts), [[lab[i] for lab in raters] for i in ts], [ref[i] for i in ts], [key[i]['half'] for i in ts], [key[i]['new_primary'] for i in ts]))
    print('SENSITIVITY to the reference (not registered, descriptive): positives if ANY rater says intervene %d, if ALL do %d' % (
        sum(any(lab[i] in POS for lab in raters) for i in ids), sum(all(lab[i] in POS for lab in raters) for i in ids)))
    for nm, rule in (('any', any), ('all', all)):
        P2 = [i for i in ids if rule(lab[i] in POS for lab in raters)]
        N2 = [i for i in ids if i not in P2]
        print('    %s-rater positives: ' % nm + '; '.join('%s fp %d/%d miss %d/%d' % (name.split(' (')[0], sum(f(i) for i in N2), len(N2), sum(not f(i) for i in P2), len(P2)) for name, f in rules))


if __name__ == '__main__':
    main()
