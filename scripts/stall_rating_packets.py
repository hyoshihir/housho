#!/usr/bin/env python3
"""Rating packets for the evaluation of the stall rule (owner instruction K, item 3).

usage: stall_rating_packets.py --out DIR [--per-task 9] [--seed 20261228] <job dir> [...]

Writes, OUTSIDE the repository (DIR must not be inside a git work tree of this project):
  DIR/packets/W###.txt   one 12-turn window each, in random order: what a rater sees
  DIR/key/key.csv        id -> job, session, task, first turn, half, position stratum. NOT for raters.
  DIR/INSTRUCTIONS.txt   the rubric and the answer format (the same text as docs/muse-stall-survey.md)
Windows: half are the 12 turns that ended with a stall verdict of the present rule ("flagged"), half are 12-turn
windows of the same runs that do not overlap any flagged window ("unflagged"); per task the same number of each,
spread over the position in the session (start / middle / late third). Fixed seed.
A packet shows the tool calls only (command, exit status, duration, output size, first characters of the output),
turn by turn, and the distinct commands issued earlier in the session. It does not show the job, the date, the
half, any rule's verdict or anything of a rater. The runtime's own file probes (stat) are left out and a read the
runtime issues twice in a row is shown once. Development runs only; never harbor/ or verifier files.
"""
import argparse, collections, csv, glob, json, os, random, re, sys

PROBE = re.compile(r"^stat -c '%s %[Yy]' -- ")


def jl(p):
    out = []
    try:
        for l in open(p):
            l = l.strip()
            if l:
                try:
                    out.append(json.loads(l))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def one_line(s, n):
    s = re.sub(r'\s+', ' ', s or '').strip()
    return s if len(s) <= n else s[:n] + ' ...'


def sessions(job):
    for led in sorted(glob.glob(os.path.join(job, 'serve/ledger/s*.turns.jsonl'))):
        sid = os.path.basename(led)[:-len('.turns.jsonl')]
        turns = sorted([r for r in jl(led) if r.get('branch_id', 'a1') == 'a1'], key=lambda r: r['t_s'])
        if len(turns) < 12:
            continue
        try:
            meta = json.load(open(os.path.join(job, 'serve/ledger', sid + '.json')))
            ses = json.load(open(os.path.join(job, 'serve', sid, 'session.json')))
        except (OSError, ValueError):
            continue
        raw = sorted([c for c in (ses.get('trace') or []) if isinstance(c, dict) and 'command' in c and 't' in c], key=lambda c: float(c['t']))
        calls = []
        for c in raw:
            if PROBE.match(c['command']):
                continue
            if calls and calls[-1]['command'] == c['command'] and calls[-1].get('output_head') == c.get('output_head') and float(c['t']) - float(calls[-1]['t']) < 2.0:
                continue
            calls.append(c)
        ends = [float(t['t_s']) for t in turns]
        per_turn = [[] for _ in turns]                       # a call belongs to the turn that ended last before it started
        for c in calls:
            k = -1
            for j, e in enumerate(ends):
                if e <= float(c['t']) + 0.05:
                    k = j
            per_turn[max(k, 0)].append(c)
        stalls = []
        for e in jl(os.path.join(job, 'serve/ledger', sid + '.events.jsonl')):
            if e.get('event') == 'stall' and e.get('agent', 1) == 1:
                T = min(int(e.get('turn', 0)), len(turns))
                stalls.append((max(0, T - int(e.get('turns_since_progress', 12))), T))
        yield dict(job=os.path.basename(job.rstrip('/')), sid=sid, task=meta.get('task_id') or '', turns=turns, per_turn=per_turn, stalls=stalls)


def render(s, lo, wid):
    out = ['WINDOW %s' % wid, '12 consecutive turns of one agent session. Turn numbers are relative to the window.',
           '%d turns of the session came before this window.' % lo, '']
    earlier = []
    seen = set()
    for k in range(lo):
        for c in s['per_turn'][k]:
            x = one_line(c['command'], 110)
            if x not in seen:
                seen.add(x)
                earlier.append(x)
    out.append('DISTINCT COMMANDS ISSUED EARLIER IN THE SESSION (%d; the last 60 are shown, oldest first):' % len(earlier))
    out += ['  ' + x for x in earlier[-60:]] or ['  (none)']
    out.append('')
    for i in range(12):
        t = s['turns'][lo + i]
        cs = s['per_turn'][lo + i]
        out.append('TURN %d   generated tokens %s (of them reasoning %s), tool calls %d' % (i + 1, t.get('generated', '?'), t.get('thinking', '?'), len(cs)))
        for c in cs:
            out.append('  [exit %s, %.1f s, output %s bytes] %s' % (c.get('exit_code'), float(c.get('dur_s') or 0), c.get('output_bytes'), one_line(c['command'], 400)))
            out.append('       output starts: %s' % (one_line(c.get('output_head'), 300) or '(empty)'))
    return '\n'.join(out) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--per-task', type=int, default=9)
    ap.add_argument('--seed', type=int, default=20261228)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    flagged, unflagged = collections.defaultdict(list), collections.defaultdict(list)
    for job in a.jobs:
        for s in sessions(job):
            n = len(s['turns'])
            covered = set()
            for lo, T in s['stalls']:
                if T - lo == 12:
                    flagged[s['task']].append((s, lo, 'start' if lo == 0 else 'middle' if lo < 2 * n / 3 else 'late'))
                covered.update(range(lo, T))
            free = [k for k in range(0, n - 11) if not any(i in covered for i in range(k, k + 12))]
            # one candidate per position stratum and session: the start, a middle one and a late one, not overlapping each other
            picks = []
            if 0 in free:
                picks.append((0, 'start'))
            mid = [k for k in free if n / 3 <= k < 2 * n / 3 and k >= 12]
            late = [k for k in free if k >= 2 * n / 3 and k >= 12]
            if mid:
                picks.append((rnd.choice(mid), 'middle'))
            if late:
                k = rnd.choice(late)
                if not picks or all(abs(k - p[0]) >= 12 for p in picks):
                    picks.append((k, 'late'))
            for k, pos in picks:
                unflagged[s['task']].append((s, k, pos))
    chosen = []
    for task in sorted(set(flagged) | set(unflagged)):
        for half, pool in (('flagged', flagged[task]), ('unflagged', unflagged[task])):
            by = collections.defaultdict(list)
            for x in pool:
                by[x[2]].append(x)
            for v in by.values():
                rnd.shuffle(v)
            got = []
            order = ['start', 'middle', 'late']
            while len(got) < a.per_task and any(by[p] for p in order):   # round robin over the position strata
                for p in order:
                    if by[p] and len(got) < a.per_task:
                        got.append(by[p].pop())
            chosen += [(half, task) + g for g in got]
    rnd.shuffle(chosen)
    os.makedirs(os.path.join(a.out, 'packets'), exist_ok=True)
    os.makedirs(os.path.join(a.out, 'key'), exist_ok=True)
    with open(os.path.join(a.out, 'key', 'key.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'half', 'task', 'job', 'session', 'first_turn', 'position', 'session_turns'])
        for i, (half, task, s, lo, pos) in enumerate(chosen):
            wid = 'W%03d' % (i + 1)
            open(os.path.join(a.out, 'packets', wid + '.txt'), 'w').write(render(s, lo, wid))
            w.writerow([wid, half, task, s['job'], s['sid'], lo, pos, len(s['turns'])])
    c = collections.Counter((h, p) for h, t, s, lo, p in chosen)
    print('packets %d: %s' % (len(chosen), dict(sorted(c.items()))))
    print('per task:', dict(sorted(collections.Counter((t[:6], h) for h, t, s, lo, p in chosen).items())))


if __name__ == '__main__':
    main()
