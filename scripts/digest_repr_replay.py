#!/usr/bin/env python3
"""Representations of the recent-turn digest at a compaction, compared on recorded sessions (CPU, ARITHMETIC on logs).

usage: digest_repr_replay.py [--cap-chars 36000] [--chars-per-token 3.2] <job dir> [...]

The rebuilt prompt is: system | stable part (header, request, append-only activity log) | state + working memory |
digest of the most recent turns (per-step entries, newest that fit into cap-chars, oldest first). The digest is
about 95 % of what is evaluated again. The entries are a pure function of their step, so the same stream can be laid
out in other ways (existing mechanisms: the append-only stable part and its restart rule, the memory store that
already archives every step under its #address, mem_read):
  A  present: the window of newest entries is written again after the state at every compaction
  B  append-only: the entries join the append-only stable stream (state moves behind it); a compaction appends the
     entries of the steps since the last one; when the stream passes the cap it restarts from its newer half
     (one full evaluation), the older half stays as its one-line log entries
  C  differential: B, and a result equal to one already in the stream is written as a reference to it
  D  checkpoint + event log: at a restart the state is frozen into the checkpoint with the stream; afterwards
     only entries and state changes are appended (no state block written again)
  H<n>  hybrid (three tiers): E's layout with a typed index (longer lines) and a working memory of n tokens (state +
     the newest entries that fit) written last
  E  external: entries stay in the memory store only; the context keeps the one-line log and the state; a step is
     brought back with mem_read when wanted (cost per fetch given separately - how often an agent would fetch is
     not in the logs)
Per recorded compaction (same turns for every representation - their effect on when the budget is reached is not
modelled): rows evaluated, context length afterwards; per run: rows evaluated again, mean context length per
generated token (attention load), share of the session's steps whose entry is in the context after a compaction.
Entry sizes are ESTIMATED from the tool trace (command, output size; prose from the generated-token counts) with
the runtime's cuts (prose 500, argument 90, result 1,500 characters); model A is checked against the recorded rows.
Assumes the snapshot at the end of the stable part is found at every compaction (enough snapshot places).
"""
import argparse, collections, hashlib, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stall_rating_packets import sessions, jl  # noqa: E402
from progress_adapter import READ, MK, PRINTF, LIST  # noqa: E402


def entries(s, cpt):
    """per turn: (chars of the turn's digest entries, list of (result hash, chars) for C)"""
    out = []
    for t, calls in zip(s['turns'], s['per_turn']):
        argc, res = 0, []
        for c in calls:
            cmd = c['command']
            if PRINTF.match(cmd):
                continue
            m = READ.match(cmd) or MK.match(cmd)
            if m:
                argc += 30 + len(m.group(1))
                res.append((None, 45 + len(m.group(1))))          # "(content of X)" / a file-change line
                continue
            argc += 25 + min(90, len(cmd))
            n = min(1500, int(c.get('output_bytes') or 0))
            h = hashlib.sha1(('%s|%s' % (c.get('output_bytes'), c.get('output_head'))).encode('utf-8', 'replace')).hexdigest() if n > 60 else None
            res.append((h, 20 + n))
        prose = min(500, max(0, int((int(t.get('generated', 0)) - int(t.get('thinking', 0))) * cpt) - sum(len(c['command']) for c in calls)))
        out.append((12 + prose + argc, res))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs', nargs='+')
    ap.add_argument('--cap-chars', type=int, default=36000)
    ap.add_argument('--chars-per-token', type=float, default=3.2)
    ap.add_argument('--state-tokens', type=int, default=500)     # state + working memory behind the stable part (measured 1,400-2,300 characters)
    ap.add_argument('--log-tokens-per-turn', type=int, default=40)
    ap.add_argument('--per-job', action='store_true')
    ap.add_argument('--index-extra', type=int, default=20)       # hybrid: tokens a typed index line is longer than a log line
    a = ap.parse_args()
    cpt, cap = a.chars_per_token, a.cap_chars / a.chars_per_token
    HYB = [512, 1024, 2048, 4096, 8192]
    REP = list('ABCDE') + ['H%d' % w for w in HYB]
    tot = collections.defaultdict(lambda: collections.Counter())
    for job in a.jobs:
        name = os.path.basename(job.rstrip('/'))
        for s in sessions(job):
            ev = [e for e in jl(os.path.join(job, 'serve/ledger', s['sid'] + '.events.jsonl')) if e.get('event') == 'compaction' and e.get('agent', 1) == 1]
            if not ev:
                continue
            ent = entries(s, cpt)
            n = len(s['turns'])
            size = [(e[0] + sum(r[1] for r in e[1])) / cpt for e in ent]                    # tokens of a turn's entries
            seen, size_c = set(), []
            for e in ent:                                                                    # C: equal results become references
                x = e[0]
                for h, ch in e[1]:
                    x += 40 if (h and h in seen) else ch
                    if h:
                        seen.add(h)
                size_c.append(x / cpt)
            sys_n = min(int(e.get('reused', 0)) for e in ev) or 2400
            comp = sorted((min(n, int(e.get('turn', 0))), e) for e in ev)
            st = {r: dict(front=0, last=0, base=0.0) for r in 'ABCDE'}                           # stream front (turn), last compaction turn, stable tokens then
            after = {r: [] for r in REP}
            T = tot[name]
            for k, (turn, e) in enumerate(comp):
                stable = int(e['n_stable']) if 'n_stable' in e else 100 + a.log_tokens_per_turn * turn
                prev_stable = st['A']['base']
                # A: newest entries that fit
                w, j = 0.0, turn
                while j > 0 and w + size[j - 1] <= cap:
                    w += size[j - 1]
                    j -= 1
                ev_rows = {'A': (stable - prev_stable if k else stable) + a.state_tokens + w}
                aft = {'A': sys_n + stable + a.state_tokens + w}
                in_view = {'A': turn - j}
                st['A']['base'] = stable
                for r, sz in (('B', size), ('C', size_c), ('D', size)):
                    q = st[r]
                    head = 100 + a.log_tokens_per_turn * q['front']                          # header + one-line log of the steps before the front
                    stream = sum(sz[q['front']:turn])
                    new = sum(sz[q['last']:turn])
                    tail = a.state_tokens if r != 'D' else 0.2 * a.state_tokens             # D appends state changes only
                    if k == 0 or stream > cap:                                               # first build or restart from the newer half: all of it again
                        f = q['front']
                        while stream > cap / 2 and f < turn - 1:
                            stream -= sz[f]
                            f += 1
                        q['front'] = f
                        head = 100 + a.log_tokens_per_turn * f
                        ev_rows[r] = head + stream + a.state_tokens
                        T[r + '_restarts'] += k > 0
                        q['base_tail'] = a.state_tokens if r == 'D' else 0
                    else:
                        ev_rows[r] = new + tail
                        if r == 'D':
                            q['base_tail'] = q.get('base_tail', 0) + tail
                    aft[r] = sys_n + head + stream + (q.get('base_tail', 0) if r == 'D' else a.state_tokens)
                    in_view[r] = turn - q['front']
                    q['last'] = turn
                for wmb in HYB:                                                              # hybrid: typed index (longer lines), working memory of wmb tokens last
                    idx, pidx = stable + a.index_extra * turn, (prev_stable + a.index_extra * comp[k - 1][0]) if k else 0
                    room, w2, j2 = max(0, wmb - a.state_tokens), 0.0, turn
                    while j2 > 0 and w2 + size[j2 - 1] <= room:
                        w2 += size[j2 - 1]
                        j2 -= 1
                    r = 'H%d' % wmb
                    ev_rows[r] = idx - pidx + a.state_tokens + w2
                    aft[r] = sys_n + idx + a.state_tokens + w2
                    in_view[r] = turn - j2
                ev_rows['E'] = (stable - prev_stable if k else stable) + a.state_tokens
                aft['E'] = sys_n + stable + a.state_tokens
                in_view['E'] = 0
                T['compactions'] += 1
                T['rec_rows'] += int(e.get('evaluated', 0))
                T['turns_at'] += turn
                for r in REP:
                    T[r + '_rows'] += ev_rows[r]
                    T[r + '_after'] += aft[r]
                    T[r + '_view'] += in_view[r]
                    after[r].append((turn, aft[r]))
                T['rec_after'] += int(e.get('context_len_after', 0))
            # attention load: context length at each generated token, recorded growth between compactions
            prompt = [int(t.get('prompt', 0)) for t in s['turns']]
            gen = [int(t.get('generated', 0)) for t in s['turns']]
            L, k, recL = 0.0, 0, []                                                          # recorded context length at each turn's generation
            for t in range(n):
                while k < len(comp) and comp[k][0] <= t:
                    L = float(comp[k][1].get('context_len_after', L))
                    k += 1
                L += prompt[t]
                recL.append(L)
                L += gen[t]
            for r in REP:
                k, off = 0, 0.0                                                             # off: model length minus recorded length since the last compaction
                for t in range(n):
                    while k < len(comp) and comp[k][0] <= t:
                        off = after[r][k][1] - after['A'][k][1]
                        k += 1
                    T[r + '_load'] += max(0.0, recL[t] + off) * gen[t]
            T['rec_load'] += sum(p * g for p, g in zip(recL, gen))
            T['gen'] += sum(gen)
            T['entry_tokens'] += sum(size)
            T['entry_tokens_c'] += sum(size_c)
            T['turns'] += n
    allj = collections.Counter()
    for v in tot.values():
        allj.update(v)
    rows = ([(k, v) for k, v in sorted(tot.items())] if a.per_job else []) + [('ALL %d jobs' % len(tot), allj)]
    for name, T in rows:
        if not T['compactions']:
            continue
        c = T['compactions']
        print('%s: compactions %d, recorded rows evaluated again %d (model A %d = %.2f of recorded), recorded mean length after %d (model A %d)' % (
            name, c, T['rec_rows'], T['A_rows'], T['A_rows'] / max(1, T['rec_rows']), T['rec_after'] / c, T['A_after'] / c))
        print('   mean entry tokens per turn %.0f (with references %.0f); mean turn of a compaction %.0f' % (T['entry_tokens'] / T['turns'], T['entry_tokens_c'] / T['turns'], T['turns_at'] / c))
        for r in REP:
            print('   %-5s  rows again %8d (%5.1f %% of A)  mean length after %6d  mean context per generated token %6d (%5.1f %% of A)  steps in view after a compaction %5.1f  restarts %d' % (
                r, T[r + '_rows'], 100.0 * T[r + '_rows'] / T['A_rows'], T[r + '_after'] / c, T[r + '_load'] / T['gen'], 100.0 * T[r + '_load'] / T['A_load'], T[r + '_view'] / c, T[r + '_restarts']))


if __name__ == '__main__':
    main()
