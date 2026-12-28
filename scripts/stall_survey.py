#!/usr/bin/env python3
"""Survey of the stall rule ("stall_turns turns without a file change or a new test outcome -> compaction").

usage: stall_survey.py <job dir> [<job dir> ...] [--csv out.csv] [--md out.md] [--dump FILE --sample N]

Reads development runs only (never an evaluation task, never harbor/ or a verifier file):
  serve/ledger/s*.events.jsonl   stall events (turn, turns_since_progress, t), progress events, compactions
  serve/ledger/s*.turns.jsonl    per turn: generated, prompt, prompt_cached, t_s (session clock)
  serve/s*/session.json          tool trace: t, dur_s, command, exit_code, output_bytes, output_head
  stats_before.json / stats_after.json   time split of the job (for the GPU-time attribution)

Writes aggregates and neutral category labels only. --dump writes the commands of sampled stall windows to a file
OUTSIDE the repository for the two categories that need reading; that file is never committed.

Window of a stall: the turns_since_progress turns that ended with the stall, and the tool calls between the end of
the turn before them and the stall event.

GPU time of a window (ATTRIBUTED, not measured per window): the job's decode time x (generated tokens of the window
/ generated tokens of the job) + the job's prefill time x (prompt rows evaluated in the window / prompt rows of the
job). Decode time = pure_decode_step_s + decode_row_share_s, prefill time = prefill_new_row_share_s +
prefill_again_row_share_s (scheduler counters; rows inside a mixed step are split by row share). Jobs without those
counters: busy_s x token share of the window (marked "busy share").

Mechanical categories (the first that applies, in this order; flags are also counted without the order):
  verify_stopped   a call ended by a time limit (exit 124 / 137 / -1) or ran >= 60 s, and such calls are >= 2 or take
                   half of the window's tool time
  same_command     one command (whitespace-normalised) was issued >= 3 times and makes up >= 25 % of the calls
  same_file_read   one file was read >= 3 times with the read tool or cat / head / tail / sed -n
  same_error_fix   one failing output (exit != 0, first 200 characters) came back >= 3 times with a state-changing
                   shell command in between
  no_new_info      at most one tool call per two turns, or >= 50 % of the calls returned an output already seen in
                   the session (same size and same first 2,000 characters)
  exploring        none of the above: different commands with new outputs. Whether this is normal long exploration
                   or fixation on a wrong hypothesis cannot be told mechanically; it is JUDGED on a sample (--dump).
Rule check (mechanical proxies):
  shell writes / builds       stalls whose window has a successful shell command that writes or edits a file
                              (redirect, here-document, sed -i, tee, patch; outside /tmp and under /tmp apart) or
                              builds / installs: the rule only sees the write tool and test outcomes
  first turns                 stalls whose window starts at the first turn of the session
The runtime's own freshness probes (stat) are not counted as calls, and a read the runtime issues twice in a row
counts once.
  flagged_with_new_info       stalls where >= 70 % of the calls returned output never seen before and no repetition
                              flag is set
  missed_edit_loops           stretches of 12 turns the rule counted as progressing (a file write inside) in which
                              one failing output came back >= 3 times
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import random
import re

CATS = ['verify_stopped', 'same_command', 'same_file_read', 'same_error_fix', 'no_new_info', 'exploring']
READ_TOOL = re.compile(r"^test -f '([^']+)' && head -c")
READ_SHELL = re.compile(r"^(?:cat|head|tail|sed -n)\b(?:\s+-\S+(?:\s+\d+)?)*\s+['\"]?([^\s'\"|;&<>]+)")
WRITE_TOOL = re.compile(r'^mkdir -p "\$\(dirname ')
PROBE = re.compile(r"^stat -c '%s %[Yy]' -- ")          # the runtime's own freshness probe, not a call of the agent
REDIR = re.compile(r"(?<![0-9&>])>{1,2}\s*([^\s&|;<>()]+)")
EDIT = re.compile(r"\bsed\s+-i\b|\btee\s+(?!/dev/)|\bpatch\b|\bgit\s+apply\b")
BUILD = re.compile(r"\b(pip3?|apt(-get)?|npm|cargo|conda)\s+install\b|\bmake\b|\b(gcc|g\+\+|cc|clang|rustc|javac|cmake)\s|\bgo build\b")


def shell_effects(cmd):
    """(writes a file outside /tmp, writes a file under /tmp only, builds or installs) for one shell command."""
    if READ_TOOL.match(cmd) or WRITE_TOOL.match(cmd) or cmd.startswith('printf %s '):
        return False, False, False
    targets = [t.strip('\'"') for t in REDIR.findall(cmd)]
    targets = [t for t in targets if t and not t.startswith('/dev/') and not t.startswith('$')]
    out = any(not t.startswith('/tmp/') for t in targets) or bool(EDIT.search(cmd))
    return out, bool(targets) and not out, bool(BUILD.search(cmd))


CHANGE = re.compile(r"(\bsed\s+-i\b|(?<![0-9&>])>{1,2}\s*(?!/dev/null|&)[^\s&]|\btee\b|\bpatch\b|\bgit\s+(apply|checkout|commit|stash|reset)\b|\b(pip3?|apt(-get)?|npm|cargo|conda)\s+install\b|"
                    r"\bmake\b|\b(gcc|g\+\+|cc|clang|rustc|javac|go build|cmake)\b|\b(mv|cp|rm|chmod|ln|touch|mkdir|tar|unzip)\s)")


def jl(path):
    out = []
    try:
        for l in open(path):
            l = l.strip()
            if l:
                try:
                    out.append(json.loads(l))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def load_json(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def norm(cmd):
    return re.sub(r'\s+', ' ', cmd.strip())


def out_key(c):
    return hashlib.sha1(('%d|%s' % (c.get('output_bytes', 0), c.get('output_head', ''))).encode('utf-8', 'replace')).hexdigest()


def timed_out(c):
    return c.get('exit_code') in (124, 137, -1) or float(c.get('dur_s') or 0) >= 60


def classify(calls, n_turns, seen_before):
    flags = set()
    tool_s = sum(float(c.get('dur_s') or 0) for c in calls)
    slow = [c for c in calls if timed_out(c)]
    if slow and (len(slow) >= 2 or sum(float(c.get('dur_s') or 0) for c in slow) >= 0.5 * tool_s):
        flags.add('verify_stopped')
    cmds = collections.Counter(norm(c['command']) for c in calls if not WRITE_TOOL.match(c['command']) and not c['command'].startswith('printf %s '))
    if cmds:
        top = cmds.most_common(1)[0][1]
        if top >= 3 and top * 4 >= len(calls):
            flags.add('same_command')
    reads = collections.Counter()
    for c in calls:
        m = READ_TOOL.match(c['command']) or READ_SHELL.match(c['command'])
        if m:
            reads[m.group(1)] += 1
    if reads and reads.most_common(1)[0][1] >= 3:
        flags.add('same_file_read')
    errs = collections.defaultdict(list)
    for i, c in enumerate(calls):
        if c.get('exit_code') not in (0, None) and (c.get('output_head') or '').strip():
            errs[(c.get('output_head') or '')[:200]].append(i)
    changes = [i for i, c in enumerate(calls) if CHANGE.search(c['command']) and not READ_TOOL.match(c['command'])]
    for idx in errs.values():
        if len(idx) >= 3 and any(idx[0] < j < idx[-1] for j in changes):
            flags.add('same_error_fix')
    seen = sum(1 for c in calls if out_key(c) in seen_before[id(c)])
    new_share = 1.0 - seen / len(calls) if calls else 0.0
    if len(calls) * 2 <= n_turns or (calls and seen * 2 >= len(calls)):
        flags.add('no_new_info')
    cat = next((k for k in CATS if k in flags), 'exploring')
    eff = [shell_effects(c['command']) for c in calls if c.get('exit_code') == 0]
    shell_change = (any(e[0] for e in eff), any(e[1] for e in eff), any(e[2] for e in eff))
    return cat, flags, new_share, shell_change


def job_times(job):
    a, b = load_json(os.path.join(job, 'stats_after.json')), load_json(os.path.join(job, 'stats_before.json')) or {}
    if not a:
        return None

    def d(k):
        return (a.get(k) or 0) - (b.get(k) or 0) if isinstance(a.get(k), (int, float)) else None
    t = dict(busy=d('busy_s'), gen=d('decode_tokens'), rows=d('prefill_tokens'))
    parts = [d(k) for k in ('pure_decode_step_s', 'decode_row_share_s', 'prefill_new_row_share_s', 'prefill_again_row_share_s')]
    if all(p is not None for p in parts) and sum(parts) > 0:
        t['decode_s'], t['prefill_s'], t['how'] = parts[0] + parts[1], parts[2] + parts[3], 'step split'
    else:
        t['how'] = 'busy share'
    return t


def survey(job, dump):
    jt = job_times(job)
    stalls, sessions, missed = [], 0, 0
    tot = collections.Counter()
    for led in sorted(glob.glob(os.path.join(job, 'serve/ledger/s*.turns.jsonl'))):
        sid = os.path.basename(led)[:-len('.turns.jsonl')]
        turns = sorted([r for r in jl(led) if r.get('branch_id', 'a1') == 'a1'], key=lambda r: r['t_s'])
        if not turns:
            continue
        sessions += 1
        events = [e for e in jl(os.path.join(job, 'serve/ledger', sid + '.events.jsonl')) if e.get('agent', 1) == 1]
        ses = load_json(os.path.join(job, 'serve', sid, 'session.json')) or {}
        raw = sorted([c for c in (ses.get('trace') or []) if isinstance(c, dict) and 'command' in c and 't' in c], key=lambda c: float(c['t']))
        calls = []
        for c in raw:                                    # the runtime's probes are not the agent's calls; a read the runtime issues twice counts once
            if PROBE.match(c['command']):
                continue
            if calls and calls[-1]['command'] == c['command'] and out_key(calls[-1]) == out_key(c) and float(c['t']) - float(calls[-1]['t']) < 2.0:
                continue
            calls.append(c)
        seen, seen_before = set(), {}
        for c in calls:                                  # was this output seen earlier in the session?
            k = out_key(c)
            seen_before[id(c)] = {k} if k in seen else set()
            seen.add(k)
        tot['turns'] += len(turns)
        tot['gen'] += sum(int(t.get('generated', 0)) for t in turns)
        tot['rows'] += sum(int(t.get('prompt', 0)) - int(t.get('prompt_cached', 0)) for t in turns)
        tot['calls'] += len(calls)
        in_stall = set()
        first_cmd = {}                                   # first time a command text was issued in the session
        for c in calls:
            first_cmd.setdefault(norm(c['command']), float(c['t']))
        rebuild_rows = {int(e.get('turn', -1)): int(e.get('evaluated', 0)) for e in events if e.get('event') == 'compaction' and e.get('reason') == 'stall'}
        chain_T, chain_turns = -1, 0                     # consecutive stall windows without hard progress (wider rule)
        for e in events:
            if e.get('event') != 'stall':
                continue
            T, n = int(e.get('turn', 0)), int(e.get('turns_since_progress', 0))
            T = min(T, len(turns))
            lo = max(0, T - n)
            win = turns[lo:T]
            t_lo = float(turns[lo - 1]['t_s']) if lo > 0 else 0.0
            t_hi = float(e.get('t', turns[T - 1]['t_s'] if T else 0))
            wc = [c for c in calls if t_lo < float(c['t']) <= t_hi + 0.05]
            in_stall.update(range(lo, T))
            cat, flags, new_share, shell_change = classify(wc, max(1, len(win)), seen_before)
            gen = sum(int(t.get('generated', 0)) for t in win)
            rows = sum(int(t.get('prompt', 0)) - int(t.get('prompt_cached', 0)) for t in win)
            gpu = None
            if jt and jt.get('gen') and jt.get('rows'):
                if jt['how'] == 'step split':
                    gpu = jt['decode_s'] * gen / jt['gen'] + jt['prefill_s'] * rows / jt['rows']
                elif jt.get('busy'):
                    gpu = jt['busy'] * (gen + rows) / (jt['gen'] + jt['rows'])
            s = dict(job=os.path.basename(job.rstrip('/')), cat=cat, flags=flags, turns=len(win), gen=gen, rows=rows, gpu=gpu, calls=len(wc),
                     tool_s=sum(float(c.get('dur_s') or 0) for c in wc), wall=t_hi - t_lo, answered=e.get('answered', ''), context_len=e.get('context_len'),
                     new_share=new_share, shell_change=shell_change, first=lo == 0, think=sum(int(t.get('thinking', 0)) for t in win))
            # wider progress rule, replayed on the recorded window (ARITHMETIC: what follows an avoided verdict is unknown)
            hard = any(c.get('exit_code') == 0 and (shell_effects(c['command'])[0] or shell_effects(c['command'])[2]) and first_cmd[norm(c['command'])] == float(c['t']) for c in wc)
            novel = any(c.get('exit_code') == 0 and not seen_before[id(c)] for c in wc)
            chain_turns = (chain_turns if chain_T == lo else 0) + len(win)
            chain_T = T
            if hard:
                chain_turns = 0
            s['w_first'], s['w_hard'], s['w_novel'], s['w_chain'] = lo == 0, hard, novel, chain_turns
            s['rebuild_rows'] = rebuild_rows.get(int(e.get('turn', 0)), 0) if e.get('answered', 'rebuild') != 'append' else 0
            stalls.append(s)
            if dump is not None:
                dump.append((s, [(norm(c['command'])[:160], c.get('exit_code'), c.get('output_bytes'), round(float(c.get('dur_s') or 0), 1),
                                  'seen' if seen_before[id(c)] else 'new', (c.get('output_head') or '')[:80].replace('\n', ' ')) for c in wc]))
        # progress the rule counted that looks like a loop: 12-turn stretches outside stall windows with a write and a repeated failure
        k = 0
        while k + 12 <= len(turns):
            if any(i in in_stall for i in range(k, k + 12)):
                k += 1
                continue
            t_lo = float(turns[k - 1]['t_s']) if k > 0 else 0.0
            t_hi = float(turns[k + 11]['t_s'])
            wc = [c for c in calls if t_lo < float(c['t']) <= t_hi]
            errs = collections.Counter((c.get('output_head') or '')[:200] for c in wc if c.get('exit_code') not in (0, None) and (c.get('output_head') or '').strip())
            if any(WRITE_TOOL.match(c['command']) for c in wc) and errs and errs.most_common(1)[0][1] >= 3:
                missed += 1
                k += 12
            else:
                k += 1
    return dict(job=os.path.basename(job.rstrip('/')), family=os.path.basename(os.path.dirname(job.rstrip('/'))), sessions=sessions, stalls=stalls, tot=tot, times=jt, missed=missed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs', nargs='+')
    ap.add_argument('--csv')
    ap.add_argument('--md')
    ap.add_argument('--dump')
    ap.add_argument('--sample', type=int, default=20)
    ap.add_argument('--sample-cat', default='exploring')
    args = ap.parse_args()
    dump = [] if args.dump else None
    res = [r for r in (survey(j, dump) for j in args.jobs) if r['sessions']]
    allst = [s for r in res for s in r['stalls']]
    out = []
    w = out.append
    w('| MEASURED unless marked (%d jobs, %d sessions) | value |' % (len(res), sum(r['sessions'] for r in res)))
    w('|---|---:|')
    n = len(allst)
    w('| stalls | %d |' % n)
    w('| - answered by a rebuild / by an appended notice / not recorded | %d / %d / %d |' % (sum(s['answered'] == 'rebuild' for s in allst), sum(s['answered'] == 'append' for s in allst),
                                                                                         sum(s['answered'] not in ('rebuild', 'append') for s in allst)))
    if n:
        for name, k in (('turns', 'turns'), ('generated tokens', 'gen'), ('prompt rows evaluated', 'rows'), ('tool calls', 'calls'), ('tool time (s)', 'tool_s'), ('wall time (s)', 'wall')):
            v = sorted(s[k] for s in allst)
            w('| %s in a stall window: total / mean / median / max | %.0f / %.1f / %.0f / %.0f |' % (name, sum(v), sum(v) / n, v[n // 2], v[-1]))
        g = [s['gpu'] for s in allst if s['gpu'] is not None]
        if g:
            w('| GPU time in stall windows, ATTRIBUTED (s): total / mean per stall (%d stalls with job counters) | %.0f / %.1f |' % (len(g), sum(g), sum(g) / len(g)))
        tg, tr, tb = sum(r['tot']['gen'] for r in res), sum(r['tot']['rows'] for r in res), sum((r['times'] or {}).get('busy') or 0 for r in res)
        w('| share of the jobs\' generated tokens / prompt rows / turns spent in stall windows | %.1f %% / %.1f %% / %.1f %% |' % (
            100.0 * sum(s['gen'] for s in allst) / max(1, tg), 100.0 * sum(s['rows'] for s in allst) / max(1, tr), 100.0 * sum(s['turns'] for s in allst) / max(1, sum(r['tot']['turns'] for r in res))))
        if tb:
            w('| share of the jobs\' GPU busy time in stall windows (ATTRIBUTED) | %.1f %% |' % (100.0 * sum(g) / tb))
    w('')
    w('| category (first that applies) | stalls | share | generated tokens | prompt rows | GPU s (attributed) | tool calls | also flagged (any order) |')
    w('|---|---:|---:|---:|---:|---:|---:|---:|')
    for c in CATS:
        x = [s for s in allst if s['cat'] == c]
        w('| %s | %d | %.1f %% | %d | %d | %.0f | %d | %d |' % (c, len(x), 100.0 * len(x) / max(1, n), sum(s['gen'] for s in x), sum(s['rows'] for s in x), sum(s['gpu'] or 0 for s in x),
                                                             sum(s['calls'] for s in x), sum(1 for s in allst if c in s['flags']) if c != 'exploring' else len(x)))
    w('')
    w('| rule check (mechanical proxies) | count | of |')
    w('|---|---:|---:|')
    w('| stalls whose window is the first turns of the session (nothing written yet: initial survey) | %d | %d |' % (sum(s['first'] for s in allst), n))
    w('| stalls with a file written or edited through the shell outside /tmp (successful command) | %d | %d |' % (sum(s['shell_change'][0] for s in allst), n))
    w('| stalls with files written through the shell under /tmp only | %d | %d |' % (sum(s['shell_change'][1] and not s['shell_change'][0] for s in allst), n))
    w('| stalls with a successful build or package installation | %d | %d |' % (sum(s['shell_change'][2] for s in allst), n))
    w('| stalls with a shell write outside /tmp or a build / installation | %d | %d |' % (sum(1 for s in allst if s['shell_change'][0] or s['shell_change'][2]), n))
    w('| stalls with >= 70 %% never-seen outputs and no repetition flag | %d | %d |' % (sum(1 for s in allst if s['new_share'] >= 0.7 and not s['flags']), n))
    w('| 12-turn stretches counted as progressing with a write and one failure returning >= 3 times | %d | %d jobs |' % (sum(r['missed'] for r in res), len(res)))
    w('')
    w('| wider progress rule replayed on the recorded stalls (ARITHMETIC) | still a stall | not a stall | rebuild rows of the avoided stalls | generated tokens in their windows |')
    w('|---|---:|---:|---:|---:|')
    variants = [('fair start only: no verdict in the first window of a session', lambda s: not s['w_first']),
                ('+ a new successful shell write outside /tmp or build / installation is progress', lambda s: not s['w_first'] and not s['w_hard']),
                ('+ output never seen before is progress for at most 24 turns without other progress', lambda s: not s['w_first'] and not s['w_hard'] and (not s['w_novel'] or s['w_chain'] >= 24)),
                ('the same, but a window with a repetition flag (same command, same file read, command not returning) stays a stall (the full rule)',
                 lambda s: not s['w_first'] and not s['w_hard'] and (not s['w_novel'] or s['w_chain'] >= 24 or bool(s['flags'] & {'same_command', 'same_file_read', 'verify_stopped'})))]
    for name, keep in variants:
        k = [s for s in allst if keep(s)]
        a = [s for s in allst if not keep(s)]
        w('| %s | %d | %d (%.1f %%) | %d of %d | %d |' % (name, len(k), len(a), 100.0 * len(a) / max(1, n), sum(s['rebuild_rows'] for s in a), sum(s['rebuild_rows'] for s in allst), sum(s['gen'] for s in a)))
    full = variants[-1][1]
    w('')
    w('| under the full rule, by mechanical category | still a stall | not a stall |')
    w('|---|---:|---:|')
    for c in CATS:
        x = [s for s in allst if s['cat'] == c]
        w('| %s | %d | %d |' % (c, sum(1 for s in x if full(s)), sum(1 for s in x if not full(s))))
    w('')
    w('| run family | jobs | sessions | stalls | stalls per session | generated in stall windows | prompt rows | GPU s (attributed) | share of GPU busy |')
    w('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    fam = collections.defaultdict(list)
    for r in res:
        fam[r['family']].append(r)
    for f in sorted(fam):
        rs = fam[f]
        st = [s for r in rs for s in r['stalls']]
        busy = sum((r['times'] or {}).get('busy') or 0 for r in rs)
        g = sum(s['gpu'] or 0 for s in st)
        w('| %s | %d | %d | %d | %.2f | %d | %d | %.0f | %s |' % (f, len(rs), sum(r['sessions'] for r in rs), len(st), len(st) / max(1, sum(r['sessions'] for r in rs)),
                                                             sum(s['gen'] for s in st), sum(s['rows'] for s in st), g, '%.1f %%' % (100.0 * g / busy) if busy else ''))
    text = '\n'.join(out) + '\n'
    if args.md:
        open(args.md, 'w').write(text)
    print(text, end='')
    if args.csv:
        with open(args.csv, 'w') as f:
            f.write('family,job,sessions,stalls,gpu_attribution,stall_generated,stall_prompt_rows,stall_gpu_s_attributed,job_gpu_busy_s,stall_tool_calls,' + ','.join(CATS) + ',missed_edit_loops\n')
            for r in res:
                st = r['stalls']
                t = r['times'] or {}
                f.write('%s,%s,%d,%d,%s,%d,%d,%s,%s,%d,%s,%d\n' % (r['family'], r['job'], r['sessions'], len(st), t.get('how', ''), sum(s['gen'] for s in st), sum(s['rows'] for s in st),
                                                              '%.1f' % sum(s['gpu'] for s in st if s['gpu'] is not None) if any(s['gpu'] is not None for s in st) or (t and not st) else '',
                                                              '%.1f' % t['busy'] if t.get('busy') else '', sum(s['calls'] for s in st),
                                                              ','.join(str(sum(1 for s in st if s['cat'] == c)) for c in CATS), r['missed']))
    if args.dump:
        random.seed(20261228)
        pool = [d for d in dump if d[0]['cat'] == args.sample_cat]
        random.shuffle(pool)
        with open(args.dump, 'w') as f:
            for i, (s, cs) in enumerate(pool[:args.sample]):
                f.write('=== %d  %s  turns %d calls %d gen %d new_share %.2f shell %s\n' % (i + 1, s['job'], s['turns'], s['calls'], s['gen'], s['new_share'], s['shell_change']))
                for c in cs:
                    f.write('  [%s %s b=%s %ss %s] %s  => %s\n' % (c[1], c[4], c[2], c[3], '', c[0], c[5]))


if __name__ == '__main__':
    main()
