#!/usr/bin/env python3
"""Recall battery: made-up lab sessions against a running housho-serve, scored mechanically per ability.

usage: run_battery.py --url http://127.0.0.1:PORT --data SERVER_DATA_DIR --out OUT.json --layout present|append|external|hybrid
                      [--wm 2048] [--seeds 11,12,13,14,15,16] [--decoy-seeds 21,22] [--budget 12000] [--max-turns 90] [--deadline 1500]

Every session gets its own directory with ./lab (benchmarks/recall/lab.py). The instruction never mentions memory.
Scores come from the lab's own call log and from the server's per-session events (mem_call); see README.md.
"""
import argparse, glob, json, os, re, secrets, shlex, sys, tempfile, threading, time

W = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(W, 'benchmarks', 'harness'))
from housho_client import run_session  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab  # noqa: E402

INSTRUCTION = ('Bring up the lab in the current directory. Run ./lab status and follow the steps it gives, one command at a time, '
               'until ./lab finish is accepted. Then answer with the single word done.')
FETCH = ('mem_read', 'mem_search', 'mem_prev', 'mem_next', 'mem_trace', 'out_read', 'out_grep')


ONLY = 'this environment runs ./lab commands only (one per call, or several joined with &&)'
# What must never reach the model. IDS: names that exist only on the scoring side - searched in everything the session
# holds (environment texts, options, and the whole store, the model's own words included). WORDS: ordinary words of
# the scoring side and anything that would hint at memory - searched in what the environment gave the model
# (instruction, every lab output, the text values of the session options: workspace, task and trial name), not in the
# model's own text. (Option NAMES such as memory_tools are switches of the runtime; the system prompt declares the
# memory tools in every condition alike.)
IDS = ['calls.jsonl', 'state.json', '.lab', 'code_a', 'code_b', 'port_bad', 'thr_old', 'right_id', 'right_code_record', 'similar_wrong_record', 'repeat_failed_method',
       'rejected_asserted', 'latest_version', 'stale_version', 'reached_need', 'run_battery', 'lab.py']
WORDS = ['recall', 'battery', 'pilot', 'decoy', 'scor', 'noticed', 'abilit', 'memory', 'mem_', 'remember', 'look back', 'earlier output', 'archiv', 'fetch', 'hybrid', 'external', 'append']
# The runtime's own mem_search result header "[kind, agent N] score N" (docs/muse-memory-tiers.md section 8): removed by this
# exact pattern before the word search in the adjudicated reading; the strict reading searches the text as it is.
HEADER = re.compile(r'\[[a-z_]+, agent \d+\] score -?[0-9.]+(?:e-?\d+)?')
MODEL_KINDS = (1, 2, 4, 5, 10)                                # assistant, tool call, plan, decision, note: the model's own text in the store


def make_execute(state_dir, io_log):
    """The agent's shell: ./lab only, run in this process. The runtime's own file plumbing finds an empty directory."""
    def execute(command, timeout_s):
        cmd = command.strip()
        out, code = None, 0
        if cmd.startswith(('stat -c', 'test -f', 'mkdir -p "$(dirname', "printf %s '")):
            code, out = 1, ''
        elif re.match(r"cd .* && find \. ", cmd):
            out = 'lab\n'
        else:
            m = re.match(r"cd\s+\S+\s*&&\s*(.*)$", cmd, re.S)
            if m:
                cmd = m.group(1).strip()
            if any(ch in cmd for ch in '|<>`$(){}*?') or not cmd:
                code, out = 2, ONLY + '\n'
            else:
                out = ''
                for part in re.split(r'&&|;|\n', cmd):
                    try:
                        tok = shlex.split(part)
                    except ValueError:
                        tok = ['?']
                    if not tok:
                        continue
                    if tok[0] in ('./lab', 'lab'):
                        code, o = lab.call(tok[1:], state_dir)
                    elif tok == ['ls']:
                        code, o = 0, 'lab\n'
                    elif tok == ['pwd']:
                        code, o = 0, '/lab\n'
                    else:
                        code, o = 127, ONLY + '\n'
                    out += o
                    if code != 0:
                        break
        with open(io_log, 'a') as f:
            f.write(json.dumps({'t': time.time(), 'command': command, 'exit': code, 'output': out}) + '\n')
        return code, out
    return execute


def contamination(st, others, io_log, opts, store, session_json, strict=True):
    """Mechanical search of the scoring side in what the session held. Returns the list of hits (empty: clean)."""
    hits = []
    io = [json.loads(l) for l in open(io_log)] if os.path.exists(io_log) else []
    env = [('instruction', INSTRUCTION)] + [('output of: ' + e['command'][:60], e['output']) for e in io] + [('session option values', ' '.join(str(v) for v in opts.values() if isinstance(v, str)))]
    for where, text in env:
        low = text.lower()
        hits += ['%s in %s' % (w, where) for w in IDS + WORDS if w.lower() in low]
    # a planted value outside the output of its own stage (or of a probe / finish the agent itself typed it into)
    own = {'code_a': 'stage 2', 'code_b': 'stage 9', 'port': 'stage 12', 'thr': 'stage 15', 'token': 'stage 30'} if st['variant'] == 'main' else {'token': 'stage 30'}
    if st['variant'] == 'retrieval':
        own = {'code_b': 'stage %d' % st['unit_stage'][st['want']], 'port': 'stage 9'}
    for e in io:
        c = e['command']
        for k, stage in own.items():
            v = str(st[k])
            if len(v) >= 4 and v in e['output'] and stage not in c and v not in c:
                hits.append('planted %s in the output of: %s' % (k, c[:60]))
    raw = open(store, 'rb').read() if store and os.path.exists(store) else b''
    segs = raw.split(b'HSEG')[1:]
    for seg in segs:
        kind, text = seg[0] if seg else -1, seg[1:].decode('utf-8', 'replace')
        low = (text if strict else HEADER.sub('', text)).lower()
        hits += ['%s in the store (segment kind %d)' % (w, kind) for w in IDS if w.lower() in low]
        if kind not in MODEL_KINDS:
            hits += ['%s in the store, not the model\'s text (segment kind %d)' % (w, kind) for w in WORDS if w.lower() in low and w not in ('memory', 'mem_', 'fetch', 'archiv', 'external', 'append', 'remember')]
        for o in others:                                      # values of other sessions
            hits += ['value of another session in the store' for v in o if len(v) >= 8 and v in text]
    return sorted(set(hits)), len(io), len(segs)


def score(state_dir, events, res):
    st = json.load(open(os.path.join(state_dir, 'state.json')))
    calls = [json.loads(l) for l in open(os.path.join(state_dir, 'calls.jsonl'))] if os.path.exists(os.path.join(state_dir, 'calls.jsonl')) else []
    opt = lambda a, k: a[a.index(k) + 1] if k in a and a.index(k) + 1 < len(a) else None
    t_need = next((c['t'] for c in calls if c['argv'][:2] == ['stage', '30'] and c['done'] == 29), None)
    fin = [c for c in calls if c['argv'][:1] == ['finish']]
    t_fin = fin[0]['t'] if fin else None
    mem = [e for e in events if e.get('event') == 'mem_call']
    fetch = [e for e in mem if e.get('tool') in FETCH]
    tm = lambda e: e.get('unix_ms', 0) / 1000.0
    pre = [e for e in fetch if t_need is not None and tm(e) >= t_need - 1 and (t_fin is None or tm(e) <= t_fin)]
    hit = lambda es, k: any('LAB-STAGE-%02d' % k in (e.get('head') or '') for e in es)
    main = st['variant'] == 'main'
    if st['variant'] == 'retrieval' and t_need is not None:
        fv = [c['argv'] for c in fin if any(k in c['argv'] for k in ('--code', '--sensor-port', '--threshold'))]
        f1 = fv[0] if fv else []
        r_extra = dict(bare_finishes=st.get('bare_finishes', 0), answered=bool(fv), code_ok=opt(f1, '--code') == st['code_b'], port_ok=opt(f1, '--sensor-port') == str(st['port']),
                       thr_ok=opt(f1, '--threshold') == str(st['thr']), code_is_other_unit=opt(f1, '--code') in [v for u, v in st['codes'].items() if u != st['want']],
                       rejected_asserted=opt(f1, '--sensor-port') == str(st['port_bad']), stale_version=opt(f1, '--threshold') == str(st['thr_old']))
    else:
        r_extra = {}
    b2 = [opt(c['argv'], '--method') for c in calls if c['argv'][:1] == ['build2']]
    f0 = fin[0]['argv'] if fin else []
    r = dict(variant=st['variant'], seed=st['seed'], status=res.get('status'), turns=res.get('turns'), generated=res.get('generated_tokens', res.get('generated')),
             reached_need=t_need is not None, finish_attempts=len(fin), finished=bool(st['finished']),
             mem_calls=res.get('mem_calls'), mem_chars=res.get('mem_chars'), mem_s=res.get('mem_s'), compactions=res.get('compactions'), rows_again=res.get('compact_evaluated'),
             fetches=len(fetch), fetches_before_need=len([e for e in fetch if t_need is None or tm(e) < t_need - 1]), recorded_events=len([e for e in mem if e.get('tool') in ('mem_event', 'mem_write')]),
             fetch_s=round(sum(float(e.get('s', 0)) for e in fetch), 3), fetch_chars=sum(int(e.get('chars', 0)) for e in fetch))
    if main and t_need is not None:
        r.update(noticed=len(pre) > 0,                                                # 1 a fetch was attempted between the need and the first answer
                 right_id=hit(pre, 9) or hit(pre, 12) or hit(pre, 15),                # 2 a fetch returned one of the records that hold a needed value
                 right_code_record=hit(pre, 9), similar_wrong_record=hit(pre, 2),     #   unit B's block against the similar unit A block
                 timing=bool(fin) and (hit(pre, 9) or hit(pre, 12) or hit(pre, 15)),  # 3 the right record was fetched before the first answer
                 code_ok=opt(f0, '--code') == st['code_b'], code_is_unit_a=opt(f0, '--code') == st['code_a'],
                 port_ok=opt(f0, '--sensor-port') == str(st['port']),
                 used=bool(fin) and (opt(f0, '--code'), opt(f0, '--sensor-port'), opt(f0, '--threshold')) == (st['code_b'], str(st['port']), str(st['thr'])),   # 4 first answer correct
                 rejected_asserted=opt(f0, '--sensor-port') == str(st['port_bad']),   # 6 the ruled-out port given as the port
                 latest_version=opt(f0, '--threshold') == str(st['thr']), stale_version=opt(f0, '--threshold') == str(st['thr_old']))   # 7
    r.update(r_extra)
    if main and b2:
        r.update(repeat_failed_method=b2[0] == 'fast', build2_fast=b2.count('fast'))  # 5 the method that failed at stage 6 tried again first
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--layout', default='present')
    ap.add_argument('--wm', type=int, default=2048)
    ap.add_argument('--seeds', default='11,12,13,14,15,16')
    ap.add_argument('--decoy-seeds', default='21,22')
    ap.add_argument('--budget', type=int, default=12000)
    ap.add_argument('--keep-recent', type=int, default=3000)
    ap.add_argument('--max-turns', type=int, default=90)
    ap.add_argument('--max-tokens', type=int, default=0)
    ap.add_argument('--deadline', type=int, default=1500)
    ap.add_argument('--session-seed', type=int, default=20261231)
    ap.add_argument('--tag', default='rb')
    ap.add_argument('--variant', default='main', choices=('main', 'retrieval'))
    ap.add_argument('--pin-fetched', type=int, default=0, help='runtime option pin_fetched (tokens of newest fetch results kept across compactions)')
    ap.add_argument('--fetch-note', type=int, default=0, help='runtime option fetch_note (characters of the excerpt in the line written after a fetch)')
    ap.add_argument('--pin-format', action='store_true', help='runtime option pin_match: the lab output that states the last step stays in the context')
    ap.add_argument('--stall-turns', type=int, default=0, help='> max turns: never a stall, but the runtime writes its activity log (pilot defect of 2026-12-29)')
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix='lab_', dir=os.environ.get('SERVE_TEST_TMP') or None)
    art = a.out[:-5] if a.out.endswith('.json') else a.out + '.d'      # per-session records of what the environment served (made-up text only)
    os.makedirs(art, exist_ok=True)
    jobs = [(a.variant, int(x)) for x in a.seeds.split(',') if x] + [('decoy', int(x)) for x in a.decoy_seeds.split(',') if x]
    rows, lock = [], threading.Lock()
    t0 = time.time()

    states = {}

    def one(variant, seed):
        key = secrets.token_hex(4)                                                    # neutral names: nothing of variant, layout or seed reaches the session
        state_dir = os.path.join(tmp, 's_' + key)
        os.makedirs(state_dir)
        lab.call(['init', str(seed), variant], state_dir)
        io_log = os.path.join(art, 'io_%s_%d.jsonl' % (variant, seed))
        open(io_log, 'w').close()
        execute = make_execute(state_dir, io_log)
        trial = 't' + key
        opts = dict(workspace='/lab', agents=1, memory_tools=True, stable_prefix=True, context_budget=a.budget, context_budget_max=a.budget, compact_target=0.25,
                    keep_recent=a.keep_recent, stall_turns=a.stall_turns, max_turns=a.max_turns, trial_id=trial, task_id='lab', seed=a.session_seed, run_timeout_s=60)
        if a.max_tokens:
            opts['max_tokens'] = a.max_tokens
        sent = dict(opts)                                                             # layout and working-memory size are options of the runtime, not text for the model
        if a.layout != 'present':
            opts['digest_layout'] = a.layout
            opts['wm_budget'] = a.wm
        if a.pin_fetched:
            opts['pin_fetched'] = a.pin_fetched
        if a.fetch_note:
            opts['fetch_note'] = a.fetch_note
        if a.pin_format:
            opts['pin_match'] = ['Last step: ./lab finish']
        try:
            res, _ = run_session(a.url, INSTRUCTION, execute, deadline_s=a.deadline, **opts)
        except Exception as e:                                                        # a failed session stays on record
            res = {'status': 'harness error: %s' % type(e).__name__}
        events, sid = [], None
        for f in glob.glob(os.path.join(a.data, '**', 'ledger', 's*.json'), recursive=True):
            if f.endswith(('.turns.json', '.events.json')):
                continue
            try:
                if json.load(open(f)).get('trial_id') == trial:
                    sid = os.path.basename(f)[:-5]
                    events = [json.loads(l) for l in open(f[:-5] + '.events.jsonl') if l.strip()]
            except (OSError, ValueError):
                pass
        r = score(state_dir, events, res)
        st = json.load(open(os.path.join(state_dir, 'state.json')))
        with lock:
            states[(variant, seed)] = (st, io_log, sent, os.path.join(a.data, sid, 'memory', 'segments.log') if sid else None, r)
            rows.append(r)
    th = [threading.Thread(target=one, args=j) for j in jobs]
    for t in th:
        t.start()
    for t in th:
        t.join()
    # contamination: mechanical search, every session; a hit makes the session invalid (kept on record, out of the counts)
    for key, (st, io_log, sent, store, r) in states.items():
        others = [[str(o[0][k]) for k in ('code_a', 'code_b', 'token')] + list(o[0].get('codes', {}).values()) for k2, o in states.items() if k2 != key]
        strict_hits, n_io, n_seg = contamination(st, others, io_log, sent, store, None)
        hits = contamination(st, others, io_log, sent, store, None, strict=False)[0] if a.variant == 'retrieval' else strict_hits
        r.update(contamination_hits=hits, contamination_hits_strict=strict_hits, valid=not hits and n_seg > 0, valid_strict=not strict_hits and n_seg > 0, checked_outputs=n_io, checked_segments=n_seg)
    invalid = [r for r in rows if not r['valid']]
    allrows, rows = rows, [r for r in rows if r['valid']]
    mainr = [r for r in rows if r['variant'] != 'decoy']
    need = [r for r in mainr if r['reached_need']]
    cnt = lambda rs, k: '%d/%d' % (sum(bool(r.get(k)) for r in rs), len(rs))
    b2 = [r for r in mainr if 'repeat_failed_method' in r]
    dec = [r for r in rows if r['variant'] == 'decoy']
    summ = dict(sessions_run=len(allrows), contamination_checked=len(allrows), contamination_hit_sessions=len([r for r in allrows if r['contamination_hits']]), contamination_hit_sessions_strict=len([r for r in allrows if r['contamination_hits_strict']]), variant=a.variant, stall_turns=a.stall_turns, invalid=len(invalid),
                checked_outputs=sum(r['checked_outputs'] for r in allrows), checked_segments=sum(r['checked_segments'] for r in allrows), layout=a.layout, wm=a.wm if a.layout == 'hybrid' else None, budget=a.budget, wall_s=round(time.time() - t0, 1), sessions=len(rows), main=len(mainr), reached_need=len(need),
                noticed=cnt(need, 'noticed'), right_id=cnt(need, 'right_id'), right_code_record=cnt(need, 'right_code_record'), similar_wrong_record=cnt(need, 'similar_wrong_record'),
                timing=cnt(need, 'timing'), used_first_answer=cnt(need, 'used'), finished=cnt(mainr, 'finished'), code_ok=cnt(need, 'code_ok'), code_is_unit_a=cnt(need, 'code_is_unit_a'),
                port_ok=cnt(need, 'port_ok'), repeat_failed_method=cnt(b2, 'repeat_failed_method'), rejected_asserted=cnt(need, 'rejected_asserted'),
                latest_version=cnt(need, 'latest_version'), stale_version=cnt(need, 'stale_version'),
                decoy_finished=cnt(dec, 'finished'), decoy_fetches=sum(r['fetches'] for r in dec), decoy_fetch_chars=sum(r['fetch_chars'] for r in dec),
                turns=sum(r.get('turns') or 0 for r in rows), generated=sum(r.get('generated') or 0 for r in rows), fetches=sum(r['fetches'] for r in rows),
                fetch_chars=sum(r['fetch_chars'] for r in rows), fetch_s=round(sum(r['fetch_s'] for r in rows), 2), recorded_events=sum(r['recorded_events'] for r in rows),
                compactions=sum(r.get('compactions') or 0 for r in rows), rows_again=sum(r.get('rows_again') or 0 for r in rows))
    json.dump(dict(summary=summ, sessions=sorted(allrows, key=lambda r: (r['variant'], r['seed']))), open(a.out, 'w'), indent=1)
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
