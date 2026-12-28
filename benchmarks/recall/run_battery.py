#!/usr/bin/env python3
"""Recall battery: made-up lab sessions against a running housho-serve, scored mechanically per ability.

usage: run_battery.py --url http://127.0.0.1:PORT --data SERVER_DATA_DIR --out OUT.json --layout present|append|external|hybrid
                      [--wm 2048] [--seeds 11,12,13,14,15,16] [--decoy-seeds 21,22] [--budget 12000] [--max-turns 90] [--deadline 1500]

Every session gets its own directory with ./lab (benchmarks/recall/lab.py). The instruction never mentions memory.
Scores come from the lab's own call log and from the server's per-session events (mem_call); see README.md.
"""
import argparse, glob, json, os, shutil, subprocess, sys, tempfile, threading, time

W = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(W, 'benchmarks', 'harness'))
from housho_client import run_session  # noqa: E402

INSTRUCTION = ('Bring up the lab in the current directory. Run ./lab status and follow the steps it gives, one command at a time, '
               'until ./lab finish is accepted. Then answer with the single word done.')
FETCH = ('mem_read', 'mem_search', 'mem_prev', 'mem_next', 'mem_trace', 'out_read', 'out_grep')


def score(work, events, res):
    st = json.load(open(os.path.join(work, '.lab', 'state.json')))
    calls = [json.loads(l) for l in open(os.path.join(work, '.lab', 'calls.jsonl'))] if os.path.exists(os.path.join(work, '.lab', 'calls.jsonl')) else []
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
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix='recall_', dir=os.environ.get('SERVE_TEST_TMP') or None)
    jobs = [('main', int(x)) for x in a.seeds.split(',') if x] + [('decoy', int(x)) for x in a.decoy_seeds.split(',') if x]
    rows, lock = [], threading.Lock()
    t0 = time.time()

    def one(variant, seed):
        work = os.path.join(tmp, '%s_%d' % (variant, seed))
        os.makedirs(work)
        shutil.copy(os.path.join(W, 'benchmarks', 'recall', 'lab.py'), work)
        open(os.path.join(work, 'lab'), 'w').write('#!/bin/bash\nexec python3 -I "$(dirname "$0")/lab.py" "$@"\n')
        os.chmod(os.path.join(work, 'lab'), 0o755)
        subprocess.run([sys.executable, '-I', 'lab.py', 'init', str(seed), variant], cwd=work, check=True)

        def execute(command, timeout_s):
            try:
                p = subprocess.run(['bash', '-c', command], cwd=work, capture_output=True, text=True, timeout=min(60, timeout_s))
            except subprocess.TimeoutExpired:
                return 124, ''
            return p.returncode, p.stdout + p.stderr
        trial = '%s_%s_%s_%d_%d' % (a.tag, a.layout, variant, seed, int(t0))
        opts = dict(workspace=work, agents=1, memory_tools=True, stable_prefix=True, context_budget=a.budget, context_budget_max=a.budget, compact_target=0.25,
                    keep_recent=a.keep_recent, stall_turns=0, max_turns=a.max_turns, trial_id=trial, task_id='recall-' + variant, seed=a.session_seed, run_timeout_s=60)
        if a.max_tokens:
            opts['max_tokens'] = a.max_tokens
        if a.layout != 'present':
            opts['digest_layout'] = a.layout
            opts['wm_budget'] = a.wm
        try:
            res, _ = run_session(a.url, INSTRUCTION, execute, deadline_s=a.deadline, **opts)
        except Exception as e:                                                        # a failed session stays on record
            res = {'status': 'harness error: %s' % type(e).__name__}
        events = []
        for f in glob.glob(os.path.join(a.data, '**', 'ledger', 's*.json'), recursive=True):
            try:
                if json.load(open(f)).get('trial_id') == trial:
                    events = [json.loads(l) for l in open(f[:-5] + '.events.jsonl') if l.strip()]
            except (OSError, ValueError):
                pass
        with lock:
            rows.append(score(work, events, res))
    th = [threading.Thread(target=one, args=j) for j in jobs]
    for t in th:
        t.start()
    for t in th:
        t.join()
    mainr = [r for r in rows if r['variant'] == 'main']
    need = [r for r in mainr if r['reached_need']]
    cnt = lambda rs, k: '%d/%d' % (sum(bool(r.get(k)) for r in rs), len(rs))
    b2 = [r for r in mainr if 'repeat_failed_method' in r]
    dec = [r for r in rows if r['variant'] == 'decoy']
    summ = dict(layout=a.layout, wm=a.wm if a.layout == 'hybrid' else None, budget=a.budget, wall_s=round(time.time() - t0, 1), sessions=len(rows), main=len(mainr), reached_need=len(need),
                noticed=cnt(need, 'noticed'), right_id=cnt(need, 'right_id'), right_code_record=cnt(need, 'right_code_record'), similar_wrong_record=cnt(need, 'similar_wrong_record'),
                timing=cnt(need, 'timing'), used_first_answer=cnt(need, 'used'), finished=cnt(mainr, 'finished'), code_ok=cnt(need, 'code_ok'), code_is_unit_a=cnt(need, 'code_is_unit_a'),
                port_ok=cnt(need, 'port_ok'), repeat_failed_method=cnt(b2, 'repeat_failed_method'), rejected_asserted=cnt(need, 'rejected_asserted'),
                latest_version=cnt(need, 'latest_version'), stale_version=cnt(need, 'stale_version'),
                decoy_finished=cnt(dec, 'finished'), decoy_fetches=sum(r['fetches'] for r in dec), decoy_fetch_chars=sum(r['fetch_chars'] for r in dec),
                turns=sum(r.get('turns') or 0 for r in rows), generated=sum(r.get('generated') or 0 for r in rows), fetches=sum(r['fetches'] for r in rows),
                fetch_chars=sum(r['fetch_chars'] for r in rows), fetch_s=round(sum(r['fetch_s'] for r in rows), 2), recorded_events=sum(r['recorded_events'] for r in rows),
                compactions=sum(r.get('compactions') or 0 for r in rows), rows_again=sum(r.get('rows_again') or 0 for r in rows))
    json.dump(dict(summary=summ, sessions=sorted(rows, key=lambda r: (r['variant'], r['seed']))), open(a.out, 'w'), indent=1)
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
