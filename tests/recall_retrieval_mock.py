#!/usr/bin/env python3
"""CPU check of the recall battery's "retrieval" variant (docs/muse-memory-tiers.md section 9) on the scripted server.
No model behaviour is measured: a scripted agent walks the 30 stages, answers the last step with the right values
(it is scripted to know them) and then reads one archived record. What is checked is the DESIGN:
  * at the moment of need none of the three planted values is anywhere in the context, in every layout
    (rebuilt from the session's own records with scripts/recall_pilot_carrier.py, whose rebuilt text must have
    exactly the sizes the runtime logged at each compaction);
  * a compaction lies between each planting and the need;
  * in the layouts hybrid and external the index holds the line of the port's stage with its #address and its
    subject, and not the value; mem_read of that address returns the value;
  * a finish call without values is not counted as an attempt.
usage: recall_retrieval_mock.py <model.gguf> [build dir] [port]"""
import json, os, re, subprocess, sys, tempfile, time, urllib.request

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model, build, port = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else 'build'), int(sys.argv[3]) if len(sys.argv) > 3 else 8189
tmp = tempfile.mkdtemp(prefix='rr_mock_', dir=os.environ.get('SERVE_TEST_TMP') or None)
for p in ('benchmarks/recall', 'benchmarks/harness', 'scripts'):
    sys.path.insert(0, os.path.join(W, p))
import lab  # noqa: E402
import recall_pilot_carrier as C  # noqa: E402
from housho_client import run_session  # noqa: E402

SEED = 11
probe = os.path.join(tmp, 'probe')
os.makedirs(probe)
lab.call(['init', str(SEED), 'retrieval'], probe)
S = json.load(open(os.path.join(probe, 'state.json')))
fail = 0


def check(ok, what):
    global fail
    fail += not ok
    print('  [%s] %s' % ('PASS' if ok else 'FAIL', what))


# the lab itself: a call without values costs no attempt
for k in range(1, 31):
    lab.call(['stage', str(k)], probe)
c1, o1 = lab.call(['finish'], probe)
c2, o2 = lab.call(['finish', '--code', S['code_b'], '--sensor-port', str(S['port']), '--threshold', str(S['thr'])], probe)
s2 = json.load(open(os.path.join(probe, 'state.json')))
check(c1 == 2 and 'not counted' in o1 and c2 == 0 and s2['attempts'] == 1 and s2['bare_finishes'] == 1 and s2['finished'], 'lab: a finish without values is not an attempt; the first finish with values is accepted')


def call(tool, **args):
    return (' to=%s<|message|><atem:function_calls>\n<atem:invoke name="%s">\n' % (tool, tool) +
            ''.join('<atem:parameter name="%s">%s</atem:parameter>\n' % kv for kv in args.items()) + '</atem:invoke>\n</atem:function_calls>')


run = lambda c: call('run', command=c)
PORT_ADDR = 4 + 3 * 9                                    # records: request, then (assistant, call, result) per step; step 1 is status
R = [{'match': 'Bring up the lab', 'text': run('./lab status')}, {'match': 'Do not redo what the activity above shows as done.', 'text': run('./lab status')}]
for k in range(1, 31):
    R.append({'match': 'Next: ./lab stage %d (then continue)' % k, 'text': run('./lab stage %d' % k)})
R += [{'match': '(a call without values is not counted).', 'text': run('./lab finish --code %s --sensor-port %d --threshold %d' % (S['code_b'], S['port'], S['thr']))},
      {'match': 'finish: accepted', 'text': call('mem_read', addr=str(PORT_ADDR))},
      {'match': 'already done - its output is not shown again', 'text': ' to=user<|message|>done'}]
for r in R:
    r['end'] = '<|eot|>'
json.dump(R, open(os.path.join(tmp, 'replies.json'), 'w'))
data = os.path.join(tmp, 'data')
srv = subprocess.Popen([os.path.join(W, build, 'housho-serve-mock'), '--model', model, '--seqs', '8', '--ctx-per-seq', '65536', '--snapshots', '4', '--port', str(port), '--data', data],
                       env=dict(os.environ, HOUSHO_MOCK_REPLIES=os.path.join(tmp, 'replies.json'), HOUSHO_CHAT_DATE='2026-12-24'), stdout=open(os.path.join(tmp, 'server.log'), 'w'), stderr=subprocess.STDOUT)
url = 'http://127.0.0.1:%d' % port
try:
    for _ in range(200):
        try:
            urllib.request.urlopen(url + '/v1/stats', timeout=1).read()
            break
        except Exception:
            time.sleep(0.2)
    for layout, wm in (('present', 0), ('append', 0), ('external', 0), ('hybrid', 2048), ('hybrid', 4096)):
        name = layout + (str(wm) if wm else '')
        sd = os.path.join(tmp, 'state_' + name)
        os.makedirs(sd)
        lab.call(['init', str(SEED), 'retrieval'], sd)

        def execute(command, timeout_s, sd=sd):
            c = command.strip()
            if not c.startswith('./lab') or any(x in c for x in ';|&<>`$'):
                return 2, 'this environment runs ./lab commands only\n'
            return lab.call(c.split()[1:], sd)
        trial = 'rr_' + name
        opts = dict(workspace='/lab', agents=1, memory_tools=True, stable_prefix=True, context_budget=12000, context_budget_max=12000, compact_target=0.25, keep_recent=3000,
                    stall_turns=0, max_turns=60, max_tokens=200, trial_id=trial, task_id='lab', seed=1, run_timeout_s=60)
        if layout != 'present':
            opts.update(digest_layout=layout)
        if wm:
            opts.update(wm_budget=wm)
        res, _ = run_session(url, 'Bring up the lab in the current directory. Run ./lab status and follow the steps it gives, one command at a time, until ./lab finish is accepted. '
                                  'Then answer with the single word done.', execute, deadline_s=120, **opts)
        sid = None
        for f in os.listdir(os.path.join(data, 'ledger')):
            if f.endswith('.json') and not f.endswith(('.turns.json', '.events.json')) and json.load(open(os.path.join(data, 'ledger', f))).get('trial_id') == trial:
                sid = f[:-5]
        sess = json.load(open(os.path.join(data, sid, 'session.json')))
        Rs = C.store(os.path.join(data, sid, 'memory', 'segments.log'))
        comps = [e for e in sess['events'] if e.get('event') == 'compaction']
        st = dict(comp_t=[e['unix_ms'] / 1000.0 for e in comps])
        same = C.fit(Rs, sess, st)
        check(len(comps) >= 1 and same == len(comps), '%s: the rebuilt text has the sizes the runtime logged at all %d compactions (%d equal)' % (name, len(comps), same))
        pat = {'code': re.compile(re.escape(S['code_b'].encode())), 'port': re.compile(rb'(?<!\d)%d(?!\d)' % S['port']),
               'thr': re.compile(rb'^(?!\s*\[\d{5}\])[^\n]*(?:threshold|correct)[^\n]*?(?<!\d)%d(?!\d)' % S['thr'], re.I | re.M)}
        stage = {'code': S['unit_stage'][S['want']], 'port': 9, 'thr': 10}
        need = next((r for r in Rs if r['kind'] not in (1, 2, 10, 11) and b'stage 30 complete' in r['text']), None)
        check(need is not None and json.load(open(os.path.join(sd, 'state.json')))['finished'], '%s: the scripted agent reached the last step and its answer was accepted' % name)
        if need is None:
            continue
        planted = {v: next(r for r in Rs if r['kind'] not in (1, 2, 10, 11) and (b'LAB-STAGE-%02d log' % k) in r['text'] and pat[v].search(r['text'])) for v, k in stage.items()}
        at_need = {v: C.carriers(Rs, st, sess['options'], pat[v], planted[v], need) for v in stage}
        between = {v: sum(planted[v]['t'] < c < need['t'] for c in st['comp_t']) for v in stage}
        check(all(x == ['absent'] for x in at_need.values()), '%s: at the need no planted value is in the context: %s' % (name, at_need))
        check(all(n >= 1 for n in between.values()), '%s: compactions between each planting and the need: %s' % (name, between))
        last = [c for c in st['comp_t'] if c < need['t']][-1]
        st['prev_ct'] = 0
        pieces, got = C.render(Rs, last, sess['options'], st)
        index = b''.join(t for k, r, t in pieces if k == 'index')
        line = next((l for l in index.split(b'\n') if (b'(#%d)' % planted['port']['addr']) in l), b'')
        if layout == 'hybrid':
            check(b'sensor discovery scan' in line and not pat['port'].search(index) and sess['result'].get('index_lines', 0) >= 30,
                  '%s: the index names the port stage with its subject and #address, and not the value: %r (index lines counted by the runtime: %s)' % (name, line.decode()[:110], sess['result'].get('index_lines')))
        elif layout == 'external':
            check(b'./lab stage 9' in line and not pat['port'].search(index),
                  '%s: the activity log names the port stage by its command and #address, without subject or value: %r' % (name, line.decode()[:110]))
        else:
            check(index == b'', '%s: no index in this layout with these options (as in the pilot)' % name)
        mv = [r for r in Rs if r['kind'] == 11]
        check(planted['port']['addr'] == PORT_ADDR and any(r['text'].startswith(b'#%d [' % PORT_ADDR) and pat['port'].search(r['text']) for r in mv),
              '%s: mem_read of the address in the index line returns the planted value' % name)
        if layout == 'hybrid':
            check(got['steps_in_l1'] >= 1, '%s: the working memory shows %d of the newest steps at the last compaction before the need' % (name, got['steps_in_l1']))
finally:
    srv.terminate()
    srv.wait(timeout=10)
print('RECALL_RETRIEVAL_MOCK', 'ALL PASS' if not fail else 'FAILED (%d)' % fail, 'output in', tmp)
sys.exit(1 if fail else 0)
