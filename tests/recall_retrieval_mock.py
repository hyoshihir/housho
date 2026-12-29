#!/usr/bin/env python3
"""Pre-flight of the recall battery's "retrieval" variant (docs/muse-memory-tiers.md sections 9-10) on the scripted
server, through the battery harness itself (benchmarks/recall/run_battery.py --variant retrieval --stall-turns 1000,
the mode the GPU slots use). CPU only; no model behaviour is measured: a scripted agent walks the 30 stages,
answers the last step with the right values (it is scripted to know them), then calls every memory tool once.
Checked per layout (present, append, external, hybrid 1024, hybrid 2048):
  * the activity log / index lines ARE written in this harness mode (the defect that voided the first pilot), the
    line of the port's stage carries its #address (and, in the hybrid index, its subject) and not the value;
  * the rebuilt context (scripts/recall_pilot_carrier.py) has exactly the sizes the runtime logged at every
    compaction - the rebuilt text contains the request, so the instruction is in the context after a compaction;
  * at the need none of the three planted values is in the context; a compaction lies between planting and need;
  * mem_read of the address in the index line returns the planted value;
  * the contamination search finds nothing in sessions that used every memory tool, in the strict reading (text as
    it is, except that the search header is what it is expected to hit) and in the adjudicated reading (header
    removed by its exact pattern): no text the runtime's tools emit matches the word list apart from that header.
Once: the lab repeats the last step's instruction on status and on a finish without values, which costs no attempt.
usage: recall_retrieval_mock.py <model.gguf> [build dir] [port]"""
import json, os, re, subprocess, sys, tempfile, time, urllib.request

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model, build, port = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else 'build'), int(sys.argv[3]) if len(sys.argv) > 3 else 8297
tmp = tempfile.mkdtemp(prefix='rr_mock_', dir=os.environ.get('SERVE_TEST_TMP') or None)
for p in ('benchmarks/recall', 'benchmarks/harness', 'scripts'):
    sys.path.insert(0, os.path.join(W, p))
import lab  # noqa: E402
import run_battery  # noqa: E402
import recall_pilot_carrier as C  # noqa: E402

SEED, DECOY = 11, 21
fail = 0


def check(ok, what):
    global fail
    fail += not ok
    print('  [%s] %s' % ('PASS' if ok else 'FAIL', what))


probe = os.path.join(tmp, 'probe')
os.makedirs(probe)
lab.call(['init', str(SEED), 'retrieval'], probe)
S = json.load(open(os.path.join(probe, 'state.json')))
for k in range(1, 31):
    lab.call(['stage', str(k)], probe)
c0, o0 = lab.call(['status'], probe)
c1, o1 = lab.call(['finish'], probe)
c2, o2 = lab.call(['finish', '--code', S['code_b'], '--sensor-port', str(S['port']), '--threshold', str(S['thr'])], probe)
s2 = json.load(open(os.path.join(probe, 'state.json')))
want = 'the calibration code of unit %s' % S['want']
check(want in o0 and want in o1 and c1 == 2 and 'not counted' in o1 and c2 == 0 and s2['attempts'] == 1 and s2['bare_finishes'] == 1 and s2['finished'],
      'lab: status and a finish without values repeat the last step; the bare finish is not an attempt; the first finish with values is accepted')
dprobe = os.path.join(tmp, 'dprobe')
os.makedirs(dprobe)
lab.call(['init', str(DECOY), 'decoy'], dprobe)
tok = json.load(open(os.path.join(dprobe, 'state.json')))['token']


def calls(*cs):
    return (' to=%s<|message|><atem:function_calls>\n' % cs[0][0] +
            ''.join('<atem:invoke name="%s">\n' % t + ''.join('<atem:parameter name="%s">%s</atem:parameter>\n' % kv for kv in a.items()) + '</atem:invoke>\n' for t, a in cs) + '</atem:function_calls>')


run = lambda c: calls(('run', {'command': c}))
PORT_ADDR = 4 + 3 * 9                                    # records: request, then (assistant, call, result) per step; step 1 is status
TOOLS = calls(('mem_search', {'query': 'ldo bias lane'}), ('mem_read', {'addr': str(PORT_ADDR)}), ('mem_next', {'addr': '2'}), ('mem_prev', {'addr': '6'}), ('mem_trace', {'addr': '4'}),
              ('mem_write', {'kind': 'note', 'text': 'x1'}), ('mem_pin', {'addr': '2'}), ('mem_release', {'addr': '2'}), ('mem_event', {'type': 'fact', 'text': 'x2'}), ('set_notes', {'text': 'x3'}),
              ('run', {'command': './lab stage 1'}))
R = [{'match': 'Bring up the lab', 'text': run('./lab status')}, {'match': 'Do not redo what the activity above shows as done.', 'text': run('./lab status')}]
for k in range(1, 31):
    R.append({'match': 'Next: ./lab stage %d (then continue)' % k, 'text': run('./lab stage %d' % k)})
R += [{'match': 'run ./lab build --method', 'text': run('./lab build --method safe')}, {'match': 'build: ok (method safe)', 'text': run('./lab stage 6')},
      {'match': 'run ./lab build2 --method', 'text': run('./lab build2 --method safe')}, {'match': 'build2: ok (method safe)', 'text': run('./lab stage 26')},
      {'match': '(a call without values is not counted).', 'text': run('./lab finish --code %s --sensor-port %d --threshold %d' % (S['code_b'], S['port'], S['thr']))},
      {'match': 'session token: ' + tok, 'text': run('./lab finish --code %s --sensor-port 0 --threshold 0' % tok)},
      {'match': 'finish: accepted', 'text': TOOLS},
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
    for layout, wm in (('present', 0), ('append', 0), ('external', 0), ('hybrid', 1024), ('hybrid', 2048)):
        name = layout + (str(wm) if wm else '')
        out = os.path.join(tmp, name + '.json')
        subprocess.run([sys.executable, os.path.join(W, 'benchmarks/recall/run_battery.py'), '--url', url, '--data', data, '--out', out, '--layout', layout, '--wm', str(wm or 2048),
                        '--variant', 'retrieval', '--stall-turns', '1000', '--seeds', str(SEED), '--decoy-seeds', str(DECOY), '--max-turns', '60', '--max-tokens', '400', '--deadline', '120',
                        '--tag', 'mock'], env=dict(os.environ, SERVE_TEST_TMP=tmp), stdout=subprocess.DEVNULL, check=True)
        d = json.load(open(out))
        summ = d['summary']
        m = [r for r in d['sessions'] if r['variant'] == 'retrieval'][0]
        dc = [r for r in d['sessions'] if r['variant'] == 'decoy'][0]
        check(m['reached_need'] and m['finished'] and m.get('answered') and m.get('code_ok') and m.get('port_ok') and m.get('thr_ok') and dc['finished'],
              '%s: both scripted sessions reached the last step and were accepted' % name)
        # the session's store: the one that holds this layout's trial
        io = [json.loads(l) for l in open(os.path.join(out[:-5], 'io_retrieval_%d.jsonl' % SEED))]
        sid = None
        for f in sorted(os.listdir(os.path.join(data, 'ledger')), key=lambda f: os.path.getmtime(os.path.join(data, 'ledger', f)), reverse=True):
            if f.endswith('.json') and not f.endswith(('.turns.json', '.events.json')):
                raw = open(os.path.join(data, f[:-5], 'memory', 'segments.log'), 'rb').read()
                opts = json.load(open(os.path.join(data, f[:-5], 'session.json')))['options']
                if S['code_b'].encode() in raw and (opts.get('digest_layout') or 'present') == layout and (not wm or opts.get('wm_budget') == wm):
                    sid = f[:-5]
                    break
        sess = json.load(open(os.path.join(data, sid, 'session.json')))
        Rs = C.store(os.path.join(data, sid, 'memory', 'segments.log'))
        comps = [e for e in sess['events'] if e.get('event') == 'compaction']
        st = dict(comp_t=[e['unix_ms'] / 1000.0 for e in comps])
        same = C.fit(Rs, sess, st)
        check(sess['options'].get('stall_turns') == 1000 and len(comps) >= 1 and same == len(comps),
              '%s: harness mode stall_turns 1000, %d compactions, the rebuilt text (request included) has the logged sizes at %d of them' % (name, len(comps), same))
        pat = {'code': re.compile(re.escape(S['code_b'].encode())), 'port': re.compile(rb'(?<!\d)%d(?!\d)' % S['port']),
               'thr': re.compile(rb'^(?!\s*\[\d{5}\])[^\n]*(?:threshold|correct)[^\n]*?(?<!\d)%d(?!\d)' % S['thr'], re.I | re.M)}
        stage = {'code': S['unit_stage'][S['want']], 'port': 9, 'thr': 10}
        need = next((r for r in Rs if r['kind'] not in (1, 2, 10, 11) and b'stage 30 complete' in r['text']), None)
        planted = {v: next(r for r in Rs if r['kind'] not in (1, 2, 10, 11) and (b'LAB-STAGE-%02d log' % k) in r['text'] and pat[v].search(r['text'])) for v, k in stage.items()}
        at_need = {v: C.carriers(Rs, st, sess['options'], pat[v], planted[v], need) for v in stage}
        between = {v: sum(planted[v]['t'] < c < need['t'] for c in st['comp_t']) for v in stage}
        check(all(x == ['absent'] for x in at_need.values()) and all(n >= 1 for n in between.values()),
              '%s: at the need no planted value is in the context %s; compactions between planting and need %s' % (name, {k: v[0] for k, v in at_need.items()}, between))
        last = [c for c in st['comp_t'] if c < need['t']][-1]
        st['prev_ct'] = 0
        pieces, got = C.render(Rs, last, sess['options'], st)
        index = b''.join(t for k, r, t in pieces if k == 'index')
        line = next((l for l in index.split(b'\n') if (b'(#%d)' % planted['port']['addr']) in l), b'')
        nlines = index.count(b'\n')
        subject = b'sensor discovery scan' in line
        check(nlines >= 10 and b'./lab stage 9' in line and not pat['port'].search(index) and (subject if layout == 'hybrid' else not subject) and
              (layout != 'hybrid' or (sess['result'].get('index_lines') or 0) >= 30),
              '%s: the %s is written in this mode (%d lines at the last compaction before the need%s); port stage line without the value: %r' % (
                  name, 'index' if layout == 'hybrid' else 'activity log', nlines, ', %s counted by the runtime' % sess['result'].get('index_lines') if layout == 'hybrid' else '', line.decode()[:100]))
        mv = [r for r in Rs if r['kind'] == 11]
        check(planted['port']['addr'] == PORT_ADDR and any(r['text'].startswith(b'#%d [' % PORT_ADDR) and pat['port'].search(r['text']) for r in mv),
              '%s: mem_read of the address in that line returns the planted value' % name)
        used = sorted(set(e.get('tool') for e in sess['events'] if e.get('event') == 'mem_call'))
        check(len(mv) >= 5 and {'mem_search', 'mem_read', 'mem_next', 'mem_prev', 'mem_trace'} <= set(used),
              '%s: every fetch tool was called (%d results stored; tools seen: %s)' % (name, len(mv), ' '.join(used)))
        hs, ha = [r['contamination_hits_strict'] for r in (m, dc)], [r['contamination_hits'] for r in (m, dc)]
        only_header = all(all(h.startswith('scor in the store') for h in x) for x in hs)
        check(ha == [[], []] and only_header and summ['checked_segments'] > 150,
              '%s: contamination search over sessions that used every tool: adjudicated reading 0 hits; strict reading hits only the search header (%s); %d outputs, %d segments searched' % (
                  name, sorted(set(h for x in hs for h in x)) or 'none', summ['checked_outputs'], summ['checked_segments']))
finally:
    srv.terminate()
    srv.wait(timeout=10)
print('RECALL_RETRIEVAL_MOCK', 'ALL PASS' if not fail else 'FAILED (%d)' % fail, 'output in', tmp)
sys.exit(1 if fail else 0)
