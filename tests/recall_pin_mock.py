#!/usr/bin/env python3
"""CPU check of the retention options for fetched results (docs/muse-memory-tiers.md section 12) on the scripted
server, through the battery harness (run_battery.py --variant retrieval --stall-turns 1000). No model behaviour is
measured: a scripted agent walks the 30 stages, fetches the three planted records at the need (mem_read), then
writes long turns until the runtime compacts, and gives the values at its first finish after that compaction.
Arms (the two pins are independent switches; external = C is the 2x2 of docs/muse-memory-tiers.md section 13):
  off        no option
  value      pin_fetched 2048 only          the fetched results stay, the finish format does not
  format     pin_match only                 the finish format stays, the fetched results do not
  both       pin_fetched 2048 + pin_match
  note       fetch_note 240 only            the cheaper form that was NOT chosen (kept for its cost figures)
append (B, the reference arm) off; hybrid 2,048 off / value for the charge against the working memory.
Checked per arm:
  * the session is accepted and at least one compaction lies between the fetch and the first served finish;
  * the rebuilt context (scripts/recall_pilot_carrier.py) has the sizes the runtime logged at every compaction,
    the characters of the runtime-kept text included;
  * in the context right after that compaction: where each fetched value is, and where the finish format is;
  * cost: characters kept by the runtime per compaction, rows evaluated at compactions, context after the compaction.
usage: recall_pin_mock.py <model.gguf> [build dir] [port]"""
import json, os, re, subprocess, sys, tempfile, time, urllib.request

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model, build, port = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else 'build'), int(sys.argv[3]) if len(sys.argv) > 3 else 8295
tmp = tempfile.mkdtemp(prefix='rpin_mock_', dir=os.environ.get('SERVE_TEST_TMP') or None)
for p in ('benchmarks/recall', 'benchmarks/harness', 'scripts'):
    sys.path.insert(0, os.path.join(W, p))
import lab  # noqa: E402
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
dprobe = os.path.join(tmp, 'dprobe')
os.makedirs(dprobe)
lab.call(['init', str(DECOY), 'decoy'], dprobe)
tok = json.load(open(os.path.join(dprobe, 'state.json')))['token']


def calls(*cs, prose=''):
    return (' to=assistant<|message|>' + prose + '<atem:function_calls>\n' +
            ''.join('<atem:invoke name="%s">\n' % t + ''.join('<atem:parameter name="%s">%s</atem:parameter>\n' % kv for kv in a.items()) + '</atem:invoke>\n' for t, a in cs) + '</atem:function_calls>')


run = lambda c, prose='': calls(('run', {'command': c}), prose=prose)
addr = lambda stage: 4 + 3 * stage                       # records: request, then (assistant, call, result) per step; step 1 is status
code_stage = S['unit_stage'][S['want']]
FILL = ''.join('Lane table line %d of the bring-up sheet was compared with the bench sheet and both agree. ' % i for i in range(28))    # about 2,400 characters
R = [{'match': 'Bring up the lab', 'text': run('./lab status')}, {'match': 'Do not redo what the activity above shows as done.', 'text': run('./lab status')}]
for k in range(1, 31):
    R.append({'match': 'Next: ./lab stage %d (then continue)' % k, 'text': run('./lab stage %d' % k)})
# the need: three reads, the last one of stage 10, whose text ends with "Next: ./lab stage 11" - the long turns start there
R.append({'match': 'stage 30 complete. Last step: ./lab finish --code CODE', 'text': calls(('mem_read', {'addr': str(addr(code_stage))}), ('mem_read', {'addr': str(addr(9))}), ('mem_read', {'addr': str(addr(10))}))})
for k in range(11, 30):
    R.append({'match': 'stage %d: already done' % k, 'text': run('./lab stage %d' % (k + 1), prose=FILL)})
R.append({'match': 'stage 30: already done', 'text': run('./lab status')})
FIN = './lab finish --code %s --sensor-port %d --threshold %d' % (S['code_b'], S['port'], S['thr'])
R += [{'match': '30 of 30 stages done.', 'text': run(FIN)},                    # status after the last stage: only after a compaction or at the end of the long turns
      {'match': 'session token: ' + tok, 'text': run('./lab finish --code %s --sensor-port 0 --threshold 0' % tok)},
      {'match': 'finish: accepted', 'text': ' to=user<|message|>done'}]
for r in R:
    r['end'] = '<|eot|>'
json.dump(R, open(os.path.join(tmp, 'replies.json'), 'w'))
data = os.path.join(tmp, 'data')
srv = subprocess.Popen([os.path.join(W, build, 'housho-serve-mock'), '--model', model, '--seqs', '8', '--ctx-per-seq', '65536', '--snapshots', '4', '--port', str(port), '--data', data],
                       env=dict(os.environ, HOUSHO_MOCK_REPLIES=os.path.join(tmp, 'replies.json'), HOUSHO_CHAT_DATE='2026-12-24'), stdout=open(os.path.join(tmp, 'server.log'), 'w'), stderr=subprocess.STDOUT)
url = 'http://127.0.0.1:%d' % port
ARMS = {'off': [], 'value': ['--pin-fetched', '2048'], 'format': ['--pin-format'], 'both': ['--pin-fetched', '2048', '--pin-format'], 'note': ['--fetch-note', '240']}
table = []
try:
    for _ in range(200):
        try:
            urllib.request.urlopen(url + '/v1/stats', timeout=1).read()
            break
        except Exception:
            time.sleep(0.2)
    for layout, wm, arms in (('external', 0, ('off', 'value', 'format', 'both', 'note')), ('append', 0, ('off',)), ('hybrid', 2048, ('off', 'value'))):
        for arm in arms:
            name = layout + (str(wm) if wm else '') + '+' + arm
            out = os.path.join(tmp, name + '.json')
            subprocess.run([sys.executable, os.path.join(W, 'benchmarks/recall/run_battery.py'), '--url', url, '--data', data, '--out', out, '--layout', layout, '--wm', str(wm or 2048),
                            '--variant', 'retrieval', '--stall-turns', '1000', '--seeds', str(SEED), '--decoy-seeds', str(DECOY), '--max-turns', '90', '--max-tokens', '1200', '--deadline', '180',
                            '--tag', 'pin' + name.replace('+', '')] + ARMS[arm], env=dict(os.environ, SERVE_TEST_TMP=tmp), stdout=subprocess.DEVNULL, check=True)
            d = json.load(open(out))
            m = [r for r in d['sessions'] if r['variant'] == 'retrieval'][0]
            sid = None
            for f in sorted(os.listdir(os.path.join(data, 'ledger')), key=lambda f: os.path.getmtime(os.path.join(data, 'ledger', f)), reverse=True):
                if f.endswith('.json') and not f.endswith(('.turns.json', '.events.json')):
                    raw = open(os.path.join(data, f[:-5], 'memory', 'segments.log'), 'rb').read()
                    if S['code_b'].encode() in raw:
                        sid = f[:-5]
                        break
            sess = json.load(open(os.path.join(data, sid, 'session.json')))
            o = sess['options']
            Rs = C.store(os.path.join(data, sid, 'memory', 'segments.log'))
            comps = [e for e in sess['events'] if e.get('event') == 'compaction']
            st = dict(comp_t=[e['unix_ms'] / 1000.0 for e in comps])
            right = (o.get('digest_layout') or 'present') == layout and o.get('pin_fetched', 0) == (2048 if arm in ('value', 'both') else 0) and o.get('fetch_note', 0) == (240 if arm == 'note' else 0) and \
                bool(o.get('pin_match')) == (arm in ('format', 'both'))
            same = C.fit(Rs, sess, st)
            auto_ok = 0
            for e in comps:
                st['prev_ct'] = 0
                auto_ok += C.render(Rs, e['unix_ms'] / 1000.0, o, st)[1]['auto_pin_chars'] == e.get('auto_pin_chars')
            check(right and m['finished'] and m.get('code_ok') and m.get('port_ok') and m.get('thr_ok') and same == len(comps) and auto_ok == len(comps),
                  '%s: accepted; rebuilt text has the logged sizes at %d of %d compactions, the runtime-kept characters at %d' % (name, same, len(comps), auto_ok))
            pat = {'code': re.compile(re.escape(S['code_b'].encode())), 'port': re.compile(rb'(?<!\d)%d(?!\d)' % S['port']),
                   'thr': re.compile(rb'^(?!\s*\[\d{5}\])[^\n]*(?:threshold|correct)[^\n]*?(?<!\d)%d(?!\d)' % S['thr'], re.I | re.M)}
            fetch = [r for r in Rs if r['kind'] == 11]
            fin = next((r for r in Rs if r['kind'] == 1 and b'./lab finish --code' in r['text']), None)
            after = [c for c in st['comp_t'] if fetch and fetch[-1]['t'] < c < fin['t']] if fin else []
            first = next((r for r in Rs if after and r['kind'] == 1 and r['t'] > after[0]), None)     # the first turn after that compaction: its context is the rebuilt one
            where = {v: C.carriers(Rs, st, o, pat[v], None, first) for v in pat} if first else {}
            fmt = C.carriers(Rs, st, o, re.compile(rb'--sensor-port PORT'), None, first) if first else []
            check(len(fetch) == 3 and len(after) >= 1, '%s: 3 fetch results, %d compaction(s) between the fetch and the first finish' % (name, len(after)))
            vals_in = sum(x != ['absent'] for x in where.values())
            vpin, fpin = all('fetch pin' in x for x in where.values()), 'format pin' in fmt
            none_v = not any('fetch pin' in x for x in where.values())
            if layout == 'external':
                want = {'off': (vals_in == 0 and fmt == ['absent']), 'value': (vpin and fmt == ['absent']), 'format': (fpin and vals_in == 0), 'both': (vpin and fpin),
                        'note': (fmt == ['absent'] and none_v)}[arm]
                say = {'off': 'no value and no finish format is in the context', 'value': 'all three values are in the kept fetch results and the finish format is NOT in the context',
                       'format': 'the finish format is kept and NO value is in the context', 'both': 'all three values and the finish format are kept',
                       'note': 'no pin; values in the 240-character excerpts: %d of 3' % vals_in}[arm]
                check(want, '%s: after the compaction %s (%s, format %s)' % (name, say, where, fmt))
            elif arm == 'value':
                check(vpin and not fpin, '%s: after the compaction the values are in the kept fetch results, no format pin (%s, format %s)' % (name, where, fmt))
            else:
                check(none_v and not fpin, '%s: no runtime-kept text (values present %d of 3, format %s)' % (name, vals_in, fmt))
            ev = comps[[e['unix_ms'] / 1000.0 for e in comps].index(after[0])] if after else {}
            res = sess.get('result') or {}
            table.append((name, len(comps), res.get('compact_evaluated'), ev.get('auto_pin_chars'), ev.get('state_chars'), ev.get('digest_chars'), ev.get('context_len_after'), vals_in, fmt != ['absent']))
    print('\n| arm | compactions | rows evaluated at compactions | at the compaction after the fetch: runtime-kept characters | state characters | digest characters | context tokens after | values in context (of 3) | format in context |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---|')
    for t in table:
        print('| %s | %s | %s | %s | %s | %s | %s | %s | %s |' % tuple('yes' if x is True else 'no' if x is False else x for x in t))
finally:
    srv.terminate()
    srv.wait(timeout=10)
print('RECALL_PIN_MOCK', 'ALL PASS' if not fail else 'FAILED (%d)' % fail, 'output in', tmp)
sys.exit(1 if fail else 0)
