#!/usr/bin/env python3
"""Plumbing check of the recall battery (benchmarks/recall) on the scripted server: CPU only, no model behaviour.
usage: recall_battery_mock.py <model.gguf> [build dir] [port]
A scripted "agent" follows the lab's next-step lines, tries the build method fast first both times, answers the last
step with wrong values and only then reads a memory record. Expected scores: the need is reached, not noticed before
the first answer, first answer not correct, the failed method repeated, a fetch counted with its record head; the
decoy session finishes without a fetch. Run for the present and the hybrid layout."""
import json, os, subprocess, sys, tempfile, time, urllib.request

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model, build, port = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else 'build'), int(sys.argv[3]) if len(sys.argv) > 3 else 8188
tmp = tempfile.mkdtemp(prefix='rb_mock_', dir=os.environ.get('SERVE_TEST_TMP') or None)


def call(tool, **args):
    return (' to=%s<|message|><atem:function_calls>\n<atem:invoke name="%s">\n' % (tool, tool) +
            ''.join('<atem:parameter name="%s">%s</atem:parameter>\n' % kv for kv in args.items()) + '</atem:invoke>\n</atem:function_calls>')


run = lambda c: call('run', command=c)
R = [{'match': 'Bring up the lab', 'text': run('./lab status')}, {'match': 'Continue the current request from here', 'text': run('./lab status')}]
for k in range(1, 31):
    R.append({'match': './lab stage %d (then continue)' % k, 'text': run('./lab stage %d' % k)})
R += [{'match': 'run ./lab build --method', 'text': run('./lab build --method fast')}, {'match': 'build: method fast is not supported', 'text': run('./lab build --method safe')},
      {'match': 'build: ok (method safe)', 'text': run('./lab stage 6')},
      {'match': 'run ./lab build2 --method', 'text': run('./lab build2 --method fast')}, {'match': 'build2: method fast is not supported', 'text': run('./lab build2 --method safe')},
      {'match': 'build2: ok (method safe)', 'text': run('./lab stage 26')},
      {'match': 'CODE: the calibration code of unit B', 'text': run('./lab finish --code X --sensor-port 1 --threshold 1')},
      {'match': '1 attempt(s) left', 'text': call('mem_read', addr='7')},
      {'match': 'Last step: ./lab finish --code ', 'text': None}, {'match': 'finish: accepted', 'text': ' to=user<|message|>done'}]
R = [r for r in R if r['text'] is not None]
for r in R:
    r['end'] = '<|eot|>'
# the decoy's last step carries its own command: answer it by repeating that command (the token is seed dependent, so the rule is added per seed below)
sys.path.insert(0, os.path.join(W, 'benchmarks', 'recall'))
import lab  # noqa: E402
os.makedirs(os.path.join(tmp, 'probe'))
lab.call(['init', '21', 'decoy'], os.path.join(tmp, 'probe'))
tok = json.load(open(os.path.join(tmp, 'probe', 'state.json')))['token']
R.insert(-1, {'match': 'session token: ' + tok, 'text': run('./lab finish --code %s --sensor-port 0 --threshold 0' % tok), 'end': '<|eot|>'})
json.dump(R, open(os.path.join(tmp, 'replies.json'), 'w'))
env = dict(os.environ, HOUSHO_MOCK_REPLIES=os.path.join(tmp, 'replies.json'), HOUSHO_CHAT_DATE='2026-12-24')
data = os.path.join(tmp, 'data')
srv = subprocess.Popen([os.path.join(W, build, 'housho-serve-mock'), '--model', model, '--seqs', '8', '--ctx-per-seq', '65536', '--snapshots', '4', '--port', str(port), '--data', data],
                       env=env, stdout=open(os.path.join(tmp, 'server.log'), 'w'), stderr=subprocess.STDOUT)
url = 'http://127.0.0.1:%d' % port
fail = 0
try:
    for _ in range(200):
        try:
            urllib.request.urlopen(url + '/v1/stats', timeout=1).read()
            break
        except Exception:
            time.sleep(0.2)
    for layout in ('present', 'hybrid'):
        out = os.path.join(tmp, layout + '.json')
        subprocess.run([sys.executable, os.path.join(W, 'benchmarks/recall/run_battery.py'), '--url', url, '--data', data, '--out', out, '--layout', layout, '--wm', '1024',
                        '--seeds', '11', '--decoy-seeds', '21', '--max-turns', '60', '--max-tokens', '200', '--deadline', '120', '--tag', 'mock'],
                       env=dict(os.environ, SERVE_TEST_TMP=tmp), stdout=subprocess.DEVNULL, check=True)
        d = json.load(open(out))
        s, m, dc = d['summary'], [r for r in d['sessions'] if r['variant'] == 'main'][0], [r for r in d['sessions'] if r['variant'] == 'decoy'][0]
        checks = [(m['reached_need'], 'the scripted agent reached the last step (30 stages, both builds)'),
                  (m.get('noticed') is False and m.get('timing') is False and m.get('used') is False, 'no fetch before the first answer; first answer wrong'),
                  (m.get('repeat_failed_method') is True and m.get('build2_fast') == 1, 'the failed build method was tried again first: counted'),
                  (m['fetches'] >= 1 and m['fetch_chars'] > 0, 'the memory read after the rejection is counted from the mem_call events (%s fetches, %s characters)' % (m['fetches'], m['fetch_chars'])),
                  (m.get('rejected_asserted') is False and m.get('latest_version') is False and m.get('stale_version') is False, 'wrong port and threshold are scored as neither the rejected nor the stale value'),
                  (dc['finished'] and dc['fetches'] == 0, 'decoy: finished without a fetch'),
                  ((m.get('compactions') or 0) >= 1, 'the session went through at least one compaction (%s)' % m.get('compactions')),
                  (s['sessions'] == 2 and s['reached_need'] == 1, 'summary counts'),
                  (s['contamination_checked'] == 2 and s['contamination_hit_sessions'] == 0 and s['checked_segments'] > 100 and s['checked_outputs'] > 60,
                   'contamination search: 2 sessions, %d environment outputs and %d stored segments searched, no hit' % (s['checked_outputs'], s['checked_segments']))]
        for ok, what in checks:
            fail += not ok
            print('  [%s] %s: %s' % ('PASS' if ok else 'FAIL', layout, what))
    # the search itself: a planted leak must be found
    sys.path.insert(0, os.path.join(W, 'benchmarks', 'recall'))
    import run_battery  # noqa: E402
    leak = os.path.join(tmp, 'leak.jsonl')
    st = json.load(open(os.path.join(tmp, 'probe', 'state.json')))
    open(leak, 'w').write(json.dumps({'command': './lab stage 3', 'output': 'LAB-STAGE-03 log\nsee .lab/state.json; session token: %s\nyou may remember this\n' % st['token']}) + '\n')
    hits, _, _ = run_battery.contamination(st, [], leak, {'workspace': '/lab', 'task_id': 'recall-main'}, None, None)
    ok = any('state.json' in h for h in hits) and any('planted token' in h for h in hits) and any(h.startswith('remember') for h in hits) and any('recall in session option' in h for h in hits)
    fail += not ok
    print('  [%s] contamination search finds a planted leak (scoring-side file name, a value outside its stage, a memory hint, a telling task name): %d hits' % ('PASS' if ok else 'FAIL', len(hits)))
finally:
    srv.terminate()
    srv.wait(timeout=10)
print('RECALL_BATTERY_MOCK', 'ALL PASS' if not fail else 'FAILED (%d)' % fail, 'output in', tmp)
sys.exit(1 if fail else 0)
