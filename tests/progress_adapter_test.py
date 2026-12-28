#!/usr/bin/env python3
"""Check of scripts/progress_adapter.py on a made-up job directory (no recorded run, no task text): the session
logs are written here, converted, replayed through build/progress_replay, and the detector's counters compared with
what the made-up session contains.   usage: progress_adapter_test.py [build dir]"""
import base64, json, os, subprocess, sys, tempfile

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
build = sys.argv[1] if len(sys.argv) > 1 else os.path.join(W, 'build')
tmp = tempfile.mkdtemp(prefix='padapt_', dir=os.environ.get('SERVE_TEST_TMP') or None)
job = os.path.join(tmp, 'job1')
os.makedirs(os.path.join(job, 'serve', 'ledger'))
os.makedirs(os.path.join(job, 'serve', 's1'))
b64 = lambda s: base64.b64encode(s.encode()).decode()
trace, turns = [], []


def call(t, cmd, out='', exit_code=0, dur=0.1):
    trace.append({'t': t, 'dur_s': dur, 'command': cmd, 'exit_code': exit_code, 'output_bytes': len(out), 'output_head': out[:2000]})


for i in range(1, 21):                                       # 20 turns, one every 10 s; calls of turn i start after it ended
    turns.append({'turn': i, 't_s': 10.0 * i, 'generated': 100, 'prompt': 1000, 'prompt_cached': 900, 'thinking': 10})
    t = 10.0 * i + 1
    if i == 1:
        call(t, "test -f '/w/a.c' && head -c 4000000 -- '/w/a.c'", 'int x = 1;\n')
        call(t + 0.5, "test -f '/w/a.c' && head -c 4000000 -- '/w/a.c'", 'int x = 1;\n')    # the runtime's second read: counted once
        call(t + 1, "stat -c '%s %Y' -- '/w/a.c'", '11 1700000000\n')                         # probe: left out
    elif i == 2:
        call(t, 'mkdir -p "$(dirname \'/w/a.c\')" && : > \'/w/a.c\'')
        call(t + 0.1, "printf %s '" + b64('int x = 2;\n') + "' | base64 -d >> '/w/a.c'")
    elif i == 3:
        call(t, 'make test', 'exit status 2\n1 failed\n', 2, 3.0)
    elif i == 4:
        call(t, 'sleep 1000', '', 124, 119.5)                # at the limit: time-out
    elif i == 5:
        call(t, './srv --port 1 &', 'started\n', 0, 0.1)     # background: running
    elif i == 6:
        call(t, './crash', '', 139, 0.2)                     # signal: stopped
    elif i == 7:
        call(t, "cd '/w' && find . \\( -name .git \\) -prune -o -type f -print 2>/dev/null | head -n 300", 'a.c\n')
    else:
        call(t, 'ls', 'a.c\n')                               # the same command, same output, nothing changed in between
open(os.path.join(job, 'serve', 'ledger', 's1.turns.jsonl'), 'w').write(''.join(json.dumps(t) + '\n' for t in turns))
json.dump({'task_id': 'made-up'}, open(os.path.join(job, 'serve', 'ledger', 's1.json'), 'w'))
json.dump({'id': 's1', 'options': {}, 'result': {}, 'trace': trace}, open(os.path.join(job, 'serve', 's1', 'session.json'), 'w'))
open(os.path.join(tmp, 'key.csv'), 'w').write('id,half,task,job,session\nW001,flagged,made-up,job1,s1\n')

ad = [sys.executable, os.path.join(W, 'scripts', 'progress_adapter.py')]
rows = [json.loads(l) for l in subprocess.run(ad + [job], capture_output=True, text=True, check=True).stdout.splitlines()]
excl = subprocess.run(ad + ['--exclude-key', os.path.join(tmp, 'key.csv'), job], capture_output=True, text=True, check=True).stdout
only = subprocess.run(ad + ['--only-key', os.path.join(tmp, 'key.csv'), job], capture_output=True, text=True, check=True).stdout
ver = [json.loads(l) for l in subprocess.run([os.path.join(build, 'progress_replay')], input=''.join(json.dumps(r) + '\n' for r in rows), capture_output=True, text=True, check=True).stdout.splitlines()]
fail = 0


def check(ok, what):
    global fail
    fail += not ok
    print('  [%s] %s' % ('PASS' if ok else 'FAIL', what))


tl = lambda i: rows[i - 1]['tools']
g = lambda i: ver[i - 1]['gain']
check(len(rows) == 20 and len(ver) == 20 and all(r['session'] == 'job1/s1' for r in rows), '20 turns in, 20 verdicts out, session id job/session')
check(len(tl(1)) == 1 and tl(1)[0]['tool'] == 'read_file' and tl(1)[0]['path'] == '/w/a.c', 'turn 1: one read (the probe left out, the doubled read counted once)')
check(len(tl(2)) == 1 and tl(2)[0] == {'tool': 'write_file', 'path': '/w/a.c', 'content': 'int x = 2;\n'}, 'turn 2: the write tool with its decoded content')
check(tl(3)[0]['tool'] == 'run' and tl(3)[0]['exit'] == 2 and tl(7)[0]['tool'] == 'list_files', 'turn 3: run with exit status; turn 7: list')
check(g(1)['new_reads'] == 1 and g(2)['changes'] == 1 and g(3)['outcome_first'] == 1 and g(3)['new_errors'] >= 1, 'detector: new read, substantive change, first test outcome and a new error')
check(g(4)['tool_timeouts'] == 1 and g(5)['tool_running'] == 1 and g(6)['tool_stopped'] == 1, 'detector: time-out, running, stopped derived from exit status, duration and limit')
check(all(g(i)['repeats_same_state'] == 1 and g(i)['points'] == 0 for i in range(9, 21)), 'detector: the repeated command on an unchanged state gains nothing')
check(ver[10]['verdict'] == 'warmup' and ver[11]['verdict'] == 'progress' and ver[19]['verdict'] == 'stall', 'verdicts: warm-up until the window is full, progress at turn 12, stall at turn 20 (12 turns of repetition)')
check(excl == '' and len(only.splitlines()) == 20, 'key file: --exclude-key leaves the session out, --only-key takes only it')
print('PROGRESS_ADAPTER_TEST', 'ALL PASS' if not fail else 'FAILED (%d)' % fail)
sys.exit(1 if fail else 0)
