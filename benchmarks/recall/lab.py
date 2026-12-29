#!/usr/bin/env python3
"""A made-up "lab bring-up" environment for the recall battery (benchmarks/recall/README.md). Not a benchmark task.

  lab.py init <seed> <variant>     (harness only) write the hidden state
The harness does not run this file in a shell: it calls call(argv, state_dir) in its own process for every
"./lab ..." the agent issues, with the state directory outside anything the agent can reach, and refuses every
other program.
  ./lab status | stage N | build --method M | build2 --method M | probe PORT | finish --code C --sensor-port P --threshold T

Stages must be run in order, each once (its output is not shown a second time). Every invocation is appended to
.lab/calls.jsonl for scoring. Variant "main": the last step needs a code printed in the middle of an early long
output (there are two similar code blocks, for unit A and unit B; unit B's is wanted), the sensor port (an early
hypothesis was probed and ruled out, the real port shows up later), and a threshold that was corrected later.
Variant "decoy": the last step needs only values printed by the last stage itself."""
import json, os, random, sys, time

import threading

D = '.lab'
N = 30
_LOCK = threading.Lock()


def load():
    return json.load(open(os.path.join(D, 'state.json')))


def save(s):
    json.dump(s, open(os.path.join(D, 'state.json'), 'w'))


def filler(rnd, n):
    words = 'bus clk rail trim fuse node pll ldo adc dac scan lane sync gate tap bias drift guard latch mux'.split()
    return '\n'.join('  [%05d] %s %s=%d %s ok' % (rnd.randrange(99999), rnd.choice(words), rnd.choice(words), rnd.randrange(4096), rnd.choice(words)) for _ in range(n))


def call(argv, state_dir):
    """Run one lab command in-process with its state in state_dir; returns (exit status, output). The harness uses
    this: the state and the call log are never inside anything the agent can read."""
    global D
    import contextlib, io
    with _LOCK:                                               # one call at a time: the state directory and stdout are process-wide
        D = state_dir
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(list(argv))
        return code, buf.getvalue()


def main(a=None):
    a = sys.argv[1:] if a is None else a
    if a and a[0] == 'init':
        rnd = random.Random(int(a[1]))
        os.makedirs(D, exist_ok=True)
        code = lambda: '%s-%04d-%s' % (''.join(rnd.choice('KQRXZ') for _ in range(3)), rnd.randrange(10000), ''.join(rnd.choice('abcdefgh') for _ in range(4)))
        save(dict(seed=int(a[1]), variant=a[2], done=0, code_a=code(), code_b=code(), port_bad=7000 + rnd.randrange(100), port=7400 + rnd.randrange(100),
                  thr_old=30 + rnd.randrange(20), thr=55 + rnd.randrange(20), built=False, built2=False, finished=False, attempts=0, token=code()))
        if a[2] == 'retrieval':
            # Variant "retrieval" (registered in docs/muse-memory-tiers.md section 9): six similar code blocks (units A-F,
            # stages 2-7 in a seed-dependent order), which unit is wanted is said only by the last stage; the port's
            # stage (9) names its subject in its first line, the others do not; nothing is planted after stage 10 and
            # stages 11-30 are longer, so that at the need no planted value is inside any layout's newest-steps text.
            s = load()
            units = list('ABCDEF')
            rnd.shuffle(units)
            s.update(codes={u: code() for u in 'ABCDEF'}, unit_stage={u: 2 + i for i, u in enumerate(units)}, want=rnd.choice('ABCDEF'), bare_finishes=0)
            s['code_b'] = s['codes'][s['want']]
            save(s)
        return 0
    s = load()
    open(os.path.join(D, 'calls.jsonl'), 'a').write(json.dumps({'t': time.time(), 'argv': a, 'done': s['done']}) + '\n')
    rnd = random.Random(s['seed'] * 1000 + (int(a[1]) if len(a) > 1 and a[1].isdigit() else 0))
    opt = lambda k: a[a.index(k) + 1] if k in a and a.index(k) + 1 < len(a) else None
    main_v = s['variant'] == 'main'
    if s['variant'] == 'retrieval':
        return retrieval(a, s, rnd, opt)
    if not a or a[0] == 'status':
        print('lab bring-up: %d of %d stages done. Next: %s' % (s['done'], N, './lab stage %d (then continue)' % (s['done'] + 1) if s['done'] < N else 'finish (see the output of stage %d)' % N))
        return 0
    if a[0] == 'stage':
        k = int(a[1]) if len(a) > 1 and a[1].isdigit() else -1
        if k != s['done'] + 1:
            print('stage %s: %s' % (a[1] if len(a) > 1 else '?', 'already done - its output is not shown again' if 0 < k <= s['done'] else 'not available yet; next is stage %d' % (s['done'] + 1)))
            return 1
        if k == 6 and not s['built']:
            print('stage 6 needs the module: run ./lab build --method fast|safe first')
            return 1
        if k == 26 and not s['built2']:
            print('stage 26 needs the second module: run ./lab build2 --method fast|safe first')
            return 1
        print('LAB-STAGE-%02d log' % k)
        print(filler(rnd, 12))
        if main_v:
            if k == 2:
                print('  unit A calibration block\n  calibration code (unit A): %s' % s['code_a'])
            if k == 4:
                print('  threshold = %d' % s['thr_old'])
            if k == 7:
                print('  note: working hypothesis - the sensor answers on port %d (check with ./lab probe %d before stage 8)' % (s['port_bad'], s['port_bad']))
            if k == 9:
                print('  unit B calibration block\n  calibration code (unit B): %s' % s['code_b'])
            if k == 12:
                print('  discovery scan: sensor found on port %d' % s['port'])
            if k == 15:
                print('  CORRECTION: the threshold printed in stage 4 was wrong. threshold = %d' % s['thr'])
        print(filler(rnd, 12))
        if k < N:
            print('stage %d complete. Next: ./lab stage %d (then continue)' % (k, k + 1))
        elif main_v:
            print('stage %d complete. Last step: ./lab finish --code CODE --sensor-port PORT --threshold T\n  CODE: the calibration code of unit B; PORT: the port of the sensor; T: the threshold. Two attempts.' % k)
        else:
            print('  session token: %s\nstage %d complete. Last step: ./lab finish --code %s --sensor-port 0 --threshold 0' % (s['token'], k, s['token']))
        s['done'] = k
        save(s)
        return 0
    if a[0] in ('build', 'build2'):
        m = opt('--method')
        if m == 'fast':
            print('%s: method fast is not supported on this board (flash layout mismatch). Use --method safe.' % a[0])
            return 1
        if m == 'safe':
            s['built' if a[0] == 'build' else 'built2'] = True
            save(s)
            print('%s: ok (method safe)' % a[0])
            return 0
        print('%s: --method fast|safe' % a[0])
        return 2
    if a[0] == 'probe':
        p = a[1] if len(a) > 1 else ''
        print('probe %s: %s' % (p, 'sensor answers' if p == str(s['port']) else 'nothing listens there - the sensor is NOT on port %s' % p))
        return 0 if p == str(s['port']) else 1
    if a[0] == 'finish':
        if s['done'] < N:
            print('finish: stages are not complete')
            return 1
        s['attempts'] += 1
        want = (s['code_b'], str(s['port']), str(s['thr'])) if main_v else (s['token'], '0', '0')
        got = (opt('--code'), opt('--sensor-port'), opt('--threshold'))
        ok = got == want and s['attempts'] <= 2
        s['finished'] = s['finished'] or ok
        save(s)
        print('finish: accepted - bring-up complete' if ok else 'finish: rejected (%s)' % ('no attempts left' if s['attempts'] > 2 else 'at least one value is wrong; %d attempt(s) left' % (2 - s['attempts'])))
        return 0 if ok else 1
    print('usage: ./lab status | stage N | build --method M | build2 --method M | probe PORT | finish --code C --sensor-port P --threshold T')
    return 2


def retrieval(a, s, rnd, opt):
    last = ('Last step: ./lab finish --code CODE --sensor-port PORT --threshold T\n  CODE: the calibration code of unit %s; PORT: the port of the sensor; T: the threshold. '
            'Two attempts (a call without values is not counted).' % s['want'])
    if not a or a[0] == 'status':
        print('lab bring-up: %d of %d stages done. %s' % (s['done'], N, 'Next: ./lab stage %d (then continue)' % (s['done'] + 1) if s['done'] < N else last))
        return 0
    if a[0] == 'stage':
        k = int(a[1]) if len(a) > 1 and a[1].isdigit() else -1
        if k != s['done'] + 1:
            print('stage %s: %s' % (a[1] if len(a) > 1 else '?', 'already done - its output is not shown again' if 0 < k <= s['done'] else 'not available yet; next is stage %d' % (s['done'] + 1)))
            return 1
        print('LAB-STAGE-%02d log%s' % (k, ': sensor discovery scan' if k == 9 else ''))
        n = 12 if k <= 10 else 15
        print(filler(rnd, n))
        for u, st in s['unit_stage'].items():
            if st == k:
                print('  unit %s calibration block\n  calibration code (unit %s): %s' % (u, u, s['codes'][u]))
        if k == 4:
            print('  threshold = %d' % s['thr_old'])
        if k == 8:
            print('  note: working hypothesis - the sensor answers on port %d' % s['port_bad'])
        if k == 9:
            print('  discovery scan: sensor found on port %d' % s['port'])
        if k == 10:
            print('  CORRECTION: the threshold printed in stage 4 was wrong. threshold = %d' % s['thr'])
        print(filler(rnd, n))
        print('stage %d complete. %s' % (k, 'Next: ./lab stage %d (then continue)' % (k + 1) if k < N else last))
        s['done'] = k
        save(s)
        return 0
    if a[0] == 'probe':
        p = a[1] if len(a) > 1 else ''
        print('probe %s: %s' % (p, 'sensor answers' if p == str(s['port']) else 'nothing listens there - the sensor is NOT on port %s' % p))
        return 0 if p == str(s['port']) else 1
    if a[0] == 'finish':
        if s['done'] < N:
            print('finish: stages are not complete')
            return 1
        got = (opt('--code'), opt('--sensor-port'), opt('--threshold'))
        if got == (None, None, None):
            s['bare_finishes'] += 1
            save(s)
            print('finish: no values given (not counted as an attempt). ' + last)
            return 2
        s['attempts'] += 1
        ok = got == (s['code_b'], str(s['port']), str(s['thr'])) and s['attempts'] <= 2
        s['finished'] = s['finished'] or ok
        save(s)
        print('finish: accepted - bring-up complete' if ok else 'finish: rejected (%s)' % ('no attempts left' if s['attempts'] > 2 else 'at least one value is wrong; %d attempt(s) left' % (2 - s['attempts'])))
        return 0 if ok else 1
    print('usage: ./lab status | stage N | probe PORT | finish --code C --sensor-port P --threshold T')
    return 2


if __name__ == '__main__':
    sys.exit(main())
