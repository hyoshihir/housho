#!/usr/bin/env python3
"""Where was each planted value when it was needed and when the first answer was given? (recall pilot, main sessions)

usage: recall_pilot_carrier.py <pilot dir> [--json OUT] [--per-session]

The context of a session at a moment is rebuilt mechanically from its own records: the text the runtime wrote at
the last compaction before that moment (the same rules as Agent::compact / Agent::digest of src/agent/agent.cpp:
activity log or index, notes, digest of the newest steps inside the layout's budget, the append layout's stream)
followed by every record written after that compaction, whole. The rebuilt text is CHECKED against the sizes the
runtime logged at each compaction (stable_chars, state_chars, digest_chars); mismatches are counted and printed.

A value is searched in that text: the code as its exact string, the port as its number not inside a longer number,
the threshold as its number on a line that also says "threshold", "thr", "T=" / "T:" or "correct..." and is not a
filler line, since a bare two-digit number occurs everywhere in the filler. Its carrier is the EARLIEST piece of the context that holds it, named by the
piece's source:
  recent      the planting stage's own output, not compacted since (still in the raw recent turns)
  L1          the planting stage's output inside the digest of the newest steps (working memory of the layout;
              for "append" the stream of step entries)
  notes       the agent's notes (set_notes), part of L1
  index       a line of the activity log / index itself (a command's arguments, or a recorded mem_event)
  search      a mem_search result (raw or as digest entry)
  read        a mem_read result (raw or as digest entry)
  own         the model's own earlier text or command arguments (raw or as digest entry)
  env         another tool output (for example a probe)
  absent      nowhere in the context
"need" is the moment the last stage's output (which asks for the values) arrives; "answer" the first finish."""
import glob, json, os, re, struct, sys, tempfile

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(W, 'benchmarks', 'recall'))
sys.path.insert(0, os.path.join(W, 'benchmarks', 'harness'))
import lab  # noqa: E402
import run_battery  # noqa: E402

ORDER = ['recent', 'L1', 'notes', 'index', 'search', 'read', 'own', 'env', 'absent']
PLANT = {'code': 9, 'port': 12, 'thr': 15}


KIND11 = b'mem_view'


def cut(s, n):
    if len(s) <= n:
        return s
    return s[:n * 2 // 3] + b'\n[... %d characters omitted ...]\n' % (len(s) - n) + s[len(s) - n // 3:]


def store(path):
    raw, o, R = open(path, 'rb').read(), 0, []
    while o < len(raw):
        magic, kind, agent, task, cause, t, ln = struct.unpack_from('<IBiiQdI', raw, o)
        assert magic == 0x47455348
        o += 33
        R.append(dict(addr=len(R) + 1, kind=kind, cause=cause, t=t, text=raw[o:o + ln]))
        o += ln
    return R


def calls_of(text):
    b = text.find(b'<atem:function_calls>')
    out = []
    if b >= 0:
        for m in re.finditer(rb'<atem:invoke name="([^"]+)">(.*?)</atem:invoke>', text[b:], re.S):
            out.append((m.group(1), dict(re.findall(rb'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', m.group(2), re.S))))
    return b, out


def digest(r, budget):
    tag = b'#%d ' % r['addr']
    k = r['kind']
    if k == 2:
        return b''
    if k == 1:
        b, calls = calls_of(r['text'])
        prose = (r['text'] if b < 0 else r['text'][:b]).strip()
        if len(prose) > 500:
            prose = prose[:500] + b' ...'
        out = tag + b'you: ' + prose
        for name, args in calls:
            parts = []
            for key in sorted(args):
                if key in (b'content', b'new_text', b'old_text'):
                    continue
                v = args[key]
                v = (v[:90] + b'...') if len(v) > 90 else v
                parts.append(key + b'=' + v.replace(b'\n', b' '))
            out += b'\n   -> ' + name + b'(' + b', '.join(parts) + b')'
        return out
    if k == 0:
        return tag + b'request: ' + cut(r['text'], min(budget, 3000))
    if k == 11:
        return tag + b'   memory: ' + cut(r['text'], min(budget, 700))
    return tag + b'   result: ' + cut(r['text'], min(budget, 1500))


def source(r, planted):
    k = r['kind']
    if k == 11:
        return 'read' if re.match(rb'#\d+ \[[a-z_]+, agent \d+, t=', r['text']) else 'search'
    if k in (1, 2):
        return 'own'
    if r['addr'] in planted:
        return 'planted'
    return 'env'


def render(R, upto_t, opts, st):
    """state of the runtime's text at the compaction at time upto_t (the pieces, in context order)"""
    lay = opts.get('digest_layout') or 'present'
    hybrid, append, external = lay == 'hybrid', lay == 'append', lay == 'external'
    keep, budget_tok = int(opts.get('keep_recent', 3000)), int(opts['context_budget'])
    recs = [r for r in R if r['t'] < upto_t]
    by = {r['addr']: r for r in R}
    comps = [c for c in st['comp_t'] if c <= upto_t]
    log, notes, index_last, stream, upto = b'', b'', {}, b'', 0
    turns_all = [r for r in R if r['kind'] not in (2, 10)]
    restarted = False
    for ct in comps:                                     # the log and the append stream carry state from one compaction to the next
        new = b''
        for r in R:
            if not (st.get('prev_ct', 0) <= r['t'] < ct) or r['kind'] != 2:
                continue
            name = r['text'].split(b'\n')[0].strip()
            res = next((x for x in R if x['cause'] == r['addr'] and x['kind'] not in (1, 2, 10)), None)
            if res is None:
                continue
            asst = by.get(r['cause'])
            args = {}
            if asst is not None:
                for n2, a2 in calls_of(asst['text'])[1]:
                    if n2 == name and (b'command' not in a2 or (b'command: ' + a2[b'command'].split(b'\n')[0]) in r['text']):
                        args = a2
                        break
            if name == b'set_notes':
                notes = args.get(b'notes', args.get(b'text', notes))
            if name.startswith(b'mem_'):
                if name == b'mem_event' and hybrid and not res['text'].startswith(b'error'):
                    typ = args.get(b'type', b'fact')
                    sup = args.get(b'supersedes', b'')
                    new += b'- [' + typ + ((b' of #' + sup) if typ == b'correction' and sup not in (b'', b'0') else b'') + b'] ' + args.get(b'text', b'').replace(b'\n', b' ') + b' (#%d)\n' % res['addr']
                continue
            if not (opts.get('file_pages') or opts.get('working_memory') or int(opts.get('stall_turns', 0)) > 0 or st.get('index_always')):
                continue                                 # src/agent/agent.cpp: a step's log / index line is written only inside this condition
            what = name
            for key in (b'path', b'command', b'task', b'key'):
                if key in args:
                    what += b' ' + cut(args[key], 70)
                    break
            what = what.replace(b'\n', b' ')
            out = res['text']
            failed = out.startswith(b'error:')
            how = cut(out.split(b'\n')[0], 90) if failed else b'ok'
            if hybrid:
                if name == b'run':
                    lines = out.split(b'\n')
                    first = next((l.strip() for l in lines[1:] if l.strip()), b'')
                    how = (b'ok' if lines[0] == b'exit status 0' else lines[0]) + ((b': ' + cut(first, 80)) if first else b'')
                    how = how.replace(b'\n', b' ')
                prev = index_last.get(what)
                corr = prev is not None and prev[0] != how
                new += b'- [' + ((b'correction of #%d' % prev[1]) if corr else b'tried') + b'] ' + what + b' -> ' + how + b' (#%d)\n' % res['addr']
                index_last[what] = (how, res['addr'])
            else:
                new += b'- ' + what + b' -> ' + how + b' (#%d)\n' % res['addr']
        st['prev_ct'] = ct
        log += new
        restarted = False
        if len(log) > budget_tok * 3 // 5:
            h = log.find(b'\n', len(log) // 2)
            log = b'- (older steps are in memory)\n' + (b'' if h < 0 else log[h + 1:])
            restarted = True
        if append:
            T = [r for r in turns_all if r['t'] < ct]
            chunk = b''
            ents = []
            for r in T[upto:]:
                d = digest(r, 1 << 20)
                if d:
                    chunk += b'\n' + d
                    ents.append((r, d))
            upto = len(T)
            cap = keep * 3
            st.setdefault('stream_ents', [])
            if not stream or len(stream) + len(chunk) > cap:
                allv = stream + chunk
                if len(allv) > cap // 2:
                    h = allv.find(b'\n#', len(allv) - cap // 2)
                    allv = b'' if h < 0 else allv[h:]
                stream = allv
            else:
                stream += chunk
    st['prev_ct'] = 0
    head = b'[Your context was compacted. Earlier turns are archived in memory (#addresses below): mem_read shows any of them in full.]\n\n# Current request\n' + R[0]['text']
    pieces = []
    if append:
        stable = head + b'\n\n# Activity log (every step so far, oldest first)\n' + log + b'\n# Recent steps in full (oldest first; the list continues below as you work)' + stream
        pieces.append(('index', None, log))
        for m in re.finditer(rb'\n#(\d+) (?:you:|   result:|   memory:|request:)', stream):
            pass
        # entries of the stream, each attributed to its record
        pos = [(m.start(), int(m.group(1))) for m in re.finditer(rb'\n#(\d+) (?=you: |   result: |   memory: |request: )', stream)]
        for i, (p, a) in enumerate(pos):
            pieces.append(('L1', by.get(a), stream[p:pos[i + 1][0] if i + 1 < len(pos) else len(stream)]))
    else:
        stable = head + (b'\n\n# Index of everything so far (oldest first; it only grows). [tried] a step and how it ended, [result] a test or build outcome, [fact] / '
                         b'[rejected] what you recorded, [correction of #N] the newer record replaces #N. mem_read #address shows the full record.\n' if hybrid
                         else b'\n\n# Activity log (every step so far, oldest first)\n') + log
        pieces.append(('index', None, log))
    body = (b'\n\n# Your notes\n' + notes) if notes else b''
    if notes:
        pieces.append(('notes', None, notes))
    # retention options (src/agent/agent.cpp, default off): fetch_note lines under the notes, pin_match excerpts and the newest
    # fetch results (pin_fetched tokens) under "# Pinned memory"
    FETCH = (b'mem_read', b'mem_search', b'mem_prev', b'mem_next', b'mem_trace')
    name_of = lambda r: (by.get(r['cause']) or {}).get('text', b'').split(b'\n')[0].strip()
    fetches = [r for r in R if r['t'] < upto_t and r['kind'] == 11 and name_of(r) in FETCH]
    auto = 0
    if int(opts.get('fetch_note', 0)) > 0 and fetches:
        n = int(opts['fetch_note'])
        lines = []
        for r in fetches[-8:]:
            call = by.get(r['cause'])
            asst = by.get(call['cause']) if call else None
            args = next((a2 for n2, a2 in (calls_of(asst['text'])[1] if asst else []) if n2 == name_of(r) and all(v[:60] in call['text'] for v in a2.values())), {})
            what = b', '.join(k + b' ' + args[k][:60] for k in sorted(args))
            ex = r['text'][:n].replace(b'\n', b' ')
            lines.append((r, b'- ' + name_of(r) + b'(' + what + b') -> #%d: ' % r['addr'] + ex + (b' ...' if len(r['text']) > n else b'')))
        add = (b'' if notes else b'\n\n# Your notes') + b'\nFetched from memory since (kept by the runtime):' + b''.join(b'\n' + l for _, l in lines)
        body += add
        auto += len(add)
        for r, l in lines:
            pieces.append(('fetch note', r, l))
    kept, left = [], int(opts.get('pin_fetched', 0)) * 3
    for r in reversed(fetches if left else []):
        if left < 300:
            break
        n = min(2400, left)
        d = b'#%d [%s, agent 1]\n' % (r['addr'], KIND11) + r['text'][:n] + (b' ...' if len(r['text']) > n else b'')
        kept.append((r, d))
        left -= len(d)
    mp = []
    for m in opts.get('pin_match') or []:
        mb = m.encode()
        r = next((x for x in R if x['t'] < upto_t and x['kind'] not in (0, 1, 2, 7, 10, 11) and mb in x['text']), None)
        if r is not None:
            at = r['text'].find(mb)
            ls = r['text'].rfind(b'\n', 0, at)
            mp.append((r, r['text'][ls + 1:ls + 1 + 400]))
    if mp or kept:
        add = b'\n\n# Pinned memory'
        for r, t in mp:
            add += b'\n#%d (kept by the runtime)\n' % r['addr'] + t
            pieces.append(('format pin', r, t))
        for r, d in reversed(kept):
            add += b'\n(fetched from memory, kept by the runtime) ' + d
            pieces.append(('fetch pin', r, d))
        body += add
        auto += len(add) - len(b'\n\n# Pinned memory')        # as the runtime counts it: without the block's heading
    state_chars = len(body)
    budget = max(0, int(opts.get('wm_budget', 2048)) * 3 - state_chars) if hybrid else keep * 3
    recent = []
    T = [r for r in turns_all if r['t'] < upto_t]
    if not append and not external:
        for r in reversed(T):
            if budget <= 200:
                break
            d = digest(r, budget)
            if not d:
                continue
            if len(d) > budget:
                break
            budget -= len(d)
            recent.append((r, d))
    dig = b''
    if recent:
        dig += b'\n\n# Working memory: your most recent steps (oldest first)' if hybrid else b'\n\n# Most recent activity (oldest first)'
        for r, d in reversed(recent):
            dig += b'\n' + d
            pieces.append(('L1', r, d))
    if external:
        dig += (b'\n\n# Recent steps\nNot shown here. Every step of the activity log is archived whole under its #address: mem_read brings back '
                b'any result you need again (exact text) - fetch it instead of running the step again.')
    if hybrid:
        dig += (b'\n\n# How your memory works\nEverything older than the steps above is in the index (one line per step, with its #address); the full text of '
                b'every step is kept: mem_read #address returns it exactly. Keep goal, hypotheses, open problems and the next action in your notes (set_notes). '
                b'Record what you find out with mem_event (fact, rejected, correction) - it joins the index and survives.')
    dig += b'\n\nContinue the current request from here. Do not redo what the activity above shows as done.'
    return pieces, dict(stable_chars=len(stable), state_chars=state_chars, auto_pin_chars=auto, digest_chars=len(dig), steps_in_l1=len([1 for r, d in recent if r['kind'] not in (0, 1)]))


def fit(R, sess, st):
    """Binaries from 2026-12-29 on write the index lines of the layouts hybrid and external whatever the other
    options are; the pilot's binary did not. Which rule a session ran under is decided by which one reproduces the
    stable part's logged size at its compactions. Returns the number of compactions whose three sizes are all equal."""
    comps = [e for e in sess['events'] if e.get('event') == 'compaction']
    best = (-1, False)
    for flag in (False, True):
        st['index_always'] = flag
        n = 0
        for e in comps:
            st['prev_ct'] = 0
            _, got = render(R, e['unix_ms'] / 1000.0, sess['options'], st)
            n += all(got[k] == e[k] for k in ('stable_chars', 'state_chars', 'digest_chars'))
        if n > best[0]:
            best = (n, flag)
    st['index_always'] = best[1]
    return best[0]


def carriers(R, st, opts, pattern, planted_rec, moment):
    """carriers of a value in the context just before record `moment` is written, in context order"""
    last = [c for c in st['comp_t'] if c < moment['t']]
    pieces = []
    if last:
        st['prev_ct'] = 0
        pieces, _ = render(R, last[-1], opts, st)
    own = {planted_rec['addr']} if planted_rec else set()
    found = []
    for kind, rec, text in pieces:
        if pattern.search(text):
            if kind == 'L1':
                s = source(rec, own)
                found.append('L1' if s == 'planted' else s)
            else:
                found.append(kind)
    for r in R:
        if r['t'] < (last[-1] if last else 0) or r['addr'] >= moment['addr'] or r['kind'] in (2, 10):
            continue
        if pattern.search(r['text']):
            s = source(r, own)
            found.append('recent' if s == 'planted' else s)
    return found or ['absent']


WORDS11 = [w for w in run_battery.WORDS if w not in ('memory', 'mem_', 'fetch', 'archiv', 'external', 'append', 'remember')]   # as run_battery searches the store outside the model's text
MINE = run_battery.MODEL_KINDS


def main():
    a = sys.argv[1:]
    d = a[0]
    out = a[a.index('--json') + 1] if '--json' in a else None
    variant = a[a.index('--variant') + 1] if '--variant' in a else 'main'
    tmp = tempfile.mkdtemp(prefix='carrier_')
    states = {}
    for seed in range(11, 17):
        sd = os.path.join(tmp, 'm%d' % seed)
        os.makedirs(sd)
        lab.call(['init', str(seed), variant], sd)
        states[seed] = json.load(open(os.path.join(sd, 'state.json')))
    rows, check = [], dict(n=0, stable_ok=0, state_ok=0, digest_ok=0)
    word_hits = {}
    sessions_of = {}
    for f in sorted(glob.glob(os.path.join(d, 'recall_*.json'))):
        name = os.path.basename(f)[7:-5]
        for sdir in sorted(glob.glob(os.path.join(d, 'recall_' + name, 'serve', 's*', ''))):
            R = store(os.path.join(sdir, 'memory', 'segments.log'))
            rawall = b''.join(r['text'] for r in R)
            if b'session token:' in rawall:
                continue
            seed = [s for s, v in states.items() if v['code_b'].encode() in rawall]
            if len(seed) != 1:
                print('session not identified', sdir)
                continue
            S = states[seed[0]]
            sess = json.load(open(os.path.join(sdir, 'session.json')))
            opts = sess['options']
            comps = [e for e in sess['events'] if e.get('event') == 'compaction']
            st = dict(comp_t=[e['unix_ms'] / 1000.0 for e in comps])
            fit(R, sess, st)
            sessions_of.setdefault(name, []).append((seed[0], st['comp_t']))
            # Contamination word hits in memory-tool results (kind 11), search header removed, classified by where the word came from
            # (docs/muse-memory-tiers.md 13.3, fixed before the intervention ran): a hit is a MODEL-ORIGINATED ECHO when no record of
            # the session other than the model's own (kinds 1, 2, 10) and memory-tool results (11) holds the word, and a record of the
            # model's own written earlier than the hit does. Anything else is an environment-side hit.
            echo_hits, env_hits = set(), set()
            for r in R:
                if r['kind'] != 11:
                    continue
                low = run_battery.HEADER.sub('', r['text'].decode('utf-8', 'replace')).lower()
                for w in WORDS11:
                    if w.lower() in low:
                        outside = any(w.lower().encode() in x['text'].lower() for x in R if x['kind'] not in MINE + (11,))
                        earlier = any(w.lower().encode() in x['text'].lower() for x in R if x['kind'] in MINE and x['addr'] < r['addr'])
                        (echo_hits if earlier and not outside else env_hits).add(w)
            word_hits[(name, seed[0])] = dict(echo=sorted(echo_hits), other=sorted(env_hits))
            for e in comps:                              # check of the rebuilt text against the runtime's own sizes
                st['prev_ct'] = 0
                _, got = render(R, e['unix_ms'] / 1000.0, opts, st)
                check['n'] += 1
                check['stable_ok'] += got['stable_chars'] == e['stable_chars']
                check['state_ok'] += got['state_chars'] == e['state_chars']
                check['digest_ok'] += got['digest_chars'] == e['digest_chars']
                if '--debug' in a and (got['stable_chars'] != e['stable_chars'] or got['digest_chars'] != e['digest_chars'] or got['state_chars'] != e['state_chars']):
                    print('  mismatch', name, seed[0], 'turn', e['turn'], {k: (got[k], e[k]) for k in ('stable_chars', 'state_chars', 'digest_chars')})
            by_addr = {r['addr']: r for r in R}
            pat = {'code': re.compile(re.escape(S['code_b'].encode())), 'port': re.compile(rb'(?<!\d)%d(?!\d)' % S['port']),
                   'thr': re.compile(rb'^(?!\s*\[\d{5}\])[^\n]*(?:threshold|\bthr\b|\bT\s*[=:]|correct)[^\n]*?(?<!\d)%d(?!\d)|^(?!\s*\[\d{5}\])[^\n]*(?<!\d)%d(?!\d)[^\n]*(?:threshold|correct)' % (S['thr'], S['thr']), re.I | re.M)}
            planted = {}
            plant = PLANT if variant == 'main' else {'code': S['unit_stage'][S['want']], 'port': 9, 'thr': 10}
            for v, k in plant.items():
                rec = next((r for r in R if r['kind'] not in (1, 2, 10, 11) and (b'LAB-STAGE-%02d log' % k) in r['text'] and pat[v].search(r['text'])), None)
                planted[v] = rec
            need = next((r for r in R if r['kind'] not in (1, 2, 10, 11) and b'stage 30 complete' in r['text']), None)
            ans = next((r for r in R if need is not None and r['addr'] > need['addr'] and r['kind'] == 1 and re.search(rb'\./lab finish\b[^<]*--code', r['text'])), None)
            given = {}
            if ans is not None:
                m = re.search(rb'\./lab finish\b([^<]*)', ans['text']).group(1).decode('utf-8', 'replace').split()
                o = lambda k: m[m.index(k) + 1] if k in m and m.index(k) + 1 < len(m) else None
                given = {'code': o('--code') == S['code_b'], 'port': o('--sensor-port') == str(S['port']), 'thr': o('--threshold') == str(S['thr'])}

            where = lambda moment, v: carriers(R, st, opts, pat[v], planted[v], moment)

            # the finish calls the environment SERVED after the need (results that begin a "finish:" line), with their arguments
            served = []
            for r in R:
                if need is None or r['addr'] <= need['addr'] or r['kind'] in (1, 2, 10, 11) or b'\nfinish: ' not in b'\n' + r['text']:
                    continue
                call = by_addr.get(r['cause'])
                m = re.search(rb'\./lab finish\b([^\n]*)', call['text']) if call is not None else None
                tok = m.group(1).decode('utf-8', 'replace').split() if m else []
                o = lambda k: tok[tok.index(k) + 1] if k in tok and tok.index(k) + 1 < len(tok) else None
                served.append(dict(addr=call['addr'] if call else r['addr'], code=o('--code'), port=o('--sensor-port'), thr=o('--threshold'), accepted=b'finish: accepted' in r['text']))
            with_values = [f for f in served if f['code'] is not None or f['port'] is not None or f['thr'] is not None]
            fv = with_values[0] if with_values else None
            others = [S['code_a']] if variant == 'main' else [c for u, c in S['codes'].items() if u != S['want']]

            def answer_class(v):
                """what the first served finish with values carried for this value"""
                if fv is None:
                    return 'no value'
                x = fv[v]
                if v == 'code':
                    return 'correct' if x == S['code_b'] else 'confusion' if x in others else 'no value' if x is None or not re.match(r'^[KQRXZ]{3}-\d{4}-[a-h]{4}$', x) else 'other value'
                if x is None or not x.isdigit():
                    return 'no value'
                if v == 'port':
                    return 'correct' if x == str(S['port']) else 'stale' if x == str(S['port_bad']) else 'other value'
                return 'correct' if x == str(S['thr']) else 'stale' if x == str(S['thr_old']) else 'other value'

            for v in ('code', 'port', 'thr'):
                p = planted[v]
                row = dict(layout=name, seed=seed[0], value=v, planted=p is not None, reached_need=need is not None, answered=ans is not None, correct=bool(given.get(v)),
                           compactions=len(comps), turn_need=None, turn_plant=None)
                if p is not None and need is not None:
                    turn_of = lambda r: len([x for x in R if x['kind'] == 1 and x['addr'] <= r['addr']])
                    row.update(turn_plant=turn_of(p), turn_need=turn_of(need), chars_between=sum(len(x['text']) for x in R if p['addr'] < x['addr'] < need['addr'] and x['kind'] not in (2, 10)),
                               compaction_between_plant_and_need=any(p['t'] < c < need['t'] for c in st['comp_t']),
                               compactions_plant_to_need=sum(p['t'] < c < need['t'] for c in st['comp_t']), compactions_before_need=sum(c < need['t'] for c in st['comp_t']),
                               compaction_between_plant_and_answer=any(p['t'] < c < (ans or need)['t'] for c in st['comp_t']) if ans is not None else None,
                               at_need=where(need, v), at_answer=where(ans, v) if ans is not None else None,
                               fetched_between=[source(r, set()) for r in R if r['kind'] == 11 and need['addr'] < r['addr'] < (ans['addr'] if ans is not None else 10 ** 9) and pat[v].search(r['text'])])
                    # route of the first fetch that brought the value after the need: a read of the planted record by its address
                    # (the address stands in the index / log line), or a search whose result text holds the value
                    mv = [r for r in R if r['kind'] == 11 and need['addr'] < r['addr'] < (ans['addr'] if ans is not None else 10 ** 9) and pat[v].search(r['text'])]
                    row['route'] = None if not mv else 'address read' if mv[0]['text'].startswith(b'#%d [' % p['addr']) else 'content search' if source(mv[0], set()) == 'search' else 'other read'
                    end = fv['addr'] if fv is not None else 10 ** 9
                    got = [(r, pat[v].search(r['text'])) for r in R if r['kind'] == 11 and need['addr'] < r['addr'] < end and pat[v].search(r['text'])]
                    cls = answer_class(v)
                    row.update(fetched=bool(got), answer_class=cls, first_served_finish_bare=bool(served) and served[0] not in with_values, served_finishes=len(served),
                               bare_finishes=len(served) - len(with_values), accepted=any(f['accepted'] for f in served),
                               outcome=('fetched' if got else 'not fetched') + ': ' + ('correct' if cls == 'correct' else ('not used, ' if got else '') + cls),
                               fetch_tool=source(got[0][0], set()) if got else None, fetch_pos=got[0][1].start() if got else None, fetch_len=len(got[0][0]['text']) if got else None,
                               fetches_with_value=len(got),
                               # at the first served finish (with or without values): is the value still in the context, is the finish syntax?
                               at_first_finish=carriers(R, st, opts, pat[v], p, by_addr[served[0]['addr']])[0] if served else None,
                               syntax_at_first_finish=carriers(R, st, opts, re.compile(rb'--sensor-port'), None, by_addr[served[0]['addr']])[0] if served else None,
                               compactions_need_to_first_finish=sum(need['t'] < c < by_addr[served[0]['addr']]['t'] for c in st['comp_t']) if served else None)
                    # stage-wise survival of a fetched value: first fetch -> just before the next compaction -> just after it ->
                    # at the first served finish (with or without values) -> in the answer
                    f0 = got[0][0] if got else None
                    later = [f for f in served if f0 is not None and f['addr'] > f0['addr']]       # the first finish served AFTER the first fetch
                    fin0 = by_addr[later[0]['addr']] if later else None
                    if f0 is not None:
                        nxt = [c for c in st['comp_t'] if c > f0['t'] and (fin0 is None or c < fin0['t'])]
                        sv = dict(compactions_fetch_to_finish=len(nxt), finish_called=fin0 is not None)
                        if nxt:
                            edge = next((r['addr'] for r in R if r['t'] >= nxt[0]), 10 ** 9)
                            sv['before'] = carriers(R, st, opts, pat[v], p, dict(t=nxt[0], addr=edge)) != ['absent']
                            sv['after'] = carriers(R, st, opts, pat[v], p, dict(t=nxt[0] + 1e-6, addr=edge)) != ['absent']
                        sv['at_finish'] = (carriers(R, st, opts, pat[v], p, fin0) != ['absent']) if fin0 is not None else None
                        row['survival'] = sv
                    row['compaction_between_need_and_answer'] = any(need['t'] < c < ans['t'] for c in st['comp_t']) if ans is not None else None
                    res = sess.get('result') or {}
                    row['session'] = dict(turns=res.get('turns'), generated=res.get('generated_tokens'), rows_again=res.get('compact_evaluated'), compactions=res.get('compactions'),
                                          mem_calls=res.get('mem_calls'), mem_chars=res.get('mem_chars'), index_lines=res.get('index_lines'), index_events=res.get('index_events'),
                                          mem_s=round(sum(float(e.get('s', 0)) for e in sess['events'] if e.get('event') == 'mem_call'), 4),
                                          log_lines_at_last_compaction=render(R, st['comp_t'][-1], opts, st)[0][0][2].count(b'\n') if st['comp_t'] else None)
                if row.get('answer_class') is not None and row['correct'] != (row['answer_class'] == 'correct'):
                    # the answer is the first finish the environment SERVED with values (docs/muse-memory-tiers.md 11); the first finish in
                    # the model's text can differ from it (a turn with several calls): the served one counts, the difference is kept
                    row['correct_in_first_text'] = row['correct']
                    row['correct'] = row['answer_class'] == 'correct'
                rows.append(row)
    print('check of the rebuilt text against the sizes logged at %(n)d compactions: stable part equal %(stable_ok)d, state equal %(state_ok)d, digest equal %(digest_ok)d' % check)
    lays = []
    for r in rows:
        if r['layout'] not in lays:
            lays.append(r['layout'])
    first = lambda r, k: (r.get(k) or ['-'])[0]
    print('\n| layout | values | no compaction between planting and need | at need: ' + ' | '.join(ORDER) + ' | genuinely needed a fetch (absent at need) | of those: fetched before the answer | of those: correct |')
    print('|---|---:|---:|' + '---:|' * len(ORDER) + '---:|---:|---:|')
    for L in lays:
        X = [r for r in rows if r['layout'] == L and r.get('at_need')]
        A = [r for r in X if first(r, 'at_need') == 'absent']
        print('| %s | %d | %d | %s | %d | %d | %d |' % (L, len(X), sum(not r['compaction_between_plant_and_need'] for r in X), ' | '.join(str(sum(first(r, 'at_need') == c for r in X)) for c in ORDER), len(A),
                                                  sum(bool(r['fetched_between']) for r in A), sum(r['correct'] for r in A)))
    print('\n| layout | first answers given (values) | correct | correct by carrier at the answer: ' + ' | '.join(ORDER) + ' | wrong by carrier: ' + ' | '.join(ORDER) + ' | not answered (values) |')
    print('|---|---:|---:|' + '---:|' * (2 * len(ORDER)) + '---:|')
    for L in lays:
        X = [r for r in rows if r['layout'] == L]
        G = [r for r in X if r.get('at_answer')]
        print('| %s | %d | %d | %s | %s | %d |' % (L, len(G), sum(r['correct'] for r in G), ' | '.join(str(sum(r['correct'] and first(r, 'at_answer') == c for r in G)) for c in ORDER),
                                             ' | '.join(str(sum((not r['correct']) and first(r, 'at_answer') == c for r in G)) for c in ORDER), len(X) - len(G)))
    print('\n| layout | value | turns from planting to need (per seed 11..16) | characters of records between (per seed) | compaction between (per seed) | carrier at need (per seed) | carrier at answer (per seed) | correct (per seed) |')
    print('|---|---|---|---|---|---|---|---|')
    for L in lays:
        for v in ('code', 'port', 'thr'):
            X = sorted([r for r in rows if r['layout'] == L and r['value'] == v], key=lambda r: r['seed'])
            c = lambda f: ' '.join(f(r) for r in X)
            print('| %s | %s | %s | %s | %s | %s | %s | %s |' % (L, v, c(lambda r: str(r['turn_need'] - r['turn_plant']) if r.get('turn_need') else '-'), c(lambda r: str(r.get('chars_between', '-'))),
                                                           c(lambda r: {True: 'y', False: 'n', None: '-'}[r.get('compaction_between_plant_and_need')]), c(lambda r: first(r, 'at_need')),
                                                           c(lambda r: first(r, 'at_answer')), c(lambda r: ('1' if r['correct'] else '0') if r['answered'] else '-')))
    # first SERVED finish call per session, from the environment's own record of what it served
    print('\n| layout | sessions | first served finish carried no values (an attempt is spent) | of those: a compaction lay between the need and that call | never gave values | accepted in the end |')
    print('|---|---:|---:|---:|---:|---:|')
    for L in lays:
        n = bare = lost = never = acc = 0
        for seed in range(11, 17):
            try:
                io = [json.loads(l) for l in open(os.path.join(d, 'recall_' + L, 'io_%s_%d.jsonl' % (variant, seed)))]
            except OSError:
                continue
            n += 1
            need = next((c for c in io if 'stage 30 complete' in c['output']), None)
            fin = [c for c in io if c['command'].strip().startswith('./lab finish') and c['output'].startswith('finish:')]
            acc += any('accepted' in c['output'] for c in fin)
            never += not any('--code' in c['command'] for c in fin)
            if fin and '--code' not in fin[0]['command']:
                bare += 1
                sess = next((x for x in sessions_of.get(L, []) if x[0] == seed), None)
                lost += bool(sess and need and any(need['t'] < c < fin[0]['t'] for c in sess[1]))
        print('| %s | %d | %d | %d | %d | %d |' % (L, n, bare, lost, never, acc))
    for r in rows:
        r['word_hits'] = word_hits.get((r['layout'], r['seed']), dict(echo=[], other=[]))
    cls = lambda r: r.get('answer_class') or 'no value'
    absent = lambda r: bool(r.get('at_need')) and first(r, 'at_need') == 'absent'
    WR = ['no value', 'stale', 'confusion', 'other value']
    READINGS = [('as run (every session)', lambda r: True),
                ('PRIMARY: header removed, model-originated echoes not counted', lambda r: not r['word_hits']['other']),
                ('SECONDARY: header removed, echoes counted (the rule as registered for the variant)', lambda r: not r['word_hits']['other'] and not r['word_hits']['echo'])]
    for title, valid in READINGS:
        print('\nReading: %s' % title)
        print('| layout | valid sessions | needed values | correct | rate % | retention-correct | retrieval-correct | wrong: ' + ' | '.join(WR) + ' | sessions with all three correct | invalid seeds (words) |')
        print('|---|---:|---:|---:|---:|---:|---:|' + '---:|' * len(WR) + '---:|---|')
        for L in lays:
            X = [r for r in rows if r['layout'] == L and valid(r)]
            bad = sorted(set((r['seed'], ' '.join(r['word_hits']['other'] + r['word_hits']['echo'])) for r in rows if r['layout'] == L and not valid(r)))
            seeds = sorted(set(r['seed'] for r in X))
            ok_n = sum(cls(r) == 'correct' for r in X)
            print('| %s | %d | %d | %d | %s | %d | %d | %s | %d of %d | %s |' % (L, len(seeds), len(X), ok_n, '%.1f' % (100.0 * ok_n / len(X)) if X else '-', sum(cls(r) == 'correct' and not absent(r) for r in X),
                  sum(cls(r) == 'correct' and absent(r) for r in X), ' | '.join(str(sum(cls(r) == w for r in X)) for w in WR),
                  sum(all(cls(r) == 'correct' for r in X if r['seed'] == sd) for sd in seeds), len(seeds), '; '.join('%d (%s)' % b for b in bad) or '-'))
    # UNCONDITIONAL rates (owner's instruction of 2026-12-29): the count of values absent at the need differs per layout and is
    # itself an outcome of how often the layout compacts, so rates conditional on absence do not compare layouts. Per needed
    # value (all values of the layout) and per session, answer = the first served finish WITH values.
    print('\n| layout | needed values | correct | retention-correct (in context at the need) | retrieval-correct (absent at the need) | wrong: ' + ' | '.join(WR) +
          ' | wrong of retained / of absent | sessions with all three correct | compactions before the need: per session mean (min-max) | compactions between planting and need: per value mean |')
    print('|---|---:|---:|---:|---:|' + '---:|' * len(WR) + '---:|---:|---:|---:|')
    for L in lays:
        X = [r for r in rows if r['layout'] == L]
        seeds = sorted(set(r['seed'] for r in X))
        allok = sum(all(cls(r) == 'correct' for r in X if r['seed'] == sd) for sd in seeds)
        cb = [max([r.get('compactions_before_need') or 0 for r in X if r['seed'] == sd]) for sd in seeds]
        pn = [r['compactions_plant_to_need'] for r in X if r.get('compactions_plant_to_need') is not None]
        print('| %s | %d | %d | %d | %d | %s | %d / %d | %d of %d | %.1f (%d-%d) | %s |' % (
            L, len(X), sum(cls(r) == 'correct' for r in X), sum(cls(r) == 'correct' and not absent(r) for r in X), sum(cls(r) == 'correct' and absent(r) for r in X),
            ' | '.join(str(sum(cls(r) == w for r in X)) for w in WR), sum(cls(r) != 'correct' and not absent(r) for r in X), sum(cls(r) != 'correct' and absent(r) for r in X),
            allok, len(seeds), sum(cb) / max(1, len(cb)), min(cb), max(cb), '%.1f' % (sum(pn) / len(pn)) if pn else '-'))
    # stage-wise survival counts (reviewer item adopted 2026-12-29): where the values that were absent at the need are lost
    ok = lambda r: cls(r) == 'correct'
    print('\n| layout | absent at the need | fetched (value in a memory-tool result) | of those: a compaction between the first fetch and the first served finish (or the end, if no finish was called) '
          '| in context just before that compaction | just after it | in context at the first finish served after the fetch / such finishes called | in the answer (correct) '
          '| CONTROL, no compaction between fetch and first finish: fetched | in context at the first served finish / finishes called | in the answer | lost without a compaction (in context at the finish, finish with values served, not correct) |')
    print('|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|')
    for L in lays:
        A = [r for r in rows if r['layout'] == L and absent(r)]
        F = [r for r in A if r.get('survival')]
        W = [r for r in F if r['survival']['compactions_fetch_to_finish'] > 0]
        N = [r for r in F if r['survival']['compactions_fetch_to_finish'] == 0]
        fin = lambda X: '%d / %d' % (sum(bool(r['survival']['at_finish']) for r in X), sum(r['survival']['finish_called'] for r in X))
        print('| %s | %d | %d | %d | %d | %d | %s | %d | %d | %s | %d | %d |' % (
            L, len(A), len(F), len(W), sum(r['survival'].get('before', False) for r in W), sum(r['survival'].get('after', False) for r in W), fin(W), sum(ok(r) for r in W),
            len(N), fin(N), sum(ok(r) for r in N), sum(bool(r['survival']['at_finish']) and not ok(r) and r.get('answer_class') != 'no value' for r in N)))
    # outcome of every value that was absent at the need (first served finish WITH values is the answer)
    OUT = ['fetched: correct', 'fetched: not used, no value', 'fetched: not used, stale', 'fetched: not used, confusion', 'fetched: not used, other value',
           'not fetched: correct', 'not fetched: no value', 'not fetched: stale', 'not fetched: confusion', 'not fetched: other value']
    print('\n| layout | absent at the need | ' + ' | '.join(OUT) + ' |\n|---|---:|' + '---:|' * len(OUT))
    for L in lays:
        A = [r for r in rows if r['layout'] == L and r.get('at_need') and first(r, 'at_need') == 'absent']
        print('| %s | %d | %s |' % (L, len(A), ' | '.join(str(sum(r['outcome'] == o for r in A)) for o in OUT)))
    print('\n| layout | sessions | first served finish without values | sessions with no served finish with values | finishes without values (all) | fetched-not-used values: in a session whose first served finish had no values / other |'
          ' fetched-not-used: tool of the first result with the value (search / read) | position of the value in that result: median character offset / median result length |'
          ' fetched-not-used: value no longer in the context at the first served finish | of those: a compaction between need and that finish | finish syntax not in the context at that finish (sessions) |\n|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|')
    med = lambda x: sorted(x)[len(x) // 2] if x else '-'
    for L in lays:
        X = [r for r in rows if r['layout'] == L and r.get('at_need')]
        Sx = {r['seed']: r for r in X}.values()
        N = [r for r in X if first(r, 'at_need') == 'absent' and r['outcome'].startswith('fetched: not used')]
        print('| %s | %d | %d | %d | %d | %d / %d | %d / %d | %s / %s | %d | %d | %d |' % (L, len(Sx), sum(r['first_served_finish_bare'] for r in Sx), sum(r['served_finishes'] == r['bare_finishes'] for r in Sx), sum(r['bare_finishes'] for r in Sx),
              sum(r['first_served_finish_bare'] for r in N), sum(not r['first_served_finish_bare'] for r in N), sum(r['fetch_tool'] == 'search' for r in N), sum(r['fetch_tool'] == 'read' for r in N),
              med([r['fetch_pos'] for r in N]), med([r['fetch_len'] for r in N]), sum(r['at_first_finish'] == 'absent' for r in N),
              sum(r['at_first_finish'] == 'absent' and (r['compactions_need_to_first_finish'] or 0) > 0 for r in N), sum(r['syntax_at_first_finish'] == 'absent' for r in Sx)))
    print('\n| layout | route | absent values by this route | correct | not used: no value / stale / confusion / other value | fetch results holding the value, per value (mean) |\n|---|---|---:|---:|---|---:|')
    for L in lays:
        A = [r for r in rows if r['layout'] == L and r.get('at_need') and first(r, 'at_need') == 'absent']
        for k in ('address read', 'content search', 'other read', None):
            B = [r for r in A if r.get('route') == k]
            if B:
                c = lambda o: sum(r['answer_class'] == o for r in B)
                print('| %s | %s | %d | %d | %d / %d / %d / %d | %.1f |' % (L, k or 'no fetch with the value', len(B), c('correct'), c('no value'), c('stale'), c('confusion'), c('other value'), sum(r['fetches_with_value'] for r in B) / len(B)))
    print('\n| layout | all values: correct / no value / stale / confusion / other value | memory-tool calls per correct absent value | fetched tokens (characters / 3.2) per correct absent value |\n|---|---|---:|---:|')
    for L in lays:
        X = [r for r in rows if r['layout'] == L and r.get('at_need')]
        c = lambda o: sum(r['answer_class'] == o for r in X)
        okabs = sum(r['answer_class'] == 'correct' and first(r, 'at_need') == 'absent' for r in X)
        Ss = [r['session'] for r in X if r['value'] == 'code' and r.get('session')]
        mc, mch = sum((x.get('mem_calls') or 0) for x in Ss), sum((x.get('mem_chars') or 0) for x in Ss)
        print('| %s | %d / %d / %d / %d / %d | %s | %s |' % (L, c('correct'), c('no value'), c('stale'), c('confusion'), c('other value'), '%.1f' % (mc / okabs) if okabs else '-', '%.0f' % (mch / 3.2 / okabs) if okabs else '-'))
    if variant != 'main':
        # retrieval score: correct of the values absent at the need, by route; retention answers are left out
        print('\n| layout | values | retention (in context at the need; left out) | absent at the need | of those: by address read: correct / n | by content search: correct / n | other read: correct / n | no fetch with the value: correct / n | RETRIEVAL SCORE: correct of absent |')
        print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for L in lays:
            X = [r for r in rows if r['layout'] == L and r.get('at_need')]
            A = [r for r in X if first(r, 'at_need') == 'absent']
            by = lambda k: '%d / %d' % (sum(r['correct'] for r in A if r.get('route') == k), sum(r.get('route') == k for r in A))
            print('| %s | %d | %d | %d | %s | %s | %s | %s | %d of %d |' % (L, len(X), len(X) - len(A), len(A), by('address read'), by('content search'), by('other read'), by(None), sum(r['correct'] for r in A), len(A)))
        print('\n| layout | value | absent at the need | route (per seed) | correct (per seed) |\n|---|---|---:|---|---|')
        for L in lays:
            for v in ('code', 'port', 'thr'):
                X = sorted([r for r in rows if r['layout'] == L and r['value'] == v], key=lambda r: r['seed'])
                print('| %s | %s | %d | %s | %s |' % (L, v, sum(first(r, 'at_need') == 'absent' for r in X), ' '.join((r.get('route') or '-').replace(' ', '_') for r in X), ' '.join(('1' if r['correct'] else '0') if r['answered'] else '-' for r in X)))
        print('\n| layout | sessions | turns | generated tokens | rows evaluated again | compactions | memory-tool calls | characters fetched (about tokens) | memory-tool time s | log / index lines at the last compaction (min) |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for L in lays:
            Ss = [r['session'] for r in rows if r['layout'] == L and r['value'] == 'code' and r.get('session')]
            g = lambda k: sum((x.get(k) or 0) for x in Ss)
            print('| %s | %d | %d | %d | %d | %d | %d | %d (%d) | %.3f | %s |' % (L, len(Ss), g('turns'), g('generated'), g('rows_again'), g('compactions'), g('mem_calls'), g('mem_chars'), round(g('mem_chars') / 3.2), g('mem_s'),
                                                                        min([x['log_lines_at_last_compaction'] for x in Ss if x['log_lines_at_last_compaction'] is not None] or [0])))
    if out:
        json.dump(rows, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
