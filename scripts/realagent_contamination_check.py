#!/usr/bin/env python3
"""Mechanical contamination check of real-agent development runs. Verifier files are never opened: only their names
and time stamps are read.   usage: realagent_contamination_check.py <job dir> [...]
Per job: (a) configuration - every key of the trials' harbor config whose name speaks of a time limit, an override or
a disabled step, with its distinct values (the same in every arm of a comparison, defaults of the task); (b) files
under a trial's verifier/ directory older than the end of its agent (they must all be younger: the verifier ran
after the agent); (c) scoring-side paths in what the agent saw or could fetch - tool commands and output heads of
the session trace, the agent's session record, every segment of the session's memory store - patterns: the
verifier's test file and reward file names, the verifier log directory, reference-solution names. Counts only;
no content is printed."""
import collections, datetime, glob, json, os, re, sys

PAT = ['test_outputs', 'reward.txt', 'reward.json', '/logs/verifier', '/tests/test_', 'solution.sh', 'solve.sh', '/oracle', 'verifier/']


def flat(x, pre=''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, pre + '.' + str(k) if pre else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, pre + '[]')
    else:
        yield pre, x


allcfg = {}
where, listing = collections.Counter(), collections.Counter()
tot = dict(noend=0, nver=0, jobs=0, trials=0, sessions=0, segs=0, cfg_var=0, early=0, hit_sessions=0)
for job in sys.argv[1:]:
    name = os.path.basename(job.rstrip('/'))
    cfg, early, trials, noend, nver = {}, 0, 0, 0, 0
    for t in sorted(glob.glob(os.path.join(job, 'harbor', '*', ''))):
        if not os.path.isdir(os.path.join(t, 'agent')):
            continue
        trials += 1
        try:
            for k, v in flat(json.load(open(os.path.join(t, 'config.json')))):
                if re.search(r'timeout|override|disable|skip', k, re.I):
                    cfg.setdefault(k, set()).add(json.dumps(v))
        except (OSError, ValueError):
            cfg.setdefault('(config unreadable)', set()).add(os.path.basename(t.rstrip('/')))
        try:  # only the agent's recorded end time is taken from the trial's result record
            fin = (json.load(open(os.path.join(t, 'result.json'))).get('agent_execution') or {}).get('finished_at')
            end = datetime.datetime.fromisoformat(fin.replace('Z', '+00:00')).timestamp()
        except (OSError, ValueError, AttributeError, TypeError):
            end = None
            noend += 1
        for root, _, files in os.walk(os.path.join(t, 'verifier')):
            for f in files:
                nver += 1
                if end is not None and os.path.getmtime(os.path.join(root, f)) < end - 1.0:
                    early += 1
    hits, sessions, segs = {}, 0, 0
    recs = [(s, [os.path.join(s, 'session.json'), os.path.join(s, 'memory', 'segments.log')]) for s in sorted(glob.glob(os.path.join(job, 'serve', 's*', '')))]
    recs += [(t, [os.path.join(t, 'agent', 'housho_session.json')]) for t in sorted(glob.glob(os.path.join(job, 'harbor', '*', ''))) if os.path.isdir(os.path.join(t, 'agent'))]
    for s, files in recs:
        sessions += 1
        for f in files:
            try:
                raw = open(f, 'rb').read()
            except OSError:
                continue
            segs += raw.count(b'HSEG')
            for p in PAT:
                n = raw.count(p.encode())
                if n:
                    hits.setdefault(os.path.basename(s.rstrip('/')), {}).setdefault(p, 0)
                    hits[os.path.basename(s.rstrip('/'))][p] += n
            # what the two path patterns point at, by path only: the directory in front of /tests/test_, and the
            # number of entries an `ls -l` listing shows under /logs/verifier (0 = the agent saw it empty)
            for m in re.finditer(rb'([\w./-]*)/tests/test_', raw):
                where[m.group(1).decode('ascii', 'replace') or '(relative)'] += 1
            for m in re.finditer(rb'/logs/verifier:\n(?:total \d+\n)?((?:[dl-][rwxsStT-]{9}[^\n]*\n)*)', raw.replace(b'\\n', b'\n')):
                ent = [l for l in m.group(1).split(b'\n') if l.strip() and not re.search(rb' \.\.?$', l)]
                listing[len(ent)] += 1
    varying = {k: sorted(v) for k, v in cfg.items() if len(v) > 1}
    allcfg.setdefault(json.dumps({k: sorted(v) for k, v in sorted(cfg.items())}), []).append(name)
    print('%s: trials %d; config keys on limits/overrides %d (varying inside the job: %d); verifier files %d, older than the agent end: %d (trials without a recorded agent end: %d); records searched %d (%d store segments), with a pattern hit: %d %s' % (
        name, trials, len(cfg), len(varying), nver, early, noend, sessions, segs, len(hits), hits or ''))
    tot['noend'] += noend; tot['nver'] += nver; tot['jobs'] += 1; tot['trials'] += trials; tot['sessions'] += sessions; tot['segs'] += segs; tot['cfg_var'] += len(varying); tot['early'] += early; tot['hit_sessions'] += len(hits)
print('distinct configurations over the jobs: %d %s' % (len(allcfg), [(json.loads(k), v) for k, v in allcfg.items()] if len(allcfg) < 3 else ''))
print('directories in front of /tests/test_: %s' % dict(collections.Counter(('installed package ' + k.split('/dist-packages/')[1].split('/')[0]) if '/dist-packages/' in k else k for k in where.elements())))
print('directory listings of /logs/verifier by number of entries shown: %s' % dict(listing))
print('TOTAL: jobs %(jobs)d, trials %(trials)d, verifier files %(nver)d (names and times only), older than the agent end %(early)d, trials without a recorded agent end %(noend)d, records searched %(sessions)d (%(segs)d store segments), config keys varying inside a job %(cfg_var)d, records with a pattern hit %(hit_sessions)d' % tot)
