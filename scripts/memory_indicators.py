#!/usr/bin/env python3
"""results/tracking/memory_indicators.csv: memory indicators per run (owner instruction set L). Aggregates only.
usage: memory_indicators.py -o OUT.csv --pilot <recall pilot dir> --logs <dir of slot logs> <real-agent job dir> [...]
Real-agent rows: memory-tool calls and characters (session counters), compactions, rows evaluated again, the
redone-instead-of-fetched proxy (scripts/digest_layout_row.py), K/V in use from the slot log's /v1/stats samples
(Global, Local: mean and peak, GiB) and reserved VRAM (peak process memory). Pilot rows (made-up lab sessions,
adjudicated reading, see docs/muse-memory-tiers.md sections 7-8): repeat-of-past-failure and recall-failure counts.
A value that was not measured is left empty, never 0."""
import argparse, csv, glob, json, os, re, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument('jobs', nargs='*')
ap.add_argument('-o', required=True)
ap.add_argument('--pilot')
ap.add_argument('--logs')
a = ap.parse_args()
H = ['kind', 'job', 'digest_layout', 'wm_budget', 'sessions', 'solved_or_correct', 'turns', 'generated_tokens', 'compactions', 'rows_evaluated_again', 'mem_calls', 'mem_chars', 'mem_tokens_approx',
     'mem_time_s', 'redone_same_result_after_compaction', 'agent_calls_after_compaction', 'repeat_past_failure', 'recall_failure', 'context_per_generated_token',
     'kv_global_mean_gib', 'kv_global_peak_gib', 'kv_local_mean_gib', 'kv_local_peak_gib', 'kv_total_peak_gib', 'reserved_vram_gib', 'note']
rows = []
for job in a.jobs:
    name = os.path.basename(job.rstrip('/'))
    T = dict(s=0, turns=0, gen=0, comp=0, again=0, mc=0, mch=0)
    lay = ''
    for f in glob.glob(os.path.join(job, 'serve/s*/session.json')):
        d = json.load(open(f))
        r = d.get('result') or {}
        lay = (d.get('options') or {}).get('digest_layout', lay)
        T['s'] += 1; T['turns'] += r.get('turns') or 0; T['gen'] += r.get('generated_tokens') or 0; T['comp'] += r.get('compactions') or 0
        T['again'] += r.get('compact_evaluated') or 0; T['mc'] += r.get('mem_calls') or 0; T['mch'] += r.get('mem_chars') or 0
    has_chars = any('mem_chars' in (json.load(open(f)).get('result') or {}) for f in glob.glob(os.path.join(job, 'serve/s*/session.json')))
    out = subprocess.run([sys.executable, '-I', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'digest_layout_row.py'), job], capture_output=True, text=True).stdout
    m = re.search(r'agent calls (\d+), of them the same command with the same result as before it (\d+)', out)
    kv = {}
    for lg in glob.glob(os.path.join(a.logs or '/nonexistent', '*%s*.log' % name.replace('muse_', ''))):
        k = re.search(r'KV in use .*global mean ([\d.]+) GiB peak ([\d.]+) GiB; local mean ([\d.]+) GiB peak ([\d.]+) GiB', open(lg).read())
        if k:
            kv = dict(zip(('gm', 'gp', 'lm', 'lp'), k.groups()))
    try:
        peak = json.load(open(os.path.join(job, 'stats_after.json'))).get('gpu_peak_process_used')
        solved = json.load(open(os.path.join(job, 'summary.json')))
        solved = solved.get('solved', solved.get('n_solved', ''))
    except (OSError, ValueError):
        peak, solved = None, ''
    rows.append(['terminal-bench development', name, lay or 'present', '', T['s'], solved, T['turns'], T['gen'], T['comp'], T['again'], T['mc'], T['mch'] if has_chars else '', round(T['mch'] / 3.2) if has_chars else '',
                 '', m.group(2) if m else '', m.group(1) if m else '', '', '', '', kv.get('gm', ''), kv.get('gp', ''), kv.get('lm', ''), kv.get('lp', ''),
                 '%.2f' % (float(kv['gp']) + float(kv['lp'])) if kv else '', '%.2f' % (peak / 2 ** 30) if peak else '', 'K/V total peak = sum of the two peaks (upper bound; peaks need not coincide)' if kv else ''])
if a.pilot:
    for f in sorted(glob.glob(os.path.join(a.pilot, 'recall_*.json'))):
        J = json.load(open(f))
        R = J['sessions']
        M = [r for r in R if r['variant'] == 'main']
        s = lambda k: sum((r.get(k) or 0) for r in R)
        name = os.path.basename(f)[:-5]
        lay = J['summary']['layout']
        rows.append(['recall pilot (made-up lab; adjudicated reading; strict reading: invalid)', name, lay, J['summary'].get('wm') or '', len(R), '%d of %d' % (sum(bool(r.get('used')) for r in M), len(M)), s('turns'), s('generated'),
                     s('compactions'), s('rows_again'), s('mem_calls'), s('mem_chars'), round(s('mem_chars') / 3.2), '0.0 (below resolution)', '', '', '%d of %d' % (sum(bool(r.get('repeat_failed_method')) for r in M), len(M)),
                     '%d of %d' % (sum(not r.get('used') for r in M), len(M)), '', '', '', '', '', '', '', 'recall failure = first answer not correct in all three values'])
with open(a.o, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(H)
    w.writerows(rows)
print('rows', len(rows))
