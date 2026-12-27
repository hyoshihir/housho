#!/usr/bin/env python3
"""Long-term tracking of real-agent runs: one row per recorded job (owner instruction 2026-12-28, item 5).

usage: tracking_metrics.py <job dir> [...] [--stall-csv results/tracking/stall_survey.csv] [-o results/tracking/metrics.csv]

Reads summary.json, trials.csv (reward, agent_s, exception only), stats_before/after.json, command.txt and the slot
script that ran the job (scripts/gpu_slot/int/*: for the HOUSHO_PREFIX_AUTO_LCP setting). Never harbor/ or verifier
files. All rows are Terminal-Bench DEVELOPMENT measurements (8 pilot tasks), not official scores.
Columns: see results/tracking/README.md. A value that was not measured is left EMPTY, never 0.
"""
import csv, glob, json, os, sys, time

BUDGETS = (900, 1200)


def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def lcp_setting(job, slots):
    name = os.path.basename(job.rstrip('/'))
    for path, text in slots:
        if 'JOB=%s\n' % name in text or 'JOB=%s ' % name in text or 'JOB=%s;' % name in text:
            if 'export HOUSHO_PREFIX_AUTO_LCP=0' in text:
                return '0', os.path.basename(path)
            if 'HOUSHO_PREFIX_AUTO_LCP=1' in text:
                return '1', os.path.basename(path)
            if 'unset HOUSHO_PREFIX_AUTO_LCP' in text:
                return 'default (on)', os.path.basename(path)
            return '', os.path.basename(path)
    return '', ''


def main():
    args = sys.argv[1:]
    out, stall_csv, jobs = None, None, []
    i = 0
    while i < len(args):
        if args[i] == '-o':
            out = args[i + 1]; i += 2
        elif args[i] == '--stall-csv':
            stall_csv = args[i + 1]; i += 2
        else:
            jobs.append(args[i].rstrip('/')); i += 1
    here = os.path.dirname(os.path.abspath(__file__))
    slots = [(p, open(p).read()) for p in glob.glob(os.path.join(here, 'gpu_slot', 'int', '*.sh'))]
    stall = {}
    if stall_csv and os.path.exists(stall_csv):
        for r in csv.DictReader(open(stall_csv)):
            stall[r['job']] = r
    rows = []
    for job in jobs:
        s = load(os.path.join(job, 'summary.json'))
        if not s:
            continue
        a, b = load(os.path.join(job, 'stats_after.json')) or {}, load(os.path.join(job, 'stats_before.json')) or {}

        def d(k):
            return (a[k] - (b.get(k) or 0)) if isinstance(a.get(k), (int, float)) else None
        ut = s.get('useful_throughput') or {}
        wall, busy = ut.get('wall_s'), ut.get('gpu_busy_s')
        trials = []
        try:
            for r in csv.DictReader(open(os.path.join(job, 'trials.csv'))):
                trials.append((float(r.get('reward') or 0), float(r['agent_s']) if r.get('agent_s') else None, r.get('exception') or ''))
        except OSError:
            pass
        name = os.path.basename(job)
        lcp, slot = lcp_setting(job, slots)
        day = time.strftime('%Y-%m-%d', time.localtime(os.path.getmtime(os.path.join(job, 'summary.json'))))
        if not lcp:                                      # no setting in the slot script: the binary decides
            built = ''
            try:
                for l in open(os.path.join(job, 'binary.txt')):
                    if l.startswith('built '):
                        built = l.split()[1]
            except OSError:
                pass
            if built and built < '2026-12-27T10:40':     # bin_serve16, the first binary with the default on, was built then
                lcp = 'off (binary before the default change)'
        opts = ''
        try:
            c = open(os.path.join(job, 'command.txt')).read()
            k = c.find('{"token_budget"')
            opts = c[k:c.find('}', k) + 1] if k >= 0 else ''
        except OSError:
            pass
        n, solved = s.get('trials'), s.get('solved')
        new_s, again_s = d('prefill_new_row_share_s'), d('prefill_again_row_share_s')
        st = stall.get(name, {})
        f2 = lambda v, p=2: '' if v is None else ('%.*f' % (p, v))
        row = {
            'date': day, 'family': os.path.basename(os.path.dirname(job)), 'job': name, 'kind': 'terminal-bench development (8 pilot tasks)',
            'auto_lcp': lcp, 'slot': slot, 'session_options': opts, 'trials': n, 'solved': solved,
            'agent_timeouts': sum(1 for t in trials if 'Timeout' in t[2]) if trials else '',
            'wall_s': f2(wall, 1), 'gpu_busy_s': f2(busy, 1),
            'solved_per_gpu_hour_wall': f2(solved * 3600.0 / wall) if wall and solved is not None else '',
            'solved_per_gpu_hour_busy': f2(solved * 3600.0 / busy) if busy and solved is not None else '',
            'prefill_new_s': f2(new_s, 1), 'prefill_again_s': f2(again_s, 1),
            'prefill_again_share_of_wall_pct': f2(100.0 * again_s / wall) if again_s is not None and wall else '',
            'prefill_rows': d('prefill_tokens') if d('prefill_tokens') is not None else '', 'prefill_again_rows': d('prefill_again_rows') if d('prefill_again_rows') is not None else '',
            'generated_tokens': s.get('generated_tokens', ''),
            'mixed_context_completed': '',
            'stall_gpu_s_attributed': st.get('stall_gpu_s_attributed', ''), 'stalls': st.get('stalls', ''),
        }
        for B in BUDGETS:
            ok = [t for t in trials if t[1] is not None]
            row['solved_within_%ds' % B] = sum(1 for t in ok if t[0] >= 1.0 and t[1] <= B) if ok else ''
            row['success_rate_within_%ds_pct' % B] = f2(100.0 * sum(1 for t in ok if t[0] >= 1.0 and t[1] <= B) / len(ok), 1) if ok else ''
        rows.append(row)
    rows.sort(key=lambda r: (r['date'], r['family'], r['job']))
    cols = list(rows[0].keys()) if rows else []
    f = open(out, 'w', newline='') if out else sys.stdout
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow(r)


if __name__ == '__main__':
    main()
