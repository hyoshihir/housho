#!/usr/bin/env python3
"""Table of trace_replay results with per-event records (tests/trace_replay.cpp, `events` / `event_summary`).

usage: replay_events_report.py <result.json> [...] [--diff A.json B.json]

One row per result: label (file name), reply hash, turns, rebuilds, rows evaluated at rebuilds, rows from snapshots,
later rebuilds and how many started from the session's own earlier stable part, rebuilds that started from a stable
part parked by another session, rows evaluated although the own earlier stable part covered them, snapshot counters.
--diff lists the events (session, turn) whose rows from a snapshot differ between two results of the same trace.
"""
import json, os, sys


def load(p):
    return json.load(open(p))


def main():
    args = sys.argv[1:]
    if '--diff' in args:
        i = args.index('--diff')
        a, b = load(args[i + 1]), load(args[i + 2])
        ea = {(e['session'], e['turn'], e['event']): e for e in a['events']}
        eb = {(e['session'], e['turn'], e['event']): e for e in b['events']}
        print('| session | turn | event | after | stable | from snapshot A | B | snapshot A | B |')
        print('|---|---:|---|---:|---:|---:|---:|---|---|')
        n = 0
        for k in sorted(ea, key=lambda k: ea[k]['t_s']):
            if k in eb and ea[k]['from_snapshot'] != eb[k]['from_snapshot']:
                x, y = ea[k], eb[k]
                n += 1
                print('| %s | %d | %s | %d | %d | %d | %d | %s | %s |' % (k[0], k[1], k[2], x['after'], x['stable'], x['from_snapshot'], y['from_snapshot'], x['snapshot'], y['snapshot']))
        print('%d of %d events differ; hash A %s, B %s' % (n, len(ea), a['hash'], b['hash']))
        return
    print('| run | hash | turns | rebuilds | rows evaluated at rebuilds | rows from snapshots | later rebuilds: own stable hit / all | from another session\'s stable | rows missed (own stable gone) | snapshot hits / evictions | prefix waits |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for p in args:
        r = load(p)
        s, st = r['event_summary'], r['stats']
        print('| %s | %s | %d/%d | %d | %d | %d | %d / %d | %d | %d | %d / %d | %d |' % (
            os.path.basename(p)[:-5], r['hash'], r['turns'], r['turns_in_trace'], s['rebuilds'], s['rebuild_rows_evaluated'], s['rebuild_rows_from_snapshot'],
            s['later_rebuilds_own_stable_hit'], s['later_rebuilds'], s['rebuilds_from_another_sessions_stable'], s['rows_missed_vs_own_previous_stable'],
            st.get('snapshot_hits', 0), st.get('snapshot_evictions', 0), st.get('prefix_waits', 0)))


if __name__ == '__main__':
    main()
