#!/usr/bin/env python3
"""Recorded session logs -> input of tests/progress_replay.cpp (one JSON line per turn).

usage: progress_adapter.py [--exclude-key key.csv | --only-key key.csv] [--limit-s 120] <job dir> [...] > turns.jsonl

Reads serve/ledger/sN.turns.jsonl and the tool trace in serve/sN/session.json of development runs (never harbor/ or
verifier files) with the same session reader as the rating packets (scripts/stall_rating_packets.py: runtime probes
left out, a read issued twice in a row counted once, a call belongs to the turn that ended last before it started).
The session id in the output is "<job>/<sN>".
What the logs give and what they do not:
  read tool      `test -f 'P' && head -c ...`      -> read_file P, output = first 2,000 characters + size in bytes
  write tool     `mkdir -p "$(dirname 'P')" ...` + `printf %s '<base64>'` chunks -> write_file P, content = the
                 decodable start of every chunk (commands are recorded up to 4,000 characters)
  list tool      `cd D && find . ...`               -> list_files D
  anything else  -> run, with exit status, duration, output head and size; "limit_s" so that the replay derives
                 done / running / stopped / timed out exactly as the runtime does (the limit an agent chose for one
                 call is not recorded: the session's default is used)
  not recorded: the agent's prose (empty), the environment fingerprint (0), offset / limit of partial reads, which
  reads were the runtime's own refresh at a compaction (they appear as reads of the agent).
--exclude-key / --only-key: a key file of the rating packets (columns job, session): leave those sessions out /
take only those.
"""
import argparse, base64, csv, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stall_rating_packets import sessions  # noqa: E402

READ = re.compile(r"^test -f '(.*)' && head -c \d+ -- '")
MK = re.compile(r"^mkdir -p \"\$\(dirname '(.*)'\)\" && : > '")
PRINTF = re.compile(r"^printf %s '([A-Za-z0-9+/=]*)")
LIST = re.compile(r"^cd '?([^'&]*?)'? && find \. ")


def b64_start(s):
    try:
        return base64.b64decode(s, validate=True).decode('utf-8', 'replace')     # a whole chunk
    except Exception:
        pass
    s = s.rstrip('=')
    s = s[:len(s) // 4 * 4]                                   # a chunk cut by the trace: its decodable start
    try:
        return base64.b64decode(s).decode('utf-8', 'replace')
    except Exception:
        return s


def tools_of(calls, limit_s):
    out, pending = [], None                                  # pending: the write_file being assembled from its chunks
    for c in calls:
        cmd = c['command']
        m = MK.match(cmd)
        if m:
            pending = {'tool': 'write_file', 'path': m.group(1), 'content': ''}
            out.append(pending)
            continue
        m = PRINTF.match(cmd)
        if m and pending is not None:
            pending['content'] += b64_start(m.group(1))
            continue
        pending = None
        m = READ.match(cmd)
        if m:
            out.append({'tool': 'read_file', 'path': m.group(1), 'output': c.get('output_head') or '', 'output_bytes': c.get('output_bytes', -1),
                        'refused': c.get('exit_code') not in (0, None)})
            continue
        m = LIST.match(cmd)
        if m:
            out.append({'tool': 'list_files', 'path': m.group(1), 'output': c.get('output_head') or '', 'output_bytes': c.get('output_bytes', -1)})
            continue
        ex = c.get('exit_code')
        out.append({'tool': 'run', 'command': cmd, 'exit': ex if isinstance(ex, int) else -1, 'dur_s': float(c.get('dur_s') or 0), 'limit_s': limit_s,
                    'output': c.get('output_head') or '', 'output_bytes': c.get('output_bytes', -1)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs', nargs='+')
    ap.add_argument('--exclude-key')
    ap.add_argument('--only-key')
    ap.add_argument('--limit-s', type=float, default=120.0)
    a = ap.parse_args()
    key = None
    if a.exclude_key or a.only_key:
        key = set((r['job'], r['session']) for r in csv.DictReader(open(a.exclude_key or a.only_key)))
    n = 0
    for job in a.jobs:
        for s in sessions(job):
            inkey = key is not None and (s['job'], s['sid']) in key
            if (a.exclude_key and inkey) or (a.only_key and not inkey):
                continue
            n += 1
            for i, t in enumerate(s['turns']):
                print(json.dumps({'session': s['job'] + '/' + s['sid'], 'turn': i + 1, 'prose': '', 'tools': tools_of(s['per_turn'][i], a.limit_s)}))
    print('sessions %d' % n, file=sys.stderr)


if __name__ == '__main__':
    main()
