#!/usr/bin/env python3
"""READ-ONLY listing around a removal of build-cache records. This script removes NOTHING and contains no prune call.

  before <dir>   saves `docker system df -v`, `docker buildx du --verbose`, the images with their layers and the
                 containers with their images, the free bytes of the Docker root, and the TARGET list: build-cache
                 records that are private (not shared with an image), reclaimable (not in use) and created on or
                 after --since (default 2026-12-18). Every other record is written to keep_ids.txt.
  after <dir>    saves the same again and reports what is gone: target records removed / left, records NOT on the
                 target list that are gone (must be none), and the bytes actually freed (free space of the Docker
                 root, and Docker's own totals) against the sum of the target sizes.

    tts_build_cache_listing.py before|after <dir> [--since YYYY-MM-DD]"""
import argparse, json, os, re, subprocess, sys

UNIT = {"B": 1, "kB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12}


def size(s):
    m = re.match(r"([\d.]+)\s*([kMGT]?B)", s or "")
    return float(m.group(1)) * UNIT[m.group(2)] if m else 0.0


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def records(text):
    recs, cur = [], None
    for line in text.splitlines():
        if line.strip() == "Parents:" and cur is not None:
            cur.setdefault("Parents", []); continue
        m = re.match(r"\s+-\s+(\S+)\s*$", line)
        if m and cur is not None and isinstance(cur.get("Parents"), list):
            cur["Parents"].append(m.group(1)); continue
        m = re.match(r"([A-Za-z ]+):\s+(.*)", line)
        if not m:
            continue
        k, v = m.group(1).strip(), m.group(2).strip()
        if k == "ID":
            cur = {"ID": v}; recs.append(cur)
        elif cur is not None:
            cur.setdefault(k, v)                 # the totals that follow the last record repeat some keys: first value wins
    return recs


def free():
    s = os.statvfs("/var/lib/docker")
    return s.f_bavail * s.f_frsize


def snapshot(d, tag):
    os.makedirs(d, exist_ok=True)
    du = sh("docker", "buildx", "du", "--verbose")
    open(os.path.join(d, f"{tag}_buildx_du_verbose.txt"), "w").write(du)
    open(os.path.join(d, f"{tag}_system_df_v.txt"), "w").write(sh("docker", "system", "df", "-v"))
    open(os.path.join(d, f"{tag}_system_df.txt"), "w").write(sh("docker", "system", "df"))
    ids = sh("docker", "image", "ls", "-q", "--no-trunc").split()
    open(os.path.join(d, f"{tag}_images_layers.txt"), "w").write(sh("docker", "image", "inspect", "-f", "{{.Id}} {{.RepoTags}} {{.RootFS.Layers}}", *sorted(set(ids))) if ids else "")
    open(os.path.join(d, f"{tag}_containers.txt"), "w").write(sh("docker", "ps", "-a", "--no-trunc", "--format", "{{.ID}} {{.Image}} {{.Names}} {{.Status}}"))
    f = free()
    open(os.path.join(d, f"{tag}_free_bytes.txt"), "w").write(str(f) + "\n")
    return records(du), f


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["before", "after"]); ap.add_argument("dir"); ap.add_argument("--since", default="2026-12-18")
    a = ap.parse_args()
    if a.cmd == "before":
        recs, f = snapshot(a.dir, "before")
        is_target = lambda r: r.get("Shared") == "false" and r.get("Reclaimable") == "true" and r.get("Created at", "")[:10] >= a.since
        target = [r for r in recs if is_target(r)]; keep = [r for r in recs if not is_target(r)]
        tid = {r["ID"] for r in target}
        for r in target:                          # reference relations inside the cache: a target whose parent is kept, a kept record whose parent is a target
            r["parents_not_on_target_list"] = [p for p in r.get("Parents", []) if p not in tid]
        kept_children = [r["ID"] for r in keep if any(p in tid for p in r.get("Parents", []))]
        json.dump({"since": a.since, "free_bytes": f, "records": len(recs), "target": target, "kept_records_with_a_target_parent": kept_children}, open(os.path.join(a.dir, "target_records.json"), "w"), indent=1)
        open(os.path.join(a.dir, "target_ids.txt"), "w").write("".join(r["ID"] + "\n" for r in target))
        open(os.path.join(a.dir, "keep_ids.txt"), "w").write("".join(r["ID"] + "\n" for r in keep))
        days = sorted({r["Created at"][:10] for r in target})
        print(f"{len(recs)} records; TARGET {len(target)} records, {sum(size(r.get('Size')) for r in target) / 1e9:.2f} GB (private, reclaimable, created {days[0] if days else '-'} to {days[-1] if days else '-'});"
              f" KEPT {len(keep)} records, {sum(size(r.get('Size')) for r in keep) / 1e9:.2f} GB, of them created before {a.since}: {sum(1 for r in keep if r.get('Created at', '')[:10] < a.since)};"
              f" kept records with a target parent: {len(kept_children)}; targets with a parent that is kept: {sum(1 for r in target if r['parents_not_on_target_list'])}; free {f / 1e9:.2f} GB")
    else:
        b = json.load(open(os.path.join(a.dir, "target_records.json")))
        keep = open(os.path.join(a.dir, "keep_ids.txt")).read().split(); tid = [r["ID"] for r in b["target"]]
        recs, f = snapshot(a.dir, "after")
        now = {r["ID"] for r in recs}
        res = {"target_records": len(tid), "target_removed": sum(1 for i in tid if i not in now), "target_left": [i for i in tid if i in now],
               "NOT_ON_TARGET_LIST_BUT_GONE": [i for i in keep if i not in now], "new_records": len(now - set(tid) - set(keep)),
               "arithmetic_target_bytes": int(sum(size(r.get("Size")) for r in b["target"])), "free_before_bytes": b["free_bytes"], "free_after_bytes": f, "actually_freed_bytes": f - b["free_bytes"]}
        json.dump(res, open(os.path.join(a.dir, "after_result.json"), "w"), indent=1)
        print(json.dumps(res, indent=1))
        sys.exit(1 if res["NOT_ON_TARGET_LIST_BUT_GONE"] else 0)


if __name__ == "__main__":
    main()
