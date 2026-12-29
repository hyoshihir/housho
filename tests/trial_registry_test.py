#!/usr/bin/env python3
"""CPU test of the refusals that keep screening data out of a stage (scripts/tts_trial_registry.py, the SEALED block of
gen_pre_queue.sh, tts_k_report.py). No GPU, no container, a registry of its own.   tests/trial_registry_test.py <out dir>"""
import json, os, shutil, subprocess, sys

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = os.path.join(os.path.abspath(sys.argv[1]), "run"); shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
REG = os.path.join(out, "registry.jsonl"); QD = os.path.join(out, "q"); os.makedirs(QD)
ENV = dict(os.environ, HOUSHO_TRIAL_REGISTRY=REG, SEAL_PLAN_DIR=os.path.join(out, "plans"), SEAL_FREE_BYTES=str(int(28.8e9)))
ok = bad = 0


def check(name, cond, detail=""):
    global ok, bad
    ok += bool(cond); bad += not cond
    print(("PASS " if cond else "FAIL ") + name + (f"   [{detail}]" if detail else ""))


def gen(purpose, arm, seed, tasks):
    r = subprocess.run(["bash", os.path.join(W, "scripts/gpu_slot/tts/gen_pre_queue.sh"), QD, "/nonexistent/bin", "SEALED", "1700", "15000"],
                       env=dict(ENV, SEAL_PURPOSE=purpose, SEAL_ARM=arm, SEAL_SEED=str(seed), SEAL_TASKS=tasks), capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def queued():
    return sorted(os.listdir(QD))


SMALL = "bn-fit-modify,mteb-retrieve,rstan-to-pystan"
rc, o = gen("screen", "K1", 10001, SMALL)
check("generator: a screening slot is planned and registered", rc == 0 and len(queued()) >= 1, o.splitlines()[-1] if o else "")
n0 = queued()
plan = json.load(open(os.path.join(out, "plans", n0[0].replace(".sh", ".json"))))
check("slot plan carries purpose, sessions, concurrency, planned peak and the table hash",
      plan["purpose"] == "screen" and plan["concurrency"] == len(plan["tasks"]) and plan["planned_peak_bytes"] > 0 and len(plan["disk_table_sha256"]) == 64, f"{plan['concurrency']} at once, {plan['planned_peak_bytes'] / 1e9:.1f} GB, {plan['disk_table_sha256'][:12]}")
wrapper = open(os.path.join(QD, n0[0])).read()
check("the wrapper names its plan and exactly the planned tasks", f"PRE_SLOT_PLAN={os.path.join(out, 'plans', n0[0].replace('.sh', '.json'))}" in wrapper and "PRE_TASKS=" + ",".join(plan["tasks"]) in wrapper and "HOUSHO_SEAL=1" in wrapper)
rc, o = gen("stage", "K1", 10001, SMALL)
check("REFUSAL 1a: a stage slot with a screening seed is refused (seed range)", rc != 0 and "REFUSED" in o and queued() == n0, o.splitlines()[-1])
# the same refusal one level below the range rule: a (task, seed) pair that is screening data, with the ranges out of the way
sys.path.insert(0, os.path.join(W, "scripts")); os.environ["HOUSHO_TRIAL_REGISTRY"] = REG
import tts_trial_registry as R
R._append([{"task": "mailman", "arm": "K1", "seed": 20007, "harness": "sealed", "purpose": "screen", "slot": "hand-made", "status": "run", "trial": "mailman__SCREEN01"}])
rc, o = gen("stage", "K3", 20007, "bn-fit-modify,mailman")
check("REFUSAL 1b: a stage slot whose (task, seed) is registered as screening data is refused, nothing queued", rc != 0 and "SCREENING data for mailman" in o and queued() == n0, o.splitlines()[-1])
rc, o = gen("screen", "K1", 20001, SMALL)
check("a screening slot with a stage seed is refused", rc != 0 and "REFUSED" in o and queued() == n0)
rc, o = gen("screen", "K1", 10001, "bn-fit-modify")
check("a repeat of a registered (task, arm, seed, purpose) is refused", rc != 0 and "registered already" in o)
rc, o = gen("stage", "K3", 20001, SMALL)
check("generator: a stage slot on a stage seed is planned", rc == 0 and len(queued()) > len(n0), o.splitlines()[-1] if o else "")

# report side: made-up slot directories (names only; no trial content)
def slot(name, plan, trials):
    d = os.path.join(out, "gpu", name); os.makedirs(os.path.join(d, "harbor"), exist_ok=True)
    if plan:
        json.dump(plan, open(os.path.join(d, "slot_plan.json"), "w"))
    for t in trials:
        os.makedirs(os.path.join(d, "harbor", t), exist_ok=True)
    return d


def report(*dirs):
    r = subprocess.run([sys.executable, "-I", os.path.join(W, "scripts/tts_trial_registry.py"), "check-stage", *dirs], env=ENV, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


st = slot("tts_stage_a", {"purpose": "stage", "arm": "K3", "seed": 20001}, ["bn-fit-modify__ST00001", "mteb-retrieve__ST00002"])
R.record(st)
rc, o = report(st)
check("report: a registered stage slot is allowed", rc == 0 and "2 registered stage trials" in o, o)
sc = slot("tts_screen_a", {"purpose": "screen", "arm": "K1", "seed": 10001}, ["bn-fit-modify__SC00001"])
R.record(sc)
rc, o = report(st, sc)
check("REFUSAL 2a: a tabulation that contains a slot whose purpose is not stage is refused", rc != 0 and "only stage slots" in o, o)
mixed = slot("tts_stage_b", {"purpose": "stage", "arm": "K3", "seed": 20002}, ["mailman__SCREEN01"])
rc, o = report(st, mixed)
check("REFUSAL 2b: a stage slot holding a trial id of the screen registry is refused", rc != 0 and "mailman__SCREEN01" in o and "not stage data" in o, o)
unk = slot("tts_stage_c", {"purpose": "stage", "arm": "K3", "seed": 20003}, ["dna-assembly__NOWHERE"])
rc, o = report(st, unk)
check("a stage slot with a trial the registry does not hold is refused", rc != 0 and "not in the registry" in o, o)
old = slot("tts_KIa_old", None, ["mailman__OLD0001"])
rc, o = report(st, old)
check("sealed and unsealed slots in one tabulation are refused", rc != 0 and "sealed and unsealed" in o, o)
rc, o = report(old)
check("slots of the present harness alone are untouched by the check (K-Ia report unchanged)", rc == 0, o)
r = subprocess.run([sys.executable, "-I", os.path.join(W, "scripts/tts_k_report.py"), os.path.join(out, "gpu"), "--pattern", "tts_s*_a", "--out", os.path.join(out, "rep")], env=ENV, capture_output=True, text=True)
check("REFUSAL 2 through tts_k_report.py itself: exits before tabulating, writes nothing", r.returncode != 0 and "REFUSED" in r.stderr and not os.path.exists(os.path.join(out, "rep", "summary.md")), r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "")

# runner side: a sealed slot does not start without its plan, with other tasks, or with too little disk
chk = os.path.join(W, "scripts/tts_slot_plan_check.py"); pj = os.path.join(out, "plans", n0[0].replace(".sh", ".json"))
r = subprocess.run([sys.executable, "-I", chk, pj, ",".join(plan["tasks"]), str(int(28.8e9))], capture_output=True, text=True)
check("runner: the planned sessions with the planned free disk start", r.returncode == 0, r.stdout.strip())
r = subprocess.run([sys.executable, "-I", chk, pj, ",".join(plan["tasks"]) + ",mailman", str(int(28.8e9))], capture_output=True, text=True)
check("runner: other tasks than the planned sessions do not start", r.returncode != 0)
r = subprocess.run([sys.executable, "-I", chk, pj, ",".join(plan["tasks"]), str(plan["planned_peak_bytes"] + int(10.5e9))], capture_output=True, text=True)
check("runner: less free disk than planned peak + guard + margin does not start", r.returncode != 0, r.stderr.strip())
r = subprocess.run(["bash", os.path.join(W, "scripts/gpu_slot/tts/run_pre.sh"), "x_no_plan", "K3", "wall", "10002"], env=dict(os.environ, HOUSHO_SEAL="1", DRY="1", PRE_SET="devwide", PRE_TASKS="bn-fit-modify", PRE_TSTAR="15000", OUT=os.path.join(out, "o")), capture_output=True, text=True, cwd=W)
check("runner: run_pre.sh refuses a sealed slot without a slot plan", r.returncode == 8 and "without a slot plan" in r.stdout + r.stderr, (r.stdout + r.stderr).strip().splitlines()[-1])
lo = [R.RANGES[k] for k in ("plumbing", "screen", "stage")]
check("the seed ranges are disjoint", all(a[1] < b[0] for a, b in zip(lo, lo[1:])), str(R.RANGES))
print(f"\n{ok} of {ok + bad} checks passed")
sys.exit(1 if bad else 0)
