#!/usr/bin/env python3
"""Simulate the released networks again and compare every score with the recorded one.

    python scripts/rescore.py odor  --jobs 8             # about 5 minutes per network
    python scripts/rescore.py rules --jobs 8             # the two decision rules
    python scripts/rescore.py nav   --jobs 8             # about 7 minutes per network
    python scripts/rescore.py edits --jobs 8             # weight edits that add a behavior
    python scripts/rescore.py walk  --jobs 8 --per-set 1 # about 4 minutes per trial, 14 trials per network

`--networks` takes a name pattern such as "gpt-6-astra_0*". `--shard 0/4` runs one quarter of the work, for clusters.
For walking, `--per-set N` runs the first N trials of each of the 14 test sets (the full panel is 20, or 40 for the
two memory sets). Processors round differently, and 20 s of leg contacts can amplify that. The records reproduce exactly
on the processor that made them: AMD EPYC 7551 for the GPT walkers, Intel Xeon Gold 6130 for the Gemini walkers. On
another one, a trial is listed as "close" if its measurements shift but it still passes or fails as recorded. A few
trials near a threshold change sides. The exit status is 1 if any pass or fail changes.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import fnmatch
import json
import multiprocessing as mp
import sys
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads((ROOT / path).read_text())


# ------------------------------------------------------------------------------------------------------ odor
@lru_cache(maxsize=None)
def odor_trials(seeds, block):
    from nsp.odor.scoring import trials
    return trials(seeds, block)


def odor_job(job):
    from nsp.odor import rules, scoring
    domain, name = job
    record = read(f"results/{domain}/held_out.json")
    want, seeds = record["networks"][name], tuple(record["seeds"])
    spec = json.loads((ROOT / "networks" / domain / name / "network.json").read_text())
    conditions = [odor_trials(seeds, b) for b in (0, 1)]
    if domain == "odor":
        got = scoring.evaluate(spec, seeds, conditions=conditions)
        got["task_accuracy"] = got["task_accuracy"]["50"]
    else:
        both = rules.evaluate(spec, seeds, conditions=conditions)
        other = "value" if want["rule"] == "similarity" else "similarity"
        got = dict(rule=want["rule"], passed=both[want["rule"]]["passed"], accuracy=both[want["rule"]]["accuracy"],
                   other_rule_accuracy=both[other]["accuracy"])
    keys = [k for k in want if k != "valid"]
    return name, {k: got[k] for k in keys}, {k: want[k] for k in keys}


# ------------------------------------------------------------------------------------------------------ navigation
def nav_job(job):
    from nsp.nav import network, tasks
    from nsp.nav.cells import cell_table
    name, dt = job
    record = read("results/nav/held_out.json")
    want = record["networks"][name]
    net = network.load(ROOT / "networks/nav" / name / "network.npz", cell_table("K2"))
    out = tasks.evaluate(net, "K2", tasks.held_out_cases("K2", record["panels"][want["panel"]]), steps_ms=(dt,))
    key = f"{dt:g}ms"
    return (f"{name} {key}", {t: v["passes"][key][0] for t, v in out["tests"].items()},
            {t: v[key] for t, v in want["passes"].items()})


def edit_job(job):
    from nsp.nav import editing, network
    from nsp.nav.cells import cell_table
    circuit, model, dt = job
    want = read("results/edits/held_out.json")["circuits"][circuit][model]
    folder = ROOT / "networks/edits" / circuit
    net = network.load(folder / "network.npz", cell_table("K1"))
    if model != "unedited":
        net, _ = editing.apply_edit(net, json.loads((folder / f"edit_{model}.json").read_text()))
    key = f"{dt:g}ms"
    out = editing.evaluate(net, steps_ms=(dt,))
    return (f"{circuit} {model} {key}", {t: v["passes"][key][0] for t, v in out["tests"].items()},
            {t: v[key] for t, v in want["passes"].items()})


# ------------------------------------------------------------------------------------------------------ walking
def walk_job(job):
    from nsp.walk import network, tasks
    from nsp.walk.episode import run_trial
    name, trial = job
    case = next(c for c in tasks.held_out_cases(read("results/walk/held_out.json")["panel"]) if c["id"] == trial)
    out = run_trial(network.load(ROOT / "networks/walk" / name / "network.npz"), case)
    want = next(r for r in map(json.loads, open(ROOT / f"results/walk/trials/{name}.jsonl")) if r["id"] == trial)
    keys = ("valid", "passed", "checks", "metrics") if want["valid"] else ("valid", "passed")
    return f"{name} {trial}", {k: out[k] for k in keys}, {k: want[k] for k in keys}


def walk_jobs(names, per_set):
    from nsp.walk import tasks
    count, trials = {}, []
    for c in tasks.held_out_cases(read("results/walk/held_out.json")["panel"]):
        key = (c["family"], c["split"])
        count[key] = count.get(key, 0) + 1
        if count[key] <= per_set:
            trials.append(c["id"])
    return [(n, t) for n in names for t in trials]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("domain", choices=("odor", "rules", "nav", "edits", "walk"))
    ap.add_argument("--networks", default="*")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--per-set", type=int, default=1)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    record = read(f"results/{a.domain}/held_out.json")
    names = [n for n, r in record.get("networks", record.get("circuits", {})).items()
             if fnmatch.fnmatch(n, a.networks) and r.get("valid", True)]
    if a.domain in ("odor", "rules"):
        jobs, work = [(a.domain, n) for n in names], odor_job
        from nsp.odor.network import kernel
        kernel()                                     # compile once, before the workers start
    elif a.domain == "nav":
        jobs, work = [(n, dt) for dt in (5., 10.) for n in names], nav_job
    elif a.domain == "edits":
        jobs, work = [(n, m, dt) for dt in (5., 10.) for n in names for m in record["circuits"][n]], edit_job
    else:
        jobs, work = walk_jobs(names, a.per_set), walk_job
    k, n = map(int, a.shard.split("/"))
    jobs, count, start = jobs[k::n], dict(same=0, close=0, DIFFER=0), time.time()
    with mp.get_context("fork").Pool(min(a.jobs, max(1, len(jobs)))) as pool:
        for name, got, want in pool.imap_unordered(work, jobs):
            close = a.domain == "walk" and (got["valid"], got["passed"]) == (want["valid"], want["passed"])
            label = "same" if got == want else "close" if close else "DIFFER"
            count[label] += 1
            print(f"{label:6} {name}" + ("" if got == want else f"\n   now      {got}\n   recorded {want}"), flush=True)
    print(f"{len(jobs)} scores: {count['same']} identical, {count['close']} close, {count['DIFFER']} different "
          f"({time.time() - start:.0f} s)")
    return int(count["DIFFER"] > 0)


if __name__ == "__main__":
    sys.exit(main())
