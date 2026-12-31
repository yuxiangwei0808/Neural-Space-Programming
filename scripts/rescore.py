#!/usr/bin/env python3
"""Simulate the released networks again and compare every score with the recorded one.

    python scripts/rescore.py odor        # Table 1, about 5 minutes per network
    python scripts/rescore.py nav         # Table 1, about 7 minutes per network
    python scripts/rescore.py walk        # Table 1, about 4 minutes per trial, 14 trials per network
    python scripts/rescore.py rules       # Table 2, networks asked for one of two decision rules
    python scripts/rescore.py circuits    # Tables 3 and 4, exchange or cut the parts a model named from the weights
    python scripts/rescore.py edits       # Table 5, weight edits that add a behavior
    python scripts/rescore.py transplant  # Table 6, modules moved between networks

`--networks` takes a name pattern such as "gpt-6-astra_0*". For `circuits` and `transplant` the names start with the
task: "odor/*", "nav*" or "walk/*". `--jobs` sets the number of processes, and `--shard 0/4` runs one quarter of the
work, for clusters.

For walking, `--per-set N` runs the first N trials of each of the 14 test sets. The default is 1 and 40 runs all.
`circuits` tests the answers a model gave from the weights alone. `--input network_and_code` or `code_only` tests the
other answers of Table 3, and `--random N` sets how many of the 16 random choices to repeat for navigation (default 1).

Processors round differently, and 20 s of leg contacts can amplify that. The walking records of Table 1 reproduce
exactly on the processor that made them: AMD EPYC 7551 for the GPT walkers, Intel Xeon Gold 6130 for the Gemini walkers.
On another one, a trial is listed as "close" if its measurements shift but it still passes or fails as recorded. A few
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
    from nsp.walk.episode import run_trial
    name, trial = job
    out = run_trial(load_network(f"walk/{name}"), walking_cases()[trial])
    want = next(r for r in map(json.loads, open(ROOT / f"results/walk/trials/{name}.jsonl")) if r["id"] == trial)
    keys = ("valid", "passed", "checks", "metrics") if want["valid"] else ("valid", "passed")
    return f"{name} {trial}", {k: out[k] for k in keys}, {k: want[k] for k in keys}


def first_trials(per_set):
    count, trials = {}, []
    for c in walking_cases().values():
        key = (c["family"], c["split"])
        count[key] = count.get(key, 0) + 1
        if count[key] <= per_set:
            trials.append(c["id"])
    return trials


# ------------------------------------------------------------------------------------------------------ circuits
def by_task(kind):
    """The records of one study, all three tasks together."""
    return {task: read(f"results/{kind}/{task}.json") for task in ("odor", "nav", "walk")}


def network_file(name):
    return next(p for p in (ROOT / "networks" / name / f for f in ("network.json", "network.npz")) if p.exists())


@lru_cache(maxsize=None)
def load_network(name):
    if name.startswith("odor"):
        return json.loads(network_file(name).read_text())
    from nsp.nav import network as nav
    from nsp.nav.cells import cell_table
    from nsp.walk import network as walk
    return walk.load(network_file(name)) if name.startswith("walk") else nav.load(network_file(name), cell_table("K1"))


@lru_cache(maxsize=None)
def walking_cases():
    from nsp.walk import tasks
    return {c["id"]: c for c in tasks.held_out_cases(read("results/walk/held_out.json")["panel"])}


def circuit_jobs(a):
    jobs = []
    for task, record in by_task("circuits").items():
        for name, entry in record["networks"].items():
            name = name if task == "nav" else f"{task}/{name}"
            if fnmatch.fnmatch(name, a.networks) and entry[a.input]["valid"]:
                trials = [None]
                if task == "walk":
                    trials = [t for test in ("H4", "H3", "H1") for t in list(entry[a.input]["trials"][test])[:a.per_set]]
                jobs += [(name, a.input, a.random, t) for t in trials]
    return jobs


def circuit_job(job):
    name, source, n_random, trial = job
    task, short = name.split("/")
    record = read(f"results/circuits/{'nav' if task.startswith('nav') else task}.json")
    entry = record["networks"][name if task.startswith("nav") else short]
    want, net = entry[source], load_network(name)
    if task == "odor":
        from nsp.odor import circuits
        got = circuits.evaluate(net, want["cells"], want["synapses"], record["seed"], entry["key"])
        return name, got, {k: want[k] for k in got}
    if task != "walk":
        from nsp.nav import circuits
        got = circuits.evaluate(net, task, want, record["seeds"][task], n_random)
        want = {k: dict(want[k], random=want[k]["random"][:n_random]) for k in ("swap", "cut")}
        return name, {k: got[k] for k in want}, want
    from nsp.walk import circuits
    case = walking_cases()[trial]
    if case["family"] == "H4":
        got = circuits.swap_pair(net, case, want["cells"])[1]
    else:
        got = circuits.cut_trial(circuits.without(net, want["synapses"]), case)
    return f"{name} {trial}", dict(worked=got), dict(worked=want["trials"][case["family"]][trial])


# ------------------------------------------------------------------------------------------------------ transplants
def transplant_jobs(a):
    jobs = []
    for task, record in by_task("transplant").items():
        for repaired in (False, True):
            for pair in record.get("repaired" if repaired else "pairs", {}):
                name = f"{task}/{pair}" + (" (repaired)" if repaired else "")
                if not fnmatch.fnmatch(name, a.networks):
                    continue
                parts = [None]
                if task == "nav":
                    parts = [5., 10.]
                elif task == "walk":
                    parts = first_trials(a.per_set)
                jobs += [(task, pair, repaired, x) for x in parts]
    return jobs


def transplant_job(job):
    task, pair, repaired, part = job
    record = read(f"results/transplant/{task}.json")
    want = record["repaired" if repaired else "pairs"][pair]
    donor, recipient = pair.split(" -> ")
    name = f"{task}/{pair}" + (" (repaired)" if repaired else "")
    if task == "odor":
        from nsp.odor import transplant
        both = [(load_network(f"odor_recognizers/{n}"), read(f"networks/odor_recognizers/{n}/module.json"))
                for n in (recipient, donor)]
        got = transplant.evaluate(transplant.transplant(*both[0], *both[1], keep_feedback=repaired), record["seeds"],
                                  conditions=[recognizer_tests(tuple(record["seeds"]), b) for b in (0, 1)])
        return name, got, {k: want[k] for k in got}
    if task == "nav":
        from nsp.nav import tasks, transplant
        memory = read("results/circuits/nav.json")["networks"]
        both = [x for n in (donor, recipient) for x in (load_network(f"nav_one_cue/{n}"),
                                                        memory[f"nav_one_cue/{n}"]["network_and_code"]["cells"])]
        cases = [c for t, seed in record["seeds"].items() for c in tasks.make_cases(t, seed, 20, t)]
        out = tasks.evaluate(transplant.transplant(*both, repair=repaired), "K1", cases, steps_ms=(part,))
        key = f"{part:g}ms"
        return (f"{name} {key}", {t: v["passes"][key][0] for t, v in out["tests"].items()},
                {t: v[key] for t, v in want["passes"].items()})
    from nsp.walk import transplant
    from nsp.walk.episode import run_trial
    net = transplant.transplant(load_network(f"walk/{donor}"), load_network(f"walk/{recipient}"))
    return f"{name} {part}", run_trial(net, walking_cases()[part])["passed"], part not in want["failed_trials"]


@lru_cache(maxsize=None)
def recognizer_tests(seeds, block):
    from nsp.odor.transplant import tests
    return tests(seeds, block)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=("odor", "nav", "walk", "rules", "circuits", "edits", "transplant"))
    ap.add_argument("--networks", default="*")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--per-set", type=int, default=1)
    ap.add_argument("--input", choices=("network_only", "network_and_code", "code_only"), default="network_only")
    ap.add_argument("--random", type=int, default=1)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    if a.study in ("odor", "rules", "circuits", "transplant"):
        from nsp.odor.network import kernel
        kernel()                                     # compile once, before the workers start
    if a.study in ("circuits", "transplant"):
        jobs, work = ((circuit_jobs(a), circuit_job) if a.study == "circuits" else (transplant_jobs(a), transplant_job))
    else:
        record = read(f"results/{a.study}/held_out.json")
        names = [n for n, r in record.get("networks", record.get("circuits", {})).items()
                 if fnmatch.fnmatch(n, a.networks) and r.get("valid", True)]
        if a.study in ("odor", "rules"):
            jobs, work = [(a.study, n) for n in names], odor_job
        elif a.study == "nav":
            jobs, work = [(n, dt) for dt in (5., 10.) for n in names], nav_job
        elif a.study == "edits":
            jobs, work = [(n, m, dt) for dt in (5., 10.) for n in names for m in record["circuits"][n]], edit_job
        else:
            jobs, work = [(n, t) for n in names for t in first_trials(a.per_set)], walk_job
    k, n = map(int, a.shard.split("/"))
    jobs, count, start = jobs[k::n], dict(same=0, close=0, DIFFER=0), time.time()
    with mp.get_context("fork").Pool(min(a.jobs, max(1, len(jobs)))) as pool:
        for name, got, want in pool.imap_unordered(work, jobs):
            close = a.study == "walk" and (got["valid"], got["passed"]) == (want["valid"], want["passed"])
            label = "same" if got == want else "close" if close else "DIFFER"
            count[label] += 1
            print(f"{label:6} {name}" + ("" if got == want else f"\n   now      {got}\n   recorded {want}"), flush=True)
    print(f"{len(jobs)} scores: {count['same']} identical, {count['close']} close, {count['DIFFER']} different "
          f"({time.time() - start:.0f} s)")
    return int(count["DIFFER"] > 0)


if __name__ == "__main__":
    sys.exit(main())
