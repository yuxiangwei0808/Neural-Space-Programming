"""Score a trained baseline on the held-out cases of the paper. `task_accuracy` is the number averaged in Table 1.

  python baselines/score.py odor runs/odor/seed_00.json                        about 5 to 20 minutes
  python baselines/score.py nav runs/nav/seed_00.npz --panel gpt --jobs 2      the K2 cases of the GPT or the Gemini networks
  python baselines/score.py walk runs/walk_0/seed_00.npz --per-set 1 --jobs 7  first trial of each of the 14 sets
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads((ROOT / path).read_text())


def odor(path, args):
    from nsp.odor.scoring import evaluate
    r = evaluate(json.loads(path.read_text()), read("results/odor/held_out.json")["seeds"])
    return dict({k: r[k] for k in ("passed", "learning", "context_joint", "declined_ties")},
                task_accuracy=r["task_accuracy"]["50"], task_accuracy_25ms=r["task_accuracy"]["25"])


def _nav(job):
    from nsp.nav import network, tasks
    from nsp.nav.cells import cell_table
    path, key, dt = job
    out = tasks.evaluate(network.load(path, cell_table("K2")), "K2", tasks.held_out_cases("K2", key), steps_ms=(dt,))
    return {t: v["passes"][f"{dt:g}ms"][0] for t, v in out["tests"].items()}


def nav(path, args):
    key = read("results/nav/held_out.json")["panels"][args.panel]
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        a, b = pool.map(_nav, [(path, key, dt) for dt in (10., 5.)], chunksize=1)
    passes = {t: min(a[t], b[t]) for t in a}
    return dict(passed=min(passes.values()) >= 15, task_accuracy=passes["G2"] / 20, passes=passes)


def _walk(job):
    from nsp.walk import network
    from nsp.walk.episode import run_trial
    path, case = job
    r = run_trial(network.load(path), case)
    if case["kind"] == "family":
        return case["family"] + " " + case["split"], bool(r["passed"])
    return case["split"], bool(r["valid"] and r["checks"].get("margin") and r["checks"].get("lateral"))


def walk(path, args):
    from nsp.walk import tasks
    groups, trials = {}, {}
    for c in tasks.held_out_cases(read("results/walk/held_out.json")["panel"]):
        groups.setdefault((c["family"], c["split"]), []).append(c)
    jobs = [(path, c) for g in groups.values() for c in g[:args.per_set]]
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        for name, ok in pool.imap(_walk, jobs):
            trials[name] = trials.get(name, "") + str(int(ok))
            print(name, "pass" if ok else "fail", flush=True)
    steering = trials["H4 nominal"]
    return dict(task_accuracy=steering.count("1") / len(steering), trials=trials)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("task", choices=("odor", "nav", "walk"))
    a.add_argument("network", help="path of the trained network")
    a.add_argument("--panel", choices=("gpt", "gemini"), default="gpt")
    a.add_argument("--per-set", type=int, default=1, help="walking: trials of each set, up to 20 (40 for memory)")
    a.add_argument("--jobs", type=int, default=1)
    args = a.parse_args()
    print(json.dumps(dict(odor=odor, nav=nav, walk=walk)[args.task](Path(args.network), args)))


if __name__ == "__main__":
    main()
