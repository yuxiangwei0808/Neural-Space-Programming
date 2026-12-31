"""Build a network from wiring code, or score a network on newly drawn test cases.

    python -m nsp build nav my_code.py -o my_network.npz
    python -m nsp score nav my_network.npz --jobs 4

Change --key to draw different cases. The paper's own cases are used by scripts/rescore.py.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

LEVELS = ("K0", "K1", "K2", "K3")


def build(domain, source, out, level):
    if domain == "odor":
        from .odor import network, sandbox
        spec = sandbox.build(source)
        Path(out).write_text(json.dumps(spec, separators=(",", ":")))
        return network.size(network.compile_network(spec))
    if domain == "nav":
        from .nav import network, sandbox
        net = sandbox.build(source, level)
    else:
        from .walk import network, sandbox
        net = sandbox.build(source)
    network.save(out, net)
    return network.size(net)


def _nav(job):
    from .nav import network, tasks
    from .nav.cells import cell_table
    path, level, key, test, dt = job
    cases = [c for c in tasks.held_out_cases(level, key) if c["family"] == test]
    out = tasks.evaluate(network.load(path, cell_table(level)), level, cases, steps_ms=(dt,))
    return test, f"{dt:g} ms", out["tests"][test]["passes"][f"{dt:g}ms"]


def _walk(job):
    from .walk import network
    from .walk.episode import run_trial
    path, case = job
    result = run_trial(network.load(path), case)
    return dict(result, **{k: case[k] for k in ("id", "kind", "family", "split")})


def score(domain, path, key, level, jobs, per_set):
    if domain == "odor":
        from .odor import scoring
        digest = hashlib.sha256(key.encode()).digest()
        seeds = [int.from_bytes(digest[8*i:8*i+8], "little") >> 1 for i in range(4)]
        out = scoring.evaluate(json.loads(Path(path).read_text()), seeds)
        del out["blocks"]
        return out
    with mp.get_context("spawn").Pool(jobs) as pool:
        if domain == "nav":
            from .nav import tasks
            tests = {}
            work = [(path, level, key, t, dt) for t in tasks.LEVEL_TESTS[level] for dt in tasks.STEPS_MS]
            for test, dt, (k, n) in pool.imap(_nav, work):
                tests.setdefault(test, dict(name=tasks.NAMES[test]))[dt] = f"{k}/{n}"
                print(test, dt, f"{k}/{n}", flush=True)
            return tests
        from .walk import tasks
        count, cases = {}, []
        for c in tasks.held_out_cases(key):
            group = (c["family"], c["split"])
            count[group] = count.get(group, 0) + 1
            if count[group] <= per_set:
                cases.append(c)
        rows = []
        for r in pool.imap(_walk, [(path, c) for c in cases]):
            rows.append(r)
            print(r["id"], "pass" if r["passed"] else "fail", flush=True)
        return tasks.summarize(rows)


def main():
    ap = argparse.ArgumentParser(prog="nsp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    b, s = sub.add_parser("build"), sub.add_parser("score")
    for p in (b, s):
        p.add_argument("domain", choices=("odor", "nav", "walk"))
        p.add_argument("path")
        p.add_argument("--level", default="K2", choices=LEVELS, help="navigation level (default K2)")
    b.add_argument("-o", "--out", required=True)
    s.add_argument("--key", default="demo", help="any text; it seeds the test cases")
    s.add_argument("--jobs", type=int, default=1)
    s.add_argument("--per-set", type=int, default=1, help="walking: trials from each of the 14 test sets. 40 runs all 320, which the final "
                   "pass or fail needs. The reset trials erase the memory, so failing them is correct")
    a = ap.parse_args()
    if a.command == "build":
        print(json.dumps(build(a.domain, Path(a.path).read_text(), a.out, a.level)))
    else:
        print(json.dumps(score(a.domain, a.path, a.key, a.level, a.jobs, a.per_set), indent=1))

