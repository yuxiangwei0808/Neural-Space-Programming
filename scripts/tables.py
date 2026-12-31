#!/usr/bin/env python3
"""Summarize NSP and trained baselines from the recorded scores without running simulations.

    python scripts/tables.py          # all six tables
    python scripts/tables.py 1        # only Table 1

Use scripts/rescore.py to check NSP scores. See baselines/ to train and score the baselines.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = dict(odor="Odor learning", nav="2D navigation", walk="Walking")
MODELS = dict(gpt="GPT", gemini="Gemini")


def read(path):
    return json.loads((ROOT / path).read_text())


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def share(values):
    values = [bool(v) for v in values]
    return f"{100 * mean(values):.1f}% ({sum(values)}/{len(values)})"


def percent(value):
    return f"{100 * value + 1e-9:.1f}%"          # 75.25 rounds up


def table_1():
    """Task accuracy and share of networks that pass every requirement"""
    yield "Task", "Method", "Task accuracy", "Full pass"
    with open(ROOT / "networks/index.csv") as f:
        rows = list(csv.DictReader(f))

    for task, title in TASKS.items():
        for model, name in MODELS.items():
            r = [x for x in rows if x["domain"] == task and x["model"].startswith(model)]
            accuracy = percent(mean(float(x["task_accuracy"]) for x in r))
            yield title, f"NSP ({name})", accuracy, share(x["passed"] == "True" for x in r)

        record = read(f"results/baselines/{task}.json")
        runs = record["networks"].values()
        method = record["method"]
        if task == "nav":
            # The same trained networks were scored on two sets of cases.
            for panel, name in MODELS.items():
                scores = [run["panels"][panel] for run in runs]
                yield title, f"{method} ({name} cases)", *baseline_scores(scores)
        else:
            yield title, method, *baseline_scores(runs)


def baseline_scores(runs):
    return percent(mean(r["task_accuracy"] for r in runs)), share(r["passed"] for r in runs)


def table_2():
    """Accuracy of networks asked for one of two rules, scored by both"""
    yield "Rule in the prompt", "Scored by similarity", "Scored by value agreement"
    networks = read("results/rules/held_out.json")["networks"].values()
    for rule, title in (("similarity", "Similarity"), ("value", "Value agreement")):
        r = [x for x in networks if x["rule"] == rule]
        own, other = (percent(mean(x[k] for x in r)) for k in ("accuracy", "other_rule_accuracy"))
        yield (title, own, other) if rule == "similarity" else (title, other, own)


INPUTS = dict(network_only="Network only", network_and_code="Network + code", code_only="Code only")


def table_3():
    """Networks in which both parts that a model named before simulation do what it predicted"""
    yield ("Task", *INPUTS.values())
    for task, title in TASKS.items():
        networks = read(f"results/circuits/{task}.json")["networks"].values()
        yield (title, *(share(x[k]["passed"] for x in networks) for k in INPUTS))


def _edit_rates(task, entry, part):
    """(pairs that worked, eligible pairs, share for the random choices) of one network"""
    r = entry["network_only"][part]
    if task == "odor":
        r = r["50ms"]
    if "H3" in r:
        (stopped, n), (kept, m) = r["H3"], r["H1"]
        r = dict(r, selective=stopped if kept >= .8 * m else 0, eligible=n)
    return r["selective"], r["eligible"], r["random"] if task == "odor" else mean(r["random"])


def table_4():
    """Cases in which an edit changes its target behavior and nothing else"""
    yield "Task", "Memory swap", "Random swap", "Synapse cut", "Random cut"
    for task, title in TASKS.items():
        networks, row = read(f"results/circuits/{task}.json")["networks"].values(), [title]
        for part in ("swap", "cut"):
            rates = [_edit_rates(task, x, part) for x in networks]
            row += [percent(sum(a for a, _, _ in rates) / sum(n for _, n, _ in rates)), percent(mean(x for *_, x in rates))]
        yield row


def table_5():
    """Networks that keep six behaviors and gain a seventh"""
    yield "Method", "Attempts", "Original six", "New rule", "Both"
    record = read("results/edits/held_out.json")
    edits = [e for circuit in record["circuits"].values() for k, e in circuit.items() if k != "unedited"]

    def passes(e, tests):
        return all(n >= 15 for t in tests for n in e["passes"][t].values())

    yield ("NSP edit", "1", share(passes(e, ("F1", "F2", "F3", "F4", "F5", "F6")) for e in edits),
           share(passes(e, ("F7",)) for e in edits), share(e["passed"] for e in edits))
    for attempts, r in zip(("1", "up to 3"), record["rebuilding_from_scratch"].values()):
        yield ("Rebuild", attempts, *(f"{100 * r[k] / r['n']:.1f}% ({r[k]}/{r['n']})" for k in ("original_six", "new_rule",
                                                                                              "passed")))


def table_6():
    """Networks that still pass after their module is replaced by one from another network"""
    yield "Task", "All pairs that fit", "Different models", "After repair"
    for task, title in TASKS.items():
        record = read(f"results/transplant/{task}.json")
        passed = {tuple(k.split(" -> ")): v["passed"] for k, v in record["pairs"].items()}

        def model(name):
            return name.rsplit("_", 1)[0] if task == "walk" else name[:3]

        repaired = [v["passed"] for v in record.get("repaired", {}).values()]
        yield (title, share(passed.values()), share(v for (a, b), v in passed.items() if model(a) != model(b)),
               share(repaired) if repaired else "")


def main():
    wanted = sys.argv[1:] or list("123456")
    for number in wanted:
        table = globals().get(f"table_{number}")
        if table is None:
            sys.exit(__doc__)
        rows = [[str(x) for x in r] for r in table()]
        width = [max(map(len, column)) for column in zip(*rows)]
        print(f"Table {number}. {table.__doc__}\n")
        for i, r in enumerate(rows):
            print("  " + "  ".join(x.ljust(w) for x, w in zip(r, width)).rstrip())
            if not i:
                print("  " + "  ".join("-" * w for w in width))
        print()


if __name__ == "__main__":
    main()
