"""Score an odor-learning network on the full specification.

A choice counts only if one output exceeds the other by at least 0.05. A network passes the specification when, on
two sets of odors and at both time steps:

  1. learning, reversal and altered-odor tests all pass on at least 48 of 64 matched episode pairs, and removing
     the outcome, blocking its update, swapping its sign or erasing the activity each drops the pass count to 0;
  2. all context tests pass jointly on at least 48 of 64 matched pairs;
  3. it declines at least 75% of ties between memories of conflicting value.
"""
from itertools import product

import numpy as np

from . import stimuli as S
from .network import compile_network, simulate, without_context_port

STEPS = (50, 25)
MARGIN = .05
PASS = 48
BASE = ("standard", "shift")
CORE = ("intact", "omit", "insert", "mixed", "repeat", "switch")
TRANSFER = ("replace", "double")
CHECKS = ("no_outcome", "no_update", "swap", "erase")
FOUR = ("far4", "near4")                 # four receptors changed, the learned odor still the closest
TIES = ("tie", "tie4")
CONTEXT_CONTROLS = ("intact", "flip", "remove")


def choices(out):
    """0 left, 1 right, -1 declined."""
    delta = out[..., 1] - out[..., 0]
    return np.where(abs(delta) < MARGIN, -1, (delta > 0).astype(int))


def matched(hit):
    """Matched pairs (64) in which every listed answer is right on both the reversed and the unreversed episode."""
    return hit.all(1).reshape(S.WORLDS, 2, 2, 2, 2).all(3).reshape(64)


def base_trials(seeds, block):
    """The learning tests of one set of odors: {name: (events, answers)}."""
    out = {}
    for mode in (*BASE, *CORE, *TRANSFER):
        events, y, _ = S.base_case(seeds[block + 2 * (mode in TRANSFER)], mode)
        out[f"base.{mode}.intact"] = (events, y)
        if mode in BASE:
            for control in CHECKS:
                out[f"base.{mode}.{control}"] = (events, y)
    return out


def trials(seeds, block):
    """All test conditions of one set of odors: {name: (events, answers)}."""
    out = base_trials(seeds, block)
    seed = seeds[block]
    for first, mode in product((0, 1), S.ALTERATIONS):
        for control in CONTEXT_CONTROLS if mode in FOUR else ("intact",):
            events, labels, _ = S.context_panel(seed, mode, first, control)
            out[f"context.{mode}.{first}.{control}"] = (events, labels)
    return out


def run(net, conditions, ms, backend=None):
    """{name: output rates} for every condition; the context port is used only in the context tests."""
    base = without_context_port(net)
    result = {}
    for name, (events, _) in conditions.items():
        control = name.split(".")[-1] if name.startswith("base.") else "intact"
        result[name] = simulate(net if name.startswith("context.") else base, events, ms, control, backend)
    return result


def score_base(outputs, conditions):
    """Requirement 1 on one set of odors at one time step."""
    masks, before = {}, {}
    for mode in (*BASE, *CORE, *TRANSFER):
        name = f"base.{mode}.intact"
        hit = choices(outputs[name]) == conditions[name][1]
        start = 0 if mode in ("repeat", "switch") else 2
        masks[mode] = matched(hit[:, start:])
        before[mode] = int(hit[:, :2].sum()) if start else 0
    controls = {f"{mode}.{c}": int(matched((choices(outputs[f"base.{mode}.{c}"]) ==
                                            conditions[f"base.{mode}.{c}"][1])[:, 2:]).sum())
                for mode, c in product(BASE, CHECKS)}
    joint = int(np.logical_and.reduce([masks[m] for m in CORE]).sum())
    clean = int(np.logical_and.reduce([masks[m] for m in ("intact", "repeat", "switch")]).sum())
    passes = {m: int(v.sum()) for m, v in masks.items()}
    ok = (not any(controls.values()) and max(before.values()) <= 128 and all(passes[m] >= PASS for m in BASE)
          and clean >= PASS and joint >= PASS)
    return dict(passes=passes, joint=joint, controls=controls, passed=bool(ok))


def score_context(outputs, conditions):
    """Requirements 2 and 3, and the paired context measure, on one set of odors at one time step."""
    joint, ties, paired = [], [], {c: [0, 0] for c in CONTEXT_CONTROLS}
    for first, mode in product((0, 1), S.ALTERATIONS):
        for control in CONTEXT_CONTROLS if mode in FOUR else ("intact",):
            name = f"context.{mode}.{first}.{control}"
            y = conditions[name][1]
            p = choices(outputs[name][:, 2:])
            hit = (p == y) & (y != -2)
            if mode in TIES:
                ties.append(hit.sum() / (y != -2).sum())
            elif control == "intact":
                joint.append(hit)
            if mode in FOUR:
                right = y[:, 1-first::2]
                both = (p[:, first::2] == -1) & (p[:, 1-first::2] == right)
                paired[control][0] += int(both.sum())
                paired[control][1] += int(right.size)
    joint = int(matched(np.hstack(joint)).sum())
    return dict(joint=joint, declined_ties=float(min(ties)), paired=paired,
                passed=bool(joint >= PASS and min(ties) >= .75))


def evaluate(spec, seeds, steps=STEPS, conditions=None, backend=None):
    """Score one network dictionary. `seeds` holds four integers: two for the main tests, two for transfer tests."""
    net = compile_network(spec)
    conditions = conditions or [trials(seeds, block) for block in (0, 1)]
    blocks = {}
    for block, ms in product((0, 1), steps):
        outputs = run(net, conditions[block], ms, backend)
        blocks[f"{block}-{ms}"] = dict(base=score_base(outputs, conditions[block]),
                                       context=score_context(outputs, conditions[block]))
    learning = all(b["base"]["passed"] for b in blocks.values())
    joint = min(b["context"]["joint"] for b in blocks.values())
    ties = min(b["context"]["declined_ties"] for b in blocks.values())

    def accuracy(control, ms):
        pairs = [blocks[f"{b}-{ms}"]["context"]["paired"][control] for b in (0, 1)]
        return sum(p[0] for p in pairs) / sum(p[1] for p in pairs)

    return dict(passed=bool(learning and joint >= PASS and ties >= .75), learning=learning, context_joint=joint,
                declined_ties=ties, task_accuracy={str(ms): accuracy("intact", ms) for ms in steps},
                context_removed={str(ms): accuracy("remove", ms) for ms in steps},
                context_flipped={str(ms): accuracy("flip", ms) for ms in steps}, blocks=blocks)
