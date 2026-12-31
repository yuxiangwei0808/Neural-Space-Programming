"""Score odor networks that were asked for one of two decision rules.

Both rules agree on everything except odors in which four of six receptors changed, in context 1:

  similarity  choose when the second-nearest learned odor is far (distance 8, not 6)
  value       choose when the two nearest learned odors have the same current value

Both give the same answer on half of these tests, so a network that follows the other rule scores 50%.
"""
from itertools import product

import numpy as np

from . import stimuli as S
from .network import compile_network
from .scoring import CONTEXT_CONTROLS, FOUR, PASS, STEPS, TIES, choices, matched, run, score_base, trials

RULES = ("similarity", "value")


def _targets(seed, first, mode):
    """(correct side, {rule: choose?}) for every four-receptor test."""
    _, y, agree = S.context_panel(seed, mode, first)
    side = y[:, 1-first::2]
    return side, dict(similarity=np.full(side.shape, mode == "far4"), value=agree[:, ::2].astype(bool))


def score_block(outputs, conditions, seed):
    unchanged, ties = [], []
    decided, right = {r: [] for r in RULES}, {(r, c): [] for r in RULES for c in CONTEXT_CONTROLS}
    for first, mode in product((0, 1), S.ALTERATIONS):
        name = f"context.{mode}.{first}"
        y = conditions[name + ".intact"][1]
        p = choices(outputs[name + ".intact"][:, 2:])
        if mode in TIES:
            ties.append((p[y == -1] == -1).mean())
        elif mode not in FOUR:
            unchanged.append(p == y)
        else:
            side, choose = _targets(seed, first, mode)
            for r, c in product(RULES, CONTEXT_CONTROLS):
                p = choices(outputs[f"{name}.{c}"][:, 2:])
                hit = (p[:, first::2] == -1) & (p[:, 1-first::2] == np.where(choose[r], side, -1))
                right[r, c].append(hit)
                if c == "intact":
                    decided[r].append(hit)
    return dict(unchanged=int(matched(np.hstack(unchanged)).sum()), declined_ties=float(min(ties)),
                joint={r: int(matched(np.hstack(unchanged + decided[r])).sum()) for r in RULES},
                right={f"{r}.{c}": [int(np.sum(v)), int(np.size(v))] for (r, c), v in right.items()})


def evaluate(spec, seeds, steps=STEPS, conditions=None, backend=None):
    """{rule: {passed, accuracy at 50 ms, accuracy with the context port silent or inverted}} for one network."""
    net = compile_network(spec)
    conditions = conditions or [trials(seeds, block) for block in (0, 1)]
    blocks, learning = {}, True
    for block, ms in product((0, 1), steps):
        outputs = run(net, conditions[block], ms, backend)
        learning &= score_base(outputs, conditions[block])["passed"]
        blocks[block, ms] = score_block(outputs, conditions[block], seeds[block])
    common = (learning and min(b["declined_ties"] for b in blocks.values()) >= .75
              and min(b["unchanged"] for b in blocks.values()) >= PASS)

    def accuracy(rule, control):
        n = [blocks[b, 50]["right"][f"{rule}.{control}"] for b in (0, 1)]
        return sum(x[0] for x in n) / sum(x[1] for x in n)

    return {r: dict(passed=bool(common and min(b["joint"][r] for b in blocks.values()) >= PASS),
                    accuracy=accuracy(r, "intact"), context_removed=accuracy(r, "remove"),
                    context_flipped=accuracy(r, "flip")) for r in RULES}
