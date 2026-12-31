"""Check a prediction about which part of an odor network holds a preference and which part reverses it.

A model that sees only the weights names two things (prompts/read_odor.txt):

  cells     the neurons that hold the learned preference. Two matched episodes are identical until one of them
            reverses the first pair of odors. Exchanging these rates before the last queries must exchange the choice
            for that pair in both episodes and change no other answer.
  synapses  the internal synapses that reverse a preference. Without them the network must still learn and remember,
            and must no longer reverse.

Each prediction is compared with 16 random choices of the same size and cell types. It holds if it works on at least
80% of the eligible pairs (those the intact network answers correctly) and on 30 points more than the random ones.
"""
import hashlib
from collections import Counter

import numpy as np

from . import stimuli as S
from .network import compile_network, simulate
from .scoring import choices

KEPT = np.flatnonzero(np.arange(S.BATCH) % 4 < 2)     # episodes in which the first pair keeps its value
REVERSED = KEPT + 2                                   # their copies in which it reverses
FIRST = [4, 5]                                        # answers about the first pair at the end
N_RANDOM, MIN_ELIGIBLE = 16, 32


def panel(seed):
    """Unaltered odors, and odors with four of six receptors changed, each asked in both contexts."""
    return [S.context_panel(seed, mode, 0)[:2] for mode in ("intact", "near4")]


def _both(ok):
    return ok[KEPT] & ok[REVERSED]


def swap(net, tests, cells, ms):
    """(64,) Did exchanging `cells` exchange the preference for the first pair, and nothing else? No cells: is the
    pair eligible?"""
    good = True
    for events, y in tests:
        want = y.copy()
        if len(cells):
            want[np.ix_(KEPT, FIRST)], want[np.ix_(REVERSED, FIRST)] = y[np.ix_(REVERSED, FIRST)], y[np.ix_(KEPT, FIRST)]
        out = simulate(net, events, ms, swap=(cells, KEPT, REVERSED) if len(cells) else None)
        good = good & _both((choices(out[:, 2:]) == want)[:, 4:].all(1))
    return good


def cut(spec, tests, synapses, ms):
    """(64,) Did removing `synapses` stop the reversal, and nothing else? No synapses: is the pair eligible?"""
    gone = {tuple(e) for e in synapses}
    net = compile_network(dict(spec, synapses=[e for e in spec["synapses"] if (e[0], e[1]) not in gone]))
    events, y = tests[0]
    right = (choices(simulate(net, events, ms)[:, 2:]) == y)[:, [0, 2, 4, 6]]
    if len(synapses):
        right[REVERSED, 2] ^= True
    return _both(right.all(1))


# ------------------------------------------------------------------------------------------------------ controls
def _rng(which, seed, key, choice, ms):
    tag = f"{which}|{seed}|{key}|{choice}|{ms}"
    return np.random.default_rng(int(hashlib.sha256(tag.encode()).hexdigest()[:16], 16))


def random_cells(spec, cells, rng):
    """As many random cells of each type, never an output."""
    kind = [c["type"] for c in spec["neurons"]]
    out = []
    for t, n in sorted(Counter(kind[c] for c in cells).items()):
        pool = [i for i, k in enumerate(kind) if k == t and i not in spec["outputs"]]
        out += rng.choice(pool, size=n, replace=False).tolist()
    return sorted(out)


def random_synapses(spec, synapses, rng):
    """As many random synapses between the same types of cells."""
    kind = [c["type"] for c in spec["neurons"]]
    out = []
    for t, n in sorted(Counter((kind[a], kind[b]) for a, b in synapses).items()):
        pool = [(a, b) for a, b, _ in spec["synapses"] if a != b and (kind[a], kind[b]) == t]
        out += [pool[i] for i in rng.choice(len(pool), size=n, replace=False)]
    return out


# ------------------------------------------------------------------------------------------------------ evaluation
def evaluate(spec, cells, synapses, seed, key="", steps=(50, 25), n_random=N_RANDOM):
    """{"swap" and "cut": {time step: pairs that worked, eligible pairs, mean share of the random choices}, "passed"}"""
    net, tests = compile_network(spec), panel(seed)
    cells = tuple(sorted(cells))
    synapses = tuple(sorted(map(tuple, synapses)))
    out = dict(swap={}, cut={})
    for ms in steps:
        for name, test, system, choice, draw, tag in (("swap", swap, net, cells, random_cells, "p1"),
                                                      ("cut", cut, spec, synapses, random_synapses, "p2")):
            eligible, rng = test(system, tests, (), ms), _rng(tag, seed, key, choice, ms)
            n = max(1, int(eligible.sum()))
            controls = [draw(spec, choice, rng) for _ in range(n_random)]
            random = [int((test(system, tests, c, ms) & eligible).sum()) / n for c in controls]
            out[name][f"{ms}ms"] = dict(selective=int((test(system, tests, choice, ms) & eligible).sum()),
                                        eligible=int(eligible.sum()),
                                        random=round(float(np.mean(random)), 6) if random else None)
    first = [out[k][f"{steps[0]}ms"] for k in ("swap", "cut")]
    out["passed"] = all(supported(r["selective"], r["eligible"], r["random"] or 0., MIN_ELIGIBLE) for r in first)
    return out


def supported(selective, eligible, random, minimum):
    """The rule for a prediction in all three domains."""
    return bool(eligible >= minimum and selective >= .8 * eligible and selective / eligible - random >= .3)
