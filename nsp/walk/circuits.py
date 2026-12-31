"""Check a prediction about which part of a walking network holds the cue and which part stops it under threat.

A model that sees only the weights names two things (prompts/read_walking.txt):

  cells     the interneurons that hold the cue. Exchanging their state at 5 s between two trials that differ only in
            the cue must send both walkers to the other goal, still upright and still stopping for the threat (H4).
  synapses  the internal synapses that stop the walker, as blocks [from cells, to cells]. Without them it must no
            longer stop for a threat (H3) and must still walk (H1).

The first holds if it works on at least 80% of the eligible pairs of trials and on 30 points more than 8 random choices
of the same size and cell types. The second needs 80% of the trials of both tests and the same margin.
"""
import numpy as np

from .episode import run_trial
from .network import Network, validate

SWAP_S = 5.
N_RANDOM = 8
SEEDS = dict(cells=20261222, synapses=20261223)
FIRST_INNER = 234                          # cells below are sensory


def swap_pair(net, case, cells):
    """(eligible?, worked?) for one H4 trial and its copy with the opposite cue."""
    pair = [dict(case, context=c) for c in (0, 1)]
    intact = [run_trial(net, c, state_at_s=SWAP_S) for c in pair]
    if not all(r["passed"] for r in intact):
        return False, False
    mixed = [run_trial(net, c, transplant=(SWAP_S, other["state"], cells)) for c, other in zip(pair, intact[::-1])]
    return True, all(r["valid"] and r["passed_as_other_goal"] for r in mixed)


def without(net, synapses):
    w = net.weights.tolil(copy=True)
    for i, j in pairs(synapses):
        w[i, j] = 0.
    w = w.tocsr()
    w.eliminate_zeros()
    return validate(Network(w, net.parameters, net.kind, net.signs, net.roles, net.channels))


def pairs(blocks):
    return [(i, j) for source, target in blocks for i in source for j in target]


def cut_trial(net, case):
    """One H3 or H1 trial of a network without the predicted synapses: did it walk through the threat (H3), or simply
    walk (H1)?"""
    r = run_trial(net, case)
    if case["family"] == "H1":
        return r["passed"]
    c = r["checks"]
    return bool(r["valid"] and c["posture"] and c["joint_limits"] and r["metrics"]["pre_speed_mm_s"] >= .5
                and not c["stop"])


# ------------------------------------------------------------------------------------------------------ controls
def random_cells(net, cells, n=N_RANDOM):
    """n sets of random wired interneurons with the kinds and signs of `cells`."""
    w = net.weights
    wired = (np.diff(w.indptr) > 0) | (np.bincount(w.indices, minlength=w.shape[0]) > 0)
    free = [int(i) for i in np.flatnonzero((net.roles == "INTERNEURON") & wired)]

    def kind(i):
        return str(net.kind[i]), int(net.signs[i])

    rng, out = np.random.default_rng(SEEDS["cells"]), []
    for _ in range(n):
        chosen = []
        for k in sorted({kind(c) for c in cells}):
            size = sum(kind(c) == k for c in cells)
            pool = [i for i in free if kind(i) == k and i not in chosen]
            picks = rng.choice(pool, size=size, replace=False).tolist() if len(pool) >= size else pool
            if len(picks) < size:
                rest = [i for i in free if i not in chosen and i not in picks]
                picks = picks + rng.choice(rest, size=size - len(picks), replace=False).tolist()
            chosen += picks
        out.append(sorted(int(i) for i in chosen))
    return out


def random_synapses(net, blocks, n=N_RANDOM):
    """n sets of random synapses from interneurons, matched in sign and in the role of their target, as blocks."""
    inner = net.roles == "INTERNEURON"
    sources, targets = net.weights.nonzero()
    group, every = {}, []
    for i, j, x in zip(sources.tolist(), targets.tolist(), net.weights.data.tolist()):
        if inner[i] and j >= FIRST_INNER:
            group.setdefault(("INTER" if inner[j] else "MOTOR", 1 if x > 0 else -1), []).append((i, j))
            every.append((i, j))
    need = {}
    for i, j in pairs(blocks):
        k = ("INTER" if inner[j] else "MOTOR", 1 if net.signs[i] > 0 else -1)
        need[k] = need.get(k, 0) + 1
    rng, out = np.random.default_rng(SEEDS["synapses"]), []
    for _ in range(n):
        chosen = []
        for k, size in sorted(need.items()):
            pool = group.get(k, [])
            if len(pool) >= size:
                chosen += [pool[i] for i in rng.choice(len(pool), size=size, replace=False)]
            else:
                chosen += pool + [every[i] for i in rng.choice(len(every), size=min(size - len(pool), len(every)),
                                                               replace=False)]
        out.append([[[i], [j]] for i, j in chosen])
    return out
