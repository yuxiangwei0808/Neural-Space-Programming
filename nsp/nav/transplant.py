"""Move the cue memory of one navigation network into another, without fitting anything.

The memory cells are those a model named from the weights (results/circuits/nav.json). They fall into a part driven by
the "high" cue cell and a part driven by the "low" one. The donor's cells take free places in the recipient, together
with the donor's cue cells, and drive the cells that the recipient's own memory drove, each with the same summed weight
as before.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .cells import cell_table
from .circuits import interneurons
from .network import WEIGHT_MAX, Network, validate

CUES = ("high", "low")

# This recipient waits out a sensor transient with a chain of cells before its memory. The repaired transfer keeps the
# chain, cuts the feedback that made it a memory, and lets the donor's memory drive its first cells.
DELAY = dict(recipient="gpt-6-astra_06", first=dict(high=10, low=36), feedback=((26, 10), (131, 36)))


def _cue_cells():
    index = cell_table("K1")["cue_index"]
    return {c: index[c] for c in CUES}


def module(net, memory):
    """{"high" and "low": dict(cells, outputs, targets {cell: summed weight})}"""
    w, linked = net.w_chem.toarray(), net.w_chem.toarray() != 0
    linked |= net.g_gap.toarray() != 0
    memory = sorted(memory)
    label = connected_components(sparse.csr_matrix(linked[np.ix_(memory, memory)]), directed=False)[1]
    out = {}
    for cue, source in _cue_cells().items():
        driven = {label[i] for i, c in enumerate(memory) if linked[source, c]}
        cells = [c for i, c in enumerate(memory) if label[i] in driven]
        away = w[cells].copy()
        away[:, memory] = 0.
        total = away.sum(axis=0)
        out[cue] = dict(cells=cells, outputs=[c for c, row in zip(cells, away) if row.any()],
                        targets={int(j): float(total[j]) for j in np.flatnonzero(abs(total) > 1e-12)})
    if sorted(out["high"]["cells"] + out["low"]["cells"]) != memory:
        raise ValueError("the memory does not separate into one part per cue")
    return out


def _arrays(net):
    return net.w_chem.toarray(), net.g_gap.toarray(), net.signs.copy(), {k: v.copy() for k, v in net.parameters.items()}


def _clear(w, g, cells):
    for m in (w, g):
        m[cells, :] = 0.
        m[:, cells] = 0.


def _network(w, g, signs, parameters):
    return validate(Network(sparse.csr_matrix(w), sparse.csr_matrix(g), signs, parameters), cell_table("K1"))


def remove(recipient, memory):
    """The recipient without its own memory and with no replacement."""
    w, g, signs, p = _arrays(recipient)
    _clear(w, g, sorted(memory))
    return _network(w, g, signs, p)


def transplant(donor, donor_memory, recipient, recipient_memory, repair=False):
    """The recipient with the donor's memory, or None if it has too few free cells. `repair` is for DELAY only."""
    d, table = module(donor, donor_memory), cell_table("K1")
    w, g, signs, p = _arrays(recipient)
    wd, gd = donor.w_chem.toarray(), donor.g_gap.toarray()
    cue = _cue_cells()
    if repair:
        targets = {c: {DELAY["first"][c]: w[cue[c], DELAY["first"][c]]} for c in CUES}
        for i, j in DELAY["feedback"]:
            w[i, j] = 0.
    else:
        targets = {c: m["targets"] for c, m in module(recipient, recipient_memory).items()}
        _clear(w, g, sorted(recipient_memory))
    used = ((w != 0) | (g != 0)).any(axis=1) | ((w != 0) | (g != 0)).any(axis=0)
    free = [i for i in interneurons(table) if not used[i]]
    place = {}
    for i in sorted(donor_memory):
        slot = next((k for k in free if k not in place.values() and table["fixed_signs"][k] in (0, donor.signs[i])), None)
        if slot is None:
            return None
        place[i] = slot
    for c in cue.values():
        w[c, :] = 0.
        g[c, :] = 0.
        place[c] = c
    for i, k in place.items():
        signs[k] = donor.signs[i]
        for name, v in p.items():
            v[k] = donor.parameters[name][i]
    old, new = list(place), list(place.values())
    w[np.ix_(new, new)], g[np.ix_(new, new)] = wd[np.ix_(old, old)], gd[np.ix_(old, old)]
    for c in CUES:
        for j, total in targets[c].items():
            for i in d[c]["outputs"]:
                w[place[i], j] = np.clip(total / len(d[c]["outputs"]), -WEIGHT_MAX, WEIGHT_MAX)
    return _network(w, g, signs, p)
