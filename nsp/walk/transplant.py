"""Move the circuit that stops a walker under threat from one network into another, without fitting anything.

The module is every interneuron that the visual cells drive. The donor's module takes free places in the recipient and
the donor's visual cells feed it. Its outputs drive the cells that the recipient's own module drove, each with the same
summed weight as before.
"""
import numpy as np

from .network import Network, validate

WEIGHT_MAX = 10.


def module(net):
    w = net.weights
    visual = np.flatnonzero(net.roles == "VISUAL").tolist()
    cells = sorted({int(j) for i in visual for j in w[i].indices})
    out = dict(visual=visual, cells=cells)
    for name, sign in (("inhibitory", -1), ("excitatory", 1)):
        members = [i for i in cells if net.signs[i] == sign]
        targets = {}
        for i in members:
            for j, x in zip(w[i].indices.tolist(), w[i].data.tolist()):
                if j not in cells:
                    targets[j] = targets.get(j, 0.) + x
        out[name], out[name + "_targets"] = members, targets
    return out


def _copy(net):
    return Network(net.weights.tolil(copy=True), {k: v.copy() for k, v in net.parameters.items()}, net.kind.copy(),
                   net.signs.copy(), net.roles, net.channels)


def _finish(net):
    net.weights = net.weights.tocsr()
    net.weights.eliminate_zeros()
    return validate(net)


def _clear(net, cells):
    for i in cells:
        net.weights[i, :] = 0.
        net.weights[:, i] = 0.


def remove(recipient):
    """The recipient without its own module and with no replacement."""
    new = _copy(recipient)
    _clear(new, module(recipient)["cells"])
    return _finish(new)


def transplant(donor, recipient):
    """The recipient with the donor's module, or None if the two do not fit: too few free places, or a recipient that
    needs excitatory stop cells and a donor without them."""
    d, r = module(donor), module(recipient)
    groups = ["inhibitory"] + (["excitatory"] if r["excitatory"] else [])
    moved = [i for g in groups for i in d[g]]
    w = recipient.weights
    wired = (np.diff(w.indptr) > 0) | (np.bincount(w.indices, minlength=w.shape[0]) > 0)
    free = sorted(set(np.flatnonzero((recipient.roles == "INTERNEURON") & ~wired).tolist()) | set(r["cells"]))
    if not all(d[g] for g in groups) or len(moved) > len(free):
        return None
    new, place = _copy(recipient), dict(zip(moved, free))
    _clear(new, r["cells"])
    for i in r["visual"]:
        new.weights[i, :] = 0.
    for old, i in [(i, i) for i in d["visual"]] + list(place.items()):
        new.kind[i], new.signs[i] = donor.kind[old], donor.signs[old]
        for k, v in new.parameters.items():
            v[i] = donor.parameters[k][old]
    for old, i in place.items():
        for v in d["visual"]:
            if donor.weights[v, old]:
                new.weights[v, i] = donor.weights[v, old]
    for g in groups:
        for j, total in r[g + "_targets"].items():
            for old in d[g]:
                new.weights[place[old], j] = float(np.clip(total / len(d[g]), -WEIGHT_MAX, WEIGHT_MAX))
    return _finish(new)
