"""The walking network: 1,024 cells that spike or release in a graded way, with signed synapses."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse

N_CELLS = 1024
SYNAPSE_MAX = 100_000
BOUNDS = dict(rest=(-70, -55), reset=(-75, -45), threshold=(-60, -35),   # mV
              tau_m=(5, 80), tau_e=(1, 20), tau_i=(2, 50), tau_a=(30, 500),   # ms
              adapt_jump=(0, 1),        # adaptation, fixed at 0 in this task
              refractory=(1, 5),        # ms
              input_weight=(0, 10),     # conductance added by one sensory event, 0 outside the sensory cells
              graded_gain=(0, 100))     # release rate per mV above threshold for graded cells (1/s/mV)


@dataclass
class Network:
    weights: sparse.csr_matrix   # signed, row = source
    parameters: dict             # the keys of BOUNDS, one value per cell
    kind: np.ndarray             # "spike" or "graded"
    signs: np.ndarray            # +1 or -1
    roles: np.ndarray            # PROPRIO_POS, PROPRIO_VEL, CONTACT, ORN, VISUAL, LEG_MOTOR or INTERNEURON
    channels: np.ndarray         # sensor channel or joint of a cell, -1 for interneurons


def validate(net):
    """Raise ValueError unless the network obeys every limit of the task."""
    n = len(net.kind)
    if not n or net.weights.shape != (n, n) or not sparse.isspmatrix_csr(net.weights):
        raise ValueError("source-major CSR network required")
    w = net.weights
    w.check_format(full_check=True)
    if (not w.has_canonical_format or not np.isfinite(w.data).all() or (w.data == 0).any()
            or (np.abs(w.data) > 10).any()):
        raise ValueError("invalid weights")
    if (np.asarray(net.signs).shape != (n,) or not np.isin(net.signs, [-1, 1]).all()
            or np.asarray(net.roles).shape != (n,) or np.asarray(net.channels).shape != (n,)
            or not np.isin(net.kind, ["spike", "graded"]).all()
            or not np.issubdtype(np.asarray(net.channels).dtype, np.integer)):
        raise ValueError("invalid cell arrays")
    if not np.array_equal(np.sign(w.data), np.repeat(net.signs, np.diff(w.indptr))):
        raise ValueError("Dale sign mismatch")
    for name, (low, high) in BOUNDS.items():
        p = np.asarray(net.parameters[name])
        if p.shape != (n,) or not np.isfinite(p).all() or (p < low).any() or (p > high).any():
            raise ValueError("invalid intrinsic " + name)
    p = net.parameters
    if (p["threshold"] < p["rest"] + 3).any() or (p["reset"] > p["threshold"] - 2).any():
        raise ValueError("inconsistent reset/rest/threshold")
    return net


def save(path, net):
    np.savez_compressed(path, weights=net.weights.data, indices=net.weights.indices, indptr=net.weights.indptr,
                        kind=net.kind, signs=net.signs, roles=net.roles, channels=net.channels,
                        **{k: net.parameters[k] for k in BOUNDS})


def load(path):
    with np.load(path, allow_pickle=False) as z:
        n = len(z["kind"])
        return validate(Network(sparse.csr_matrix((z["weights"], z["indices"], z["indptr"]), shape=(n, n)),
                                {k: z[k].copy() for k in BOUNDS},
                                *(z[k].copy() for k in ("kind", "signs", "roles", "channels"))))


def size(net):
    w = net.weights
    connected = (np.diff(w.indptr) > 0) | (np.bincount(w.indices, minlength=w.shape[0]) > 0)
    return dict(connected_cells=int(connected.sum()), synapses=int(w.nnz),
                graded_cells=int((net.kind == "graded").sum()))
