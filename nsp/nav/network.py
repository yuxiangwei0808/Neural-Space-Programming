"""The navigation network: signed chemical synapses, symmetric gap junctions and six parameters per cell."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse

BOUNDS = dict(tau_m=(20., 250.),       # membrane time constant (ms)
              e_leak=(-75., -35.),     # resting potential (mV)
              theta=(-65., -15.),      # voltage of half-maximal release (mV)
              beta=(.05, .80),         # slope of the release curve (1/mV)
              input_gain=(0., 60.),    # gain on external input, 0 outside the input cells
              bias=(-15., 15.))        # constant current (mV)
WEIGHT_MAX = 50.


@dataclass
class Network:
    w_chem: sparse.csr_matrix   # signed chemical weights, row = source
    g_gap: sparse.csr_matrix    # symmetric nonnegative conductances, zero diagonal
    signs: np.ndarray           # +1 or -1 for every cell
    parameters: dict            # the keys of BOUNDS, one value per cell


def validate(net, cells):
    """Raise ValueError unless the network obeys every limit of the task."""
    n = cells["n"]
    for name, m in (("w_chem", net.w_chem), ("g_gap", net.g_gap)):
        if m.shape != (n, n) or not sparse.isspmatrix_csr(m):
            raise ValueError(f"{name} must be a ({n}, {n}) CSR matrix")
        m.check_format(full_check=True)
        if not m.has_canonical_format or not np.isfinite(m.data).all():
            raise ValueError(f"invalid {name} format or values")
    w, g = net.w_chem, net.g_gap
    if len(w.data) and ((np.abs(w.data) <= 0).any() or (np.abs(w.data) > WEIGHT_MAX).any()):
        raise ValueError(f"chemical synapse magnitudes must lie in (0, {WEIGHT_MAX}]")
    if len(g.data) and ((g.data <= 0).any() or (g.data > WEIGHT_MAX).any()):
        raise ValueError(f"gap junction conductances must lie in (0, {WEIGHT_MAX}]")
    if (g - g.T).nnz > 0 and np.max(np.abs((g - g.T).data)) > 1e-10:
        raise ValueError("g_gap must be symmetric")
    if np.any(g.diagonal() != 0):
        raise ValueError("g_gap diagonal must be zero")
    signs = np.asarray(net.signs, dtype=np.int8)
    if signs.shape != (n,) or not np.isin(signs, (-1, 1)).all():
        raise ValueError(f"signs must be length-{n} in {{-1, +1}}")
    fixed = cells["fixed_signs"]
    if np.any((fixed != 0) & (signs != fixed)):
        raise ValueError("cell-level Dale sign constraint (ACh=+1 / GABA=-1) violated")
    if len(w.data) and not np.array_equal(np.sign(w.data), np.repeat(signs, np.diff(w.indptr))):
        raise ValueError("Dale's law sign mismatch on w_chem")
    if set(net.parameters) != set(BOUNDS):
        raise ValueError("all 6 intrinsic parameter arrays required")
    for k, (lo, hi) in BOUNDS.items():
        a = np.asarray(net.parameters[k], dtype=np.float64)
        if a.shape != (n,) or not np.isfinite(a).all() or (a < lo).any() or (a > hi).any():
            raise ValueError(f"parameter bounds violated: {k}")
    if np.any(net.parameters["input_gain"][~cells["input_mask"]] != 0.):
        raise ValueError("input_gain must be 0 on non-sensory/non-proprioceptive neurons")
    return net


def save(path, net):
    np.savez_compressed(path, w_data=net.w_chem.data, w_indices=net.w_chem.indices, w_indptr=net.w_chem.indptr,
                        g_data=net.g_gap.data, g_indices=net.g_gap.indices, g_indptr=net.g_gap.indptr,
                        signs=net.signs, **{f"p_{k}": np.asarray(v, dtype=np.float64) for k, v in net.parameters.items()})


def load(path, cells):
    n = cells["n"]
    with np.load(path, allow_pickle=False) as z:
        net = Network(sparse.csr_matrix((z["w_data"], z["w_indices"], z["w_indptr"]), shape=(n, n)),
                      sparse.csr_matrix((z["g_data"], z["g_indices"], z["g_indptr"]), shape=(n, n)),
                      z["signs"].astype(np.int8), {k: z[f"p_{k}"].astype(np.float64) for k in BOUNDS})
    return validate(net, cells)


def size(net):
    connected = np.zeros(len(net.signs), dtype=bool)
    for m in (net.w_chem, net.g_gap):
        connected |= (np.diff(m.indptr) > 0) | (np.bincount(m.indices, minlength=len(connected)) > 0)
    return dict(connected_cells=int(connected.sum()), chemical_synapses=int(net.w_chem.nnz),
                gap_junctions=int(net.g_gap.nnz // 2))
