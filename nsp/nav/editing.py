"""Add a behavior to an existing navigation network by editing its weights.

The starting networks pass F1 to F6 at the one-cue level (K1). The new requirement F7 shows a second, opposite cue
during the delay: a flash of 0.15 to 0.45 s must be ignored, and a cue of 2.5 to 3.5 s must overwrite the memory, in
both directions. An edit is a JSON object with `neuron_edits` (all parameters of a cell), `chem_edits` and
`gap_edits` (new strength of a connection, 0 deletes it). It may touch at most 24 cells and 64 connections and may
not change the sign of a cell that is already connected.
"""
import math

import numpy as np
from scipy import sparse

from . import tasks as T
from .cells import cell_table
from .network import BOUNDS, WEIGHT_MAX, Network, validate
from .simulator import CUE_S, compound_episode, run_batch

LEVEL = "K1"
MAX_CELLS, MAX_CONNECTIONS = 24, 64
EPS = 1e-12


def _connected(net):
    on = np.zeros(len(net.signs), dtype=bool)
    for m in (net.w_chem, net.g_gap):
        on |= (np.diff(m.indptr) > 0) | (np.bincount(m.indices, minlength=len(on)) > 0)
    return on


def listing(net, cells=None):
    """The network as the model saw it: every cell's parameters and every connection, without any code."""
    names, p = (cells or cell_table(LEVEL))["names"], net.parameters
    keys = ("tau_m", "e_leak", "theta", "beta", "input_gain", "bias")
    w, g = net.w_chem.tocoo(), sparse.triu(net.g_gap, 1).tocoo()
    chem, gap = sorted(zip(w.row, w.col, w.data)), sorted(zip(g.row, g.col, g.data))
    out = ["CELL PARAMETERS (index name sign " + " ".join(keys) + "):"]
    out += [f"{i} {names[i]} {int(net.signs[i])} " + " ".join(f"{float(p[k][i]):.6g}" for k in keys)
            for i in range(len(names))]
    out += [f"CONNECTIONS: {len(chem)} chemical, {len(gap)} gap pairs; all listed", "CHEMICAL (pre -> post signed_weight):"]
    out += [f"{a} {names[a]} -> {b} {names[b]} {x:.6g}" for a, b, x in chem]
    out += ["GAP (i -- j conductance):"] + [f"{a} {names[a]} -- {b} {names[b]} {x:.6g}" for a, b, x in gap]
    return "\n".join(out)


def _number(x, lo, hi, what):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not lo - EPS <= x <= hi + EPS:
        raise ValueError(f"{what}={x} must be a number in [{lo}, {hi}]")
    return float(x)


def _cell(x, n, what):
    if isinstance(x, bool) or not isinstance(x, int) or not 0 <= x < n:
        raise ValueError(f"{what}={x} must be a cell index in 0..{n - 1}")
    return x


def apply_edit(net, edit, cells=None):
    """Return (edited network, summary); ValueError if the edit breaks a limit or changes nothing it lists."""
    cells = cells or cell_table(LEVEL)
    n, connected = cells["n"], _connected(net)
    signs, p = net.signs.copy(), {k: net.parameters[k].copy() for k in BOUNDS}
    w0, g0 = net.w_chem.toarray(), net.g_gap.toarray()
    w, g = w0.copy(), g0.copy()
    touched, seen = set(), set()

    def once(key):
        if key in seen:
            raise ValueError(f"duplicate edit {key}")
        seen.add(key)

    for e in edit["neuron_edits"]:
        i, s = _cell(e["idx"], n, "idx"), e["sign"]
        once(("cell", i))
        if s not in (-1, 1) or (cells["fixed_signs"][i] and s != cells["fixed_signs"][i]):
            raise ValueError(f"cell {i} cannot have sign {s}")
        if connected[i] and s != signs[i]:
            raise ValueError(f"cell {i} is connected, so its sign is frozen")
        changed = s != signs[i]
        signs[i] = s
        for k, (lo, hi) in BOUNDS.items():
            x = _number(e[k], lo, hi, f"cell {i} {k}")
            if k == "input_gain" and not cells["input_mask"][i] and abs(x) > EPS:
                raise ValueError(f"cell {i} takes no external input; input_gain must be 0")
            changed |= abs(x - net.parameters[k][i]) > EPS
            p[k][i] = x
        if not changed:
            raise ValueError(f"edit of cell {i} changes nothing")
        touched.add(i)
    for kind, a, b, strength, m, m0 in [("chem", "src", "dst", "weight", w, w0), ("gap", "u", "v", "conductance", g, g0)]:
        for e in edit[kind + "_edits"]:
            i, j = _cell(e[a], n, a), _cell(e[b], n, b)
            if i == j:
                raise ValueError("self-loops are not allowed")
            if kind == "gap":
                i, j = min(i, j), max(i, j)
            once((kind, i, j))
            x = _number(e[strength], 0., WEIGHT_MAX, strength)
            x = float(signs[i]) * x if kind == "chem" and x else x
            if abs(x - m0[i, j]) <= EPS:
                raise ValueError(f"{kind} edit ({i}, {j}) changes nothing")
            m[i, j] = x
            if kind == "gap":
                m[j, i] = x
    pairs = [(int(a), int(b)) for a, b in np.argwhere(abs(w - w0) > EPS)]
    pairs += [(int(a), int(b)) for a, b in np.argwhere(np.triu(abs(g - g0) > EPS, 1))]
    touched |= {i for pair in pairs for i in pair}
    if not touched or len(touched) > MAX_CELLS or len(pairs) > MAX_CONNECTIONS:
        raise ValueError(f"edit touches {len(touched)} cells and {len(pairs)} connections; "
                         f"the limits are {MAX_CELLS} and {MAX_CONNECTIONS}")
    mats = [sparse.csr_matrix(m) for m in (w, g)]
    for m in mats:
        m.eliminate_zeros()
        m.sort_indices()
    return validate(Network(*mats, signs, p), cells), dict(cells=len(touched), connections=len(pairs))


# ------------------------------------------------------------------------------------------------------ tests
def held_out_cases():
    """20 cases for each of F1 to F7."""
    tag = "spec_revision_v1|sealed|"
    out = [c for t in T.LEVEL_TESTS[LEVEL]
           for c in T.make_cases(t, T.seed_from(tag + t), T.N_HELD_OUT, f"sr_sealed_{t}")]
    rng = np.random.default_rng(T.seed_from(tag + "F7|timing"))
    for c in T.make_cases("F3", T.seed_from(tag + "F7|geometry"), T.N_HELD_OUT, "sr_sealed_F7"):
        onset, flash, cue = (round(int(rng.integers(lo, hi + 1)) * .01, 2) for lo, hi in ((600, 1200), (15, 45), (250, 350)))
        out.append(dict(c, family="F7", onset_s=onset, dist_s=flash, over_s=cue))
    return out


def _f7_episodes(case):
    """{name: (episode, concentration it must end at)}."""
    out = {}
    for first, second in (("high", "low"), ("low", "high")):
        for kind, length, goal in (("dist", case["dist_s"], first), ("over", case["over_s"], second)):
            e = compound_episode(f"{case['id']}:{kind}_{first}", cue=first, heading_offset=case["heading_offset_rad"],
                                 release_angle=case["release_angle_rad"], noise_seed=case["noise_seed"])
            e["cues"] = [(0., CUE_S, first), (case["onset_s"], round(case["onset_s"] + length, 2), second)]
            out[f"{kind}_{first}"] = (e, goal)
    return out


def evaluate(net, cases=None, steps_ms=T.STEPS_MS):
    """As `tasks.evaluate`, with F7 added."""
    cases = cases or held_out_cases()
    out = T.evaluate(net, LEVEL, [c for c in cases if c["family"] != "F7"], steps_ms)
    new = [c for c in cases if c["family"] == "F7"]
    counts = {}
    for dt in steps_ms:
        jobs = [(c["id"], name, e, goal) for c in new for name, (e, goal) in _f7_episodes(c).items()]
        rows = {c["id"]: {} for c in new}
        for i in range(0, len(jobs), 32):
            part = jobs[i:i+32]
            tr = run_batch(net, cell_table(LEVEL), [j[2] for j in part], dt_ms=dt)
            for b, (cid, name, _, goal) in enumerate(part):
                trace = dict(c=tr["c"][:, b], r=tr["r"][:, b], ts=tr["ts"])
                rows[cid][name] = T._reached(trace, goal)
        out["cases"][f"{dt:g}ms"].update(rows)
        counts[f"{dt:g}ms"] = [sum(all(r.values()) for r in rows.values()), len(new)]
    out["tests"]["F7"] = dict(name="delay cue", passes=counts, passed=all(4 * k >= 3 * m for k, m in counts.values()))
    out["original_behaviors"] = out["passed"]
    out["passed"] = bool(out["passed"] and out["tests"]["F7"]["passed"])
    return out
