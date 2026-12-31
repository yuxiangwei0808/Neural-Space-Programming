"""Run walking wiring code and return the network it builds.

The same language rules as navigation apply. The code runs in two separate processes that must agree byte for byte.
"""
import json
import os
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import sparse

from ..nav.sandbox import MAX_BYTES, execute, inspect_source
from .body import DATA, interface
from .network import BOUNDS, N_CELLS, SYNAPSE_MAX, Network, validate

KEYS = ("kind", "signs", "parameters", "sources", "destinations", "weights")
ROLES = dict(joint_angles_rad="PROPRIO_POS", joint_velocities_rad_s="PROPRIO_VEL", foot_contact="CONTACT",
             odor_intensity="ORN", visual_intensity="VISUAL")
MAX_LINES = 50_000_000
CPU_SECONDS, MEMORY_GIB = 600, 6


def make_context():
    """What the wiring code receives: the cell-to-body interface, body geometry and parameter limits, read-only."""
    spec, a = interface()
    with np.load(DATA / "geometry.npz", allow_pickle=False) as z:
        geometry = {k: z[k].copy() for k in z.files}
    sensors, pools, odors = spec["sensory_records"], spec["motor_pools"], a["odor_profiles"]
    sensory = np.array([r["index"] for r in sensors], dtype=np.int64)
    motor = np.array([i for p in pools for i in p["indices"]], dtype=np.int64)
    context = dict(
        n=N_CELLS, idx_sensory=sensory, idx_motor=motor,
        idx_interneurons=np.setdiff1d(np.arange(N_CELLS), np.r_[sensory, motor]).astype(np.int64),
        sensory_field=tuple(r["field"] for r in sensors), sensory_label=tuple(r["group"] for r in sensors),
        sensory_local_index=np.array([r["local_index"] for r in sensors], dtype=np.int64),
        sensory_offset_hz=np.array([r["offset_hz"] for r in sensors], dtype=np.float64),
        sensory_coefficient=np.array([r["coefficient"] for r in sensors], dtype=np.float64),
        sensory_max_hz=np.array([r["maximum_hz"] for r in sensors], dtype=np.float64),
        motor_pool_cells=np.array([p["indices"] for p in pools], dtype=np.int64),
        motor_pool_actuator=np.array([p["actuator"] for p in pools], dtype=np.int64),
        motor_pool_sign=np.array([p["sign"] for p in pools], dtype=np.float64),
        motor_pool_label=tuple(f"{p['leg']}_{p['joint']}_{'+' if p['sign'] > 0 else '-'}" for p in pools),
        torque_per_hz=a["torque_per_hz"].copy(), torque_lower_nNm=a["torque_lower_nNm"].copy(),
        torque_upper_nNm=a["torque_upper_nNm"].copy(), motor_tau_s=float(spec["motor_tau_seconds"]),
        joint_names=tuple(next(f"{p['leg']}_{p['joint']}" for p in pools if p["actuator"] == i) for i in range(42)),
        joint_leg=geometry["actuator_leg"].astype(np.int64), legs=("LF", "LM", "LH", "RF", "RM", "RH"),
        neutral_angles_rad=a["neutral_angles_rad"].copy(),
        foot_jacobian_mm_per_rad=geometry["foot_jacobian_mm_per_rad"],
        neutral_foot_positions_body_mm=geometry["neutral_foot_positions_body_mm"],
        body_mass_g=float(geometry["body_mass_g"]),
        body_weight_uN=float(geometry["body_mass_g"] * abs(geometry["gravity_mm_s2"][2])),
        antenna_offsets_body_mm=np.asarray(spec["body_probe_offsets_mm"], dtype=np.float64),
        eye_axes_body=np.asarray(spec["eye_axes_body"], dtype=np.float64),
        odor_profile_A=odors[0].copy(), odor_profile_B=odors[1].copy(), odor_profile_cue0=odors[2].copy(),
        odor_profile_cue1=odors[3].copy(), odor_profile_carrier=odors.mean(axis=0),
        bounds={k: (float(lo), float(hi)) for k, (lo, hi) in BOUNDS.items()}, synapse_max=SYNAPSE_MAX,
        families=("H1", "H2", "H3", "H4"))
    for v in context.values():
        if isinstance(v, np.ndarray):
            v.setflags(write=False)
    return context


def _normalize(out):
    if set(out) != set(KEYS):
        raise ValueError(f"build(context) must return exactly the keys {list(KEYS)}; got {sorted(map(str, out))}")
    p = out["parameters"]
    if not isinstance(p, dict) or set(p) != set(BOUNDS):
        raise ValueError(f"'parameters' must be a dict with exactly the keys {sorted(BOUNDS)}")
    kind = np.asarray(out["kind"])
    if kind.dtype.kind != "U" or not np.isin(kind, ["spike", "graded"]).all():
        raise ValueError("'kind' must hold only the strings 'spike' and 'graded'")
    a = dict(kind=kind.astype("<U6"), weights=np.asarray(out["weights"], dtype=np.float64))
    for k in ("signs", "sources", "destinations"):
        x = np.asarray(out[k])
        if x.size and not (np.issubdtype(x.dtype, np.integer) or (
                np.issubdtype(x.dtype, np.floating) and np.isfinite(x).all() and (x == np.round(x)).all())):
            raise ValueError(f"'{k}' must hold integers")
        a[k] = x.astype(np.int64)
    a.update({"p_" + k: np.asarray(p[k], dtype=np.float64) for k in BOUNDS})
    for k in ["kind", "signs"] + ["p_" + b for b in BOUNDS]:
        if a[k].shape != (N_CELLS,):
            raise ValueError(f"'{k[2:] if k.startswith('p_') else k}' must have shape ({N_CELLS},)")
    for k in ("sources", "destinations", "weights"):
        if a[k].ndim != 1 or len(a[k]) > SYNAPSE_MAX:
            raise ValueError(f"'{k}' must be 1-D with at most {SYNAPSE_MAX} entries")
    return a


def _child(source_path, out_path):
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_GIB * 1024 ** 3,) * 2)
    try:
        tree = inspect_source(Path(source_path).read_text(encoding="utf-8"))
        np.savez(out_path, **_normalize(execute(tree, make_context(), MAX_LINES)))
        print(json.dumps(dict(ok=True)))
    except Exception as e:  # anything raised here comes from the submitted code
        print(json.dumps(dict(ok=False, error=f"{type(e).__name__}: {e}")))


def _run(source, seed):
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d) / "code.py", Path(d) / "out.npz"
        src.write_text(source, encoding="utf-8")
        env = dict(os.environ, PYTHONHASHSEED=str(seed), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        try:
            r = subprocess.run([sys.executable, "-m", "nsp.walk.sandbox", str(src), str(out)], env=env, cwd=d,
                               capture_output=True, text=True, timeout=1.5 * CPU_SECONDS)
        except subprocess.TimeoutExpired:
            raise ValueError("wiring code did not finish in time") from None
        lines = r.stdout.strip().splitlines()
        if not lines:
            raise ValueError("wiring code was stopped: " + (r.stderr.strip()[-300:] or f"signal {-r.returncode}"))
        status = json.loads(lines[-1])
        if not status["ok"]:
            raise ValueError(status["error"])
        with np.load(out, allow_pickle=False) as z:
            return {k: z[k].copy() for k in z.files}


def assemble(a):
    signs, p = a["signs"], {k: a["p_" + k] for k in BOUNDS}
    s, d, w = a["sources"], a["destinations"], a["weights"]
    spec, _ = interface()
    if not np.isin(signs, [-1, 1]).all():
        raise ValueError("'signs' must be 1024 values in {-1, +1}")
    if (p["adapt_jump"] != 0).any():
        raise ValueError("adapt_jump must be 0 in every cell (no slow variables)")
    roles, channels = np.full(N_CELLS, "INTERNEURON", dtype="<U32"), np.full(N_CELLS, -1, dtype=np.int64)
    for r in spec["sensory_records"]:
        roles[r["index"]], channels[r["index"]] = ROLES[r["field"]], r["local_index"]
    sensory = roles != "INTERNEURON"
    for q in spec["motor_pools"]:
        roles[q["indices"]], channels[q["indices"]] = "LEG_MOTOR", q["actuator"]
    if (p["input_weight"][~sensory] != 0).any():
        raise ValueError("input_weight must be 0 outside the 234 sensory cells")
    if not len(s) == len(d) == len(w):
        raise ValueError("'sources', 'destinations', 'weights' must be 1-D with equal length")
    if len(s):
        if min(s.min(), d.min()) < 0 or max(s.max(), d.max()) >= N_CELLS:
            raise ValueError("synapse index outside 0..1023")
        if (s == d).any():
            raise ValueError("self-loops are not allowed")
        if not np.isfinite(w).all() or (w <= 0).any() or (w > 10).any():
            raise ValueError("weights must be finite magnitudes in (0, 10]")
        if len(np.unique(s * N_CELLS + d)) != len(s):
            raise ValueError("duplicate (source, destination) pairs are not allowed")
    m = sparse.csr_matrix((signs[s].astype(np.float64) * w, (s, d)), shape=(N_CELLS, N_CELLS))
    m.sum_duplicates()
    m.sort_indices()
    return validate(Network(m, p, a["kind"], signs.astype(np.int8), roles, channels))


def build(source):
    """Run wiring code twice and return the network; ValueError if it breaks a rule."""
    if len(source.encode("utf-8")) > MAX_BYTES:
        raise ValueError(f"constructor exceeds the {MAX_BYTES}-byte budget")
    first, second = _run(source, 0), _run(source, 12345)
    if any(first[k].dtype != second[k].dtype or first[k].tobytes() != second[k].tobytes() for k in first):
        raise ValueError("constructor is not deterministic (two runs differ)")
    return assemble(first)


if __name__ == "__main__":
    _child(*sys.argv[1:3])
