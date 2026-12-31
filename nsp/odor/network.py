"""The odor-learning network: validation and simulation.

A network is a dictionary with exactly four keys:

  neurons   list of {"type": "E" or "I", "tau": seconds in [0.1, 1], "bias": number in [-8, 8]}
  synapses  list of [source neuron, destination neuron, weight]; sign fixed by the source's type
  inputs    list of [input port, destination neuron, weight]
  outputs   [left neuron, right neuron]

Each step is a synchronous Euler update of

  r <- r + (dt / tau) * (clip(W r + U x + bias, 0, 1) - r)

Weights never change during a run. Everything the network learns is held in r.
"""
import ctypes
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.sparse import csr_matrix

PORTS = 75            # 36 left receptors, 36 right receptors, appetitive, aversive, context
MAX_NEURONS = 1024
MAX_EDGES = 50_000
BATCH = 128           # episodes simulated together
CONTROLS = ("intact", "no_outcome", "no_update", "swap", "erase")


def _number(x, lo, hi):
    if type(x) not in (int, float) or not math.isfinite(x) or not lo <= x <= hi:
        raise ValueError(f"Expected finite number in [{lo}, {hi}]")
    return float(x)


def _index(x, n):
    if type(x) is not int or not 0 <= x < n:
        raise ValueError(f"Expected integer index below {n}")
    return x


def compile_network(spec, ports=PORTS):
    """Check a network dictionary against every limit and return its arrays."""
    if not isinstance(spec, dict) or set(spec) != {"neurons", "synapses", "inputs", "outputs"}:
        raise ValueError("Network requires exactly neurons, synapses, inputs, outputs")
    neurons = spec["neurons"]
    if not isinstance(neurons, list) or not 2 <= len(neurons) <= MAX_NEURONS:
        raise ValueError("Invalid neuron count")
    n = len(neurons)
    tau, bias, signs = [], [], []
    for v in neurons:
        if not isinstance(v, dict) or set(v) != {"type", "tau", "bias"} or v["type"] not in ("E", "I"):
            raise ValueError("Invalid neuron")
        tau.append(_number(v["tau"], .1, 1))
        bias.append(_number(v["bias"], -8, 8))
        signs.append(1 if v["type"] == "E" else -1)
    matrices = []
    for name, sources in (("synapses", n), ("inputs", ports)):
        edges = spec[name]
        if not isinstance(edges, list) or len(edges) > n * sources:
            raise ValueError("Invalid edge list")
        rows, cols, values, seen = [], [], [], set()
        for edge in edges:
            if not isinstance(edge, list) or len(edge) != 3:
                raise ValueError("Edge must be [source, destination, weight]")
            a, b, w = _index(edge[0], sources), _index(edge[1], n), _number(edge[2], -12, 12)
            if (a, b) in seen:
                raise ValueError("Duplicate edge")
            seen.add((a, b))
            if name == "synapses" and w * signs[a] < 0:
                raise ValueError("Outgoing weight violates neuron sign")
            if w != 0:
                rows.append(b)
                cols.append(a)
                values.append(w)
        matrices.append(csr_matrix((values, (rows, cols)), shape=(n, sources)))
    outputs = spec["outputs"]
    if not isinstance(outputs, list) or len(outputs) != 2:
        raise ValueError("Invalid output count")
    outputs = [_index(i, n) for i in outputs]
    if outputs[0] == outputs[1]:
        raise ValueError("Outputs must be distinct")
    if len(spec["synapses"]) + len(spec["inputs"]) > MAX_EDGES:
        raise ValueError(f"{MAX_EDGES} edge limit")
    return dict(w=matrices[0], u=matrices[1], tau=np.array(tau), bias=np.array(bias), outputs=outputs, n=n)


def without_context_port(net):
    """The same network seen through the first 74 ports (the context port is silent in the base tasks)."""
    return dict(net, u=net["u"][:, :74])


def size(net):
    return dict(neurons=net["n"], recurrent_synapses=int(net["w"].nnz), input_synapses=int(net["u"].nnz))


# ---------------------------------------------------------------------------------------------- C kernel
_KERNEL = None


def kernel():
    """The compiled inner loop, built once per machine with the local C compiler; None if there is no compiler."""
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL or None
    source = Path(__file__).with_name("stepping.c")
    compiler = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if os.environ.get("NSP_ODOR_BACKEND") == "numpy" or not compiler:
        _KERNEL = False
        return None
    flags = ["-std=c99", "-O3", "-march=native", "-ffp-contract=off", "-fPIC", "-shared"]
    key = hashlib.sha256(source.read_bytes() + " ".join([os.uname().nodename, compiler, *flags]).encode()).hexdigest()
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "nsp"
    library = cache / f"stepping-{key[:16]}.so"
    if not library.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            built = Path(tmp) / library.name
            subprocess.run([compiler, *flags, "-o", str(built), str(source)], check=True)
            os.replace(built, library)
    advance = ctypes.CDLL(str(library)).advance
    ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    advance.argtypes = [ctypes.c_int] * 5 + [ints] * 2 + [doubles] * 7
    advance.restype = None
    _KERNEL = advance
    return advance


def _advance_numpy(net, steps, window, alpha, drive, rates, total):
    """One event in plain numpy; the same arithmetic, in the same order, as stepping.c."""
    w, bias = net["w"], net["bias"][:, None]
    left, right = net["outputs"]
    for t in range(steps):
        rates = rates + alpha[:, None] * (np.clip(w @ rates + drive + bias, 0, 1) - rates)
        if t >= steps - window:
            total[0] += rates[left]
            total[1] += rates[right]
    return rates


# ---------------------------------------------------------------------------------------------- simulation
def simulate(net, events, ms, control="intact", backend=None, swap=None):
    """Run 128 episodes and return the two output rates averaged over the last 0.25 s of every query.

    Returns an array (episode, query, side). `control` alters the run:
      no_outcome  outcome ports silent throughout
      no_update   outcome ports silent after the first retention interval
      swap        appetitive and aversive ports exchanged
      erase       all rates set to zero at the end of every retention interval

    `swap` = (cells, episodes, episodes) exchanges the rates of those cells between matched episodes at the end of
    the last retention interval.
    """
    if ms not in (25, 50):
        raise ValueError("the time step is 50 or 25 ms")
    if control not in CONTROLS:
        raise ValueError(control)
    n, w, u = net["n"], net["w"], net["u"]
    left, right = net["outputs"]
    alpha = (ms / 1000) / net["tau"]
    events = tuple(events)
    columns = 1 + max(e.probe for e in events)
    last = max((i for i, e in enumerate(events) if e.retention), default=-1)
    advance = kernel() if backend in (None, "c") else None
    if backend == "c" and advance is None:
        raise RuntimeError("no C compiler found")
    rates = np.zeros((n, BATCH))
    scratch = np.empty_like(rates)
    out = np.full((BATCH, columns, 2), np.nan)
    window = 250 // ms
    after = False
    for i, event in enumerate(events):
        steps = round(event.seconds * 1000 / ms)
        if not np.isclose(steps * ms / 1000, event.seconds):
            raise ValueError("event duration is not a multiple of the time step")
        x = event.sensory
        if x.shape != (BATCH, u.shape[1]):
            raise ValueError("input shape does not match the network's ports")
        if control == "no_outcome" or (control == "no_update" and after):
            x = x.copy()
            x[:, 72:74] = 0
        elif control == "swap":
            x = x.copy()
            x[:, [72, 73]] = x[:, [73, 72]]
        drive = np.ascontiguousarray(u @ x.T)
        total = np.zeros((2, BATCH))
        scored = window if event.probe >= 0 else 0
        if advance is None:
            rates = _advance_numpy(net, steps, scored, alpha, drive, rates, total)
        else:
            advance(n, steps, scored, left, right, w.indptr, w.indices, w.data, net["bias"], alpha,
                    drive, rates, scratch, total)
            if steps % 2:
                rates, scratch = scratch, rates
        if event.probe >= 0:
            out[:, event.probe] = total.T / window
        if event.retention:
            after = True
            if control == "erase":
                rates.fill(0.)
        if swap and i == last:
            group, a, b = np.asarray(swap[0])[:, None], *swap[1:]
            rates[group, a], rates[group, b] = rates[group, b], rates[group, a]
    if not np.isfinite(out).all():
        raise FloatingPointError("a query was not scored")
    return out
