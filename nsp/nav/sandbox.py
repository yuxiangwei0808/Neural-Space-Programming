"""Run navigation wiring code and return the network it builds.

`build(context)` may use numpy, math and a few builtins; anything else is refused before the code runs. It runs
twice and both results must agree. The context holds the cell table and nothing about the simulator or the tests.
"""
import ast
import math
import sys

import numpy as np
from scipy import sparse

from .cells import LEVEL_TESTS, cell_table
from .network import BOUNDS, Network, validate

BUILTINS = dict(range=range, len=len, min=min, max=max, abs=abs, int=int, float=float, list=list, dict=dict,
                tuple=tuple, enumerate=enumerate, zip=zip, sum=sum, round=round, sorted=sorted, set=set, bool=bool,
                str=str, any=any, all=all)
NUMPY = {"array", "asarray", "arange", "zeros", "ones", "full", "zeros_like", "ones_like", "full_like", "where",
         "maximum", "minimum", "clip", "sqrt", "power", "exp", "log", "sin", "cos", "tanh", "abs", "sum", "min",
         "max", "mean", "bincount", "repeat", "tile", "concatenate", "stack", "column_stack", "unique", "argsort",
         "sort", "isin", "nonzero", "flatnonzero", "logical_and", "logical_or", "logical_not", "isfinite",
         "float64", "int32", "int8", "bool_", "pi"}
MATH = {"sin", "cos", "tanh", "exp", "log", "sqrt", "pi", "floor", "ceil"}
METHODS = {"append", "get", "items", "keys", "values", "split", "startswith", "endswith", "lower", "astype",
           "reshape", "ravel", "copy", "sum", "min", "max", "mean"}
PROPERTIES = {"shape", "size", "ndim", "T"}
FORBIDDEN = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.With, ast.AsyncWith, ast.Global, ast.Nonlocal,
             ast.While, ast.Try, ast.Raise, ast.Delete, ast.Await, ast.Yield, ast.YieldFrom)
MAX_BYTES = 49_152
CONTEXT = ("n", "names", "cell_class", "class_code", "class_names", "neurotransmitters", "fixed_signs", "input_mask",
           "idx_salt", "idx_ant_touch", "idx_post_touch", "idx_proprio_dorsal", "idx_proprio_ventral", "idx_cue",
           "idx_motor_fwd", "idx_motor_bwd", "idx_motor_dorsal", "idx_motor_ventral")
EDGES = ("chem_sources", "chem_destinations", "gap_u", "gap_v")


def inspect_source(source, max_bytes=MAX_BYTES):
    if not isinstance(source, str) or len(source.encode("utf-8")) > max_bytes:
        raise ValueError(f"constructor exceeds {max_bytes}-byte NSP code budget")
    tree = ast.parse(source)
    functions = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    if "build" not in functions:
        raise ValueError("define build(context)")
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN):
            raise ValueError("forbidden syntax " + type(node).__name__)
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("private name")
        if isinstance(node, ast.FunctionDef) and (node.decorator_list or node.name.startswith("_")):
            raise ValueError("function restriction")
        if isinstance(node, ast.Attribute):
            base = node.value.id if isinstance(node.value, ast.Name) else None
            allowed = (base == "np" and node.attr in NUMPY) or (base == "math" and node.attr in MATH)
            if not allowed and node.attr not in (METHODS | PROPERTIES):
                raise ValueError("attribute restriction " + node.attr)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in BUILTINS and node.func.id not in functions:
                    raise ValueError("unknown callable " + node.func.id)
            elif not isinstance(node.func, ast.Attribute):
                raise ValueError("indirect callable")
    return tree


def execute(tree, context, max_lines):
    """Run inspected code with a budget of executed lines and return what build(context) returns."""
    scope = {"__builtins__": BUILTINS, "np": np, "math": math}
    count = [0]

    def trace(frame, event, arg):
        if event == "line":
            count[0] += 1
            if count[0] > max_lines:
                raise RuntimeError("constructor exceeded line budget")
        return trace

    sys.settrace(trace)
    try:
        exec(compile(tree, "<constructor>", "exec"), scope, scope)
        out = scope["build"](context)
    finally:
        sys.settrace(None)
    if not isinstance(out, dict):
        raise ValueError("build(context) must return a dict")
    return out


def make_context(level):
    """What the wiring code receives: the cell table and the tests' names, all read-only."""
    cells = cell_table(level)
    keys = CONTEXT + {"K2": ("idx_cue_b",), "K3": ("idx_cue_b", "idx_cue_c")}.get(level, ())
    context = {k: cells[k].copy() if isinstance(cells[k], np.ndarray) else cells[k] for k in keys}
    context.update(arm="de_novo", level=level, families=LEVEL_TESTS[level])
    for v in context.values():
        if isinstance(v, np.ndarray):
            v.setflags(write=False)
    return context


def _arrays(out):
    a = {k: np.asarray(out.get(k, []), dtype=np.float64) for k in (
        "signs", "chem_sources", "chem_destinations", "chem_weights", "gap_u", "gap_v", "gap_weights")}
    a.update({"p_" + k: np.asarray(out["parameters"][k], dtype=np.float64) for k in BOUNDS})
    return a


def _check_integers(out, n):
    """Signs and cell indices must be exact integers in range before anything is converted."""
    for key in ("signs", *EDGES):
        raw = np.asarray(out.get(key, []))
        if raw.size == 0:
            continue
        if raw.dtype.kind not in "iufb":
            raise ValueError(f"'{key}' must be a numeric array")
        a = raw.ravel()
        if raw.dtype.kind == "f" and (not np.isfinite(a).all() or (a != np.floor(a)).any()):
            raise ValueError(f"'{key}' must hold integers only")
        values = [int(x) for x in a.tolist()]
        if key == "signs" and not all(v in (-1, 1) for v in values):
            raise ValueError("'signs' must be exactly -1 or +1")
        if key != "signs" and not all(0 <= v < n for v in values):
            raise ValueError(f"'{key}' holds an index outside 0..{n - 1}")


def assemble(out, cells):
    """Turn the returned arrays into a checked network. Repeated synapses between two cells add up."""
    n = cells["n"]
    signs = np.asarray(out["signs"], dtype=np.int8)
    parameters = {k: np.asarray(out["parameters"][k], dtype=np.float64) for k in BOUNDS}
    a, b = (np.asarray(out[k], dtype=np.int32) for k in ("chem_sources", "chem_destinations"))
    w = np.asarray(out["chem_weights"], dtype=np.float64)
    if not (a.ndim == b.ndim == w.ndim == 1 and len(a) == len(b) == len(w)):
        raise ValueError("chemical edge arrays must be 1D with matching length")
    if (a == b).any():
        raise ValueError("self-loops forbidden")
    if (w <= 0).any():
        raise ValueError("chem_weights must be strictly positive magnitudes")
    chem = sparse.coo_matrix((signs[a] * w, (a, b)), shape=(n, n)).tocsr()
    u, v = (np.asarray(out.get(k, []), dtype=np.int32) for k in ("gap_u", "gap_v"))
    g = np.asarray(out.get("gap_weights", []), dtype=np.float64)
    if not (u.ndim == v.ndim == g.ndim == 1 and len(u) == len(v) == len(g)):
        raise ValueError("gap arrays must be 1D with matching length")
    if (u == v).any():
        raise ValueError("invalid gap indices")
    if (g <= 0).any():
        raise ValueError("gap_weights must be positive")
    lo, hi = np.minimum(u, v), np.maximum(u, v)
    gap = sparse.coo_matrix((np.concatenate([g, g]), (np.concatenate([lo, hi]), np.concatenate([hi, lo]))),
                            shape=(n, n)).tocsr()
    for m in (chem, gap):
        m.sum_duplicates()
        m.sort_indices()
    return validate(Network(chem, gap, signs, parameters), cells)


def build(source, level="K2", max_lines=50_000_000):
    """Run wiring code twice and return the network; ValueError if it breaks a rule."""
    cells = cell_table(level)
    tree = inspect_source(source)
    first, second = (execute(tree, make_context(level), max_lines) for _ in range(2))
    for key in ("signs", "parameters", "chem_sources", "chem_destinations", "chem_weights"):
        if key not in first:
            raise ValueError(f"build(context) output lacks '{key}'")
    _check_integers(first, cells["n"])
    x, y = _arrays(first), _arrays(second)
    if any(not np.array_equal(x[k], y[k], equal_nan=True) for k in x):
        raise ValueError("constructor is not deterministic (two runs differ)")
    return assemble(first, cells)
