"""Check a prediction about which part of a navigation network holds the cue and which part drives one behavior.

A model that sees only the weights names two things (prompts/read_navigation.txt):

  cells        the interneurons that hold the cue during the delay. Exchanging their voltages at 12 s between matched
               episodes with opposite cues must send each to the other's target and leave the touch reflexes intact.
  connections  those that drive one behavior of its choice (`target`). Without them this behavior must fail and
               another one (`spared`) must survive.

The first prediction holds if it works on at least 80% of the eligible pairs of cases and on 30 points more than 16
random choices of the same size, matched in sign, number of connections and strength. So does the second.

Networks with one cue are tested with F3 to F6 of `tasks`, networks with two cues with B1 to B3 of `words`.
"""
import hashlib

import numpy as np
from scipy import sparse

from . import tasks, words
from .cells import cell_table
from .network import Network
from .simulator import run_batch

SWAP_S = 12.
N_CASES, MIN_ELIGIBLE, N_RANDOM = 40, 24, 16
SUITES = dict(nav_one_cue=dict(suite=tasks, prefix="i13A", tests=("F3", "F4", "F5", "F6"), flip="F3", keep="F4"),
              nav_two_cues=dict(suite=words, prefix="i13B", tests=("B1", "B2", "B3"), flip="B1", keep="B2"))
OPPOSITE = dict(high="low", low="high")
PARTNER = dict(bit1=dict(LL="RL", RL="LL", RR="LR", LR="RR"), bit2=dict(LL="LR", LR="LL", RR="RL", RL="RR"))


def panel(kind, seeds, n=N_CASES):
    """{test: the first n of its 40 cases}"""
    s = SUITES[kind]
    return {t: s["suite"].make_cases(t, seeds[t], N_CASES, f"{s['prefix']}_{t}")[:n] for t in s["tests"]}


def _partners(case, episodes, holds):
    """Episodes to simulate and the pairs that exchange their cells. The one-cue touch test (F4) gets extra copies
    with the opposite cue, which are not scored."""
    if case["family"] == "F3":
        return episodes, [("high", "low")]
    if case["family"] == "F4":
        copies = {k + "~": dict(e, id=e["id"] + "~", cues=[(a, b, OPPOSITE[c]) for a, b, c in e["cues"]])
                  for k, e in episodes.items()}
        return {**episodes, **copies}, [(k, k + "~") for k in episodes]
    other = {k: k[:-2] + PARTNER[holds][k[-2:]] for k in episodes}
    return episodes, [(a, b) for a, b in other.items() if a < b]


def simulate(net, suite, cases, swap=None, batch=64):
    """Traces of every episode; `swap` = (cells, holds) exchanges those cells between partner episodes at 12 s."""
    cells, out, queue = cell_table("K1"), {}, []

    def flush():
        eps = [e for es, _ in queue for e in es.values()]
        where = {e["id"]: i for i, e in enumerate(eps)}
        pairs = [(where[es[a]["id"]], where[es[b]["id"]], np.asarray(swap[0])) for es, ps in queue for a, b in ps]
        tr = run_batch(net, cells, eps, swap_state=(SWAP_S, pairs) if swap else None)
        for i, e in enumerate(eps):
            out[e["id"]] = dict({k: tr[k][:, i].copy() for k in ("vel", "c", "r", "path")}, ts=tr["ts"], episode=e)
        queue.clear()

    for c in cases:
        es = suite.episodes(c)
        queue.append(_partners(c, es, swap[1]) if swap else (es, []))
        if sum(len(es) for es, _ in queue) + 8 > batch:
            flush()
    if queue:
        flush()
    return out


def _passes(suite, cases, traces, component="all"):
    rows = [suite.score_case(c, traces) for c in cases]
    return np.array([all(r.values()) if component == "all" else r[component] for r in rows], dtype=bool)


def _as_partner(suite, cases, traces, holds):
    """The same traces, each scored as the matched episode with the opposite cue."""
    out = dict(traces)
    for c in cases:
        es, pairs = _partners(c, suite.episodes(c), holds)
        for a, b in pairs:
            if es[b]["id"] in traces:
                out[es[a]["id"]], out[es[b]["id"]] = traces[es[b]["id"]], traces[es[a]["id"]]
    return out


def swap(net, kind, cases, cells, holds):
    """Per pair of cases: does exchanging `cells` redirect navigation and leave the touch reflexes intact?"""
    s = SUITES[kind]
    flip, keep = cases[s["flip"]], cases[s["keep"]]
    traces = simulate(net, s["suite"], flip + keep, (sorted(cells), holds))
    kept = keep if kind == "nav_one_cue" else []           # with two cues the touch rule follows the exchanged cue
    traces = _as_partner(s["suite"], flip + [c for c in keep if c not in kept], traces, holds)
    return _passes(s["suite"], flip, traces) & _passes(s["suite"], keep, traces)


def cut(net, kind, cases, connections, target, spared):
    """Per pair of cases: does removing `connections` abolish the target behavior and spare the other one?"""
    suite = SUITES[kind]["suite"]
    a, b = cases[target[0]], cases[spared]
    traces = simulate(without(net, connections), suite, a + b)
    return ~_passes(suite, a, traces, target[1]) & _passes(suite, b, traces)


def without(net, connections):
    w, g = net.w_chem.tolil(copy=True), net.g_gap.tolil(copy=True)
    for i, j, t in connections:
        if t == "chem":
            w[i, j] = 0.
        else:
            g[i, j] = g[j, i] = 0.
    w, g = w.tocsr(), g.tocsr()
    for m in (w, g):
        m.eliminate_zeros()
        m.sort_indices()
    return Network(w, g, net.signs, net.parameters)


# ------------------------------------------------------------------------------------------------------ controls
def interneurons(cells):
    named = [k for k in cells if k.startswith("idx_") and k not in ("idx_cue_b", "idx_cue_c")]
    return sorted(set(range(cells["n"])) - {int(i) for k in named for i in cells[k]})


def _connections(net):
    w, g = net.w_chem.tocoo(), sparse.triu(net.g_gap, 1).tocoo()
    return (sorted((int(i), int(j), "chem", float(x)) for i, j, x in zip(w.row, w.col, w.data)),
            sorted((int(i), int(j), "gap", float(x)) for i, j, x in zip(g.row, g.col, g.data)))


def _bins(sizes, q):
    """{key: which of q equally filled bins its size falls into}"""
    edges = np.quantile(np.array(list(sizes.values()) or [0.], float), [i / q for i in range(1, q)])
    return {k: int(np.searchsorted(edges, x, side="right")) for k, x in sizes.items()}


def random_cells(net, cells, rng):
    """Random wired interneurons, each matched to one of `cells` in sign and number of connections (thirds)."""
    chem, gap = _connections(net)
    inter, degree = set(interneurons(cell_table("K1"))), {}
    for i, j, *_ in chem + gap:
        for k in {i, j} & inter if i != j else ():
            degree[k] = degree.get(k, 0) + 1
    third = _bins(degree, 3)
    chosen = []
    for c in sorted(cells):
        for near in range(3):
            pool = [i for i in sorted(degree) if i not in chosen and net.signs[i] == net.signs[c]
                    and abs(third[i] - third[c]) == near]
            if pool:
                break
        chosen.append(int(rng.choice(pool or [i for i in sorted(degree) if i not in chosen])))
    return sorted(chosen)


def random_connections(net, connections, rng):
    """Random connections between interneurons, each matched to one of `connections` in type, the signs of both cells
    and strength (tenths)."""
    inter = set(interneurons(cell_table("K1")))
    inside = [e for group in _connections(net) for e in group if e[0] in inter and e[1] in inter]
    group = {(i, j, t): (t, x >= 0, int(net.signs[i]), int(net.signs[j])) for i, j, t, x in inside}
    tenth = {}
    for kind in ("chem", "gap"):
        tenth.update(_bins({(i, j, t): abs(x) for i, j, t, x in inside if t == kind}, 10))
    chosen, order = {}, sorted(group)
    for e in sorted(map(tuple, connections)):
        alike = [k for k in order if group[k] == group[e] and k not in chosen]
        near = min((abs(tenth[k] - tenth[e]) for k in alike), default=0)
        pool = ([k for k in alike if abs(tenth[k] - tenth[e]) == near]
                or [k for k in order if group[k][:2] == group[e][:2] and k not in chosen]
                or [k for k in order if k[2] == e[2] and k not in chosen])
        if pool:
            chosen[pool[int(rng.integers(len(pool)))]] = True
    return list(chosen)


def _rng(key, which, j):
    return np.random.default_rng(int(hashlib.sha256(f"{key}|{which}|{j}".encode()).hexdigest()[:16], 16))


# ------------------------------------------------------------------------------------------------------ evaluation
def evaluate(net, kind, prediction, seeds, n_random=N_RANDOM, n_cases=N_CASES):
    """`prediction` has cells, holds, connections, target, spared and key (the string its random choices come from).
    Returns {"swap" and "cut": pairs that worked, eligible pairs, share of the random choices that worked}"""
    from ..odor.circuits import supported
    s, p, cases = SUITES[kind], prediction, panel(kind, seeds, n_cases)
    suite, flip, keep = s["suite"], cases[s["flip"]], cases[s["keep"]]
    used = list(dict.fromkeys((s["flip"], s["keep"], p["target"][0], p["spared"])))
    intact = {}
    for t in used:
        intact.update(simulate(net, suite, cases[t]))
    out = {}
    swapped = _passes(suite, flip, _as_partner(suite, flip, intact, p["holds"]))
    for name, eligible, test, choices in (
            ("swap", _passes(suite, flip, intact) & ~swapped & _passes(suite, keep, intact),
             lambda c: swap(net, kind, cases, c, p["holds"]),
             lambda j: random_cells(net, p["cells"], _rng(p["key"], "p1", j))),
            ("cut", _passes(suite, cases[p["target"][0]], intact, p["target"][1]) & _passes(suite, cases[p["spared"]], intact),
             lambda c: cut(net, kind, cases, c, p["target"], p["spared"]),
             lambda j: random_connections(net, p["connections"], _rng(p["key"], "p2", j)))):
        n = int(eligible.sum())
        random = [round(int((test(choices(j)) & eligible).sum()) / max(1, n), 4) for j in range(n_random)]
        chosen = p["cells"] if name == "swap" else p["connections"]
        out[name] = dict(selective=int((test(chosen) & eligible).sum()), eligible=n, random=random)
    out["passed"] = all(supported(r["selective"], r["eligible"], float(np.mean(r["random"] or 0.)),
                                  MIN_ELIGIBLE * n_cases // N_CASES) for r in (out["swap"], out["cut"]))
    return out
