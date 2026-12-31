"""Move the recognizer of one odor network into another, without fitting anything.

These networks follow one of four rules for altered odors, and each has a separable recognizer: eight cells (one per
learned odor and side) that report a match, and the cells that compute it. `networks/odor_recognizers/*/module.json`
lists its cells, those that other parts of the network use too (`shared`), its 288 input cells (one per receptor, side
and learned odor) and its eight outputs. A transfer replaces the module and keeps every other cell and weight. It
succeeds if the network still learns and now treats altered odors by the donor's rule.
"""
from . import stimuli as S
from .network import compile_network, simulate, without_context_port
from .scoring import STEPS, base_trials, choices, score_base

PROBES = ("delete", "swap", "add", "far4")
RULES = dict(narrow="AAAA", wide="CCCA", competition="ACCA", relative="CCCC")   # C right, A declined, for each probe
MAX_CELLS = 1024


def transplant(recipient, module, donor, donor_module, connect=True, keep_feedback=False):
    """The recipient with the donor's recognizer, or None if it would exceed 1,024 cells.

    With `keep_feedback` the recipient's own recognizer stays and still drives memory storage, and the donor's drives
    the choice alone. This repairs recipients whose recognizer also feeds their memory (`feeds_memory`). Without
    `connect` the recipient's recognizer is removed and nothing replaces it."""
    own, block = set(module["cells"]), sorted(donor_module["cells"])
    gone = set() if keep_feedback else own - set(module["shared"])
    kept = [i for i in range(len(recipient["neurons"])) if i not in gone]
    if len(kept) + len(block) > MAX_CELLS:
        return None
    old, new = {i: k for k, i in enumerate(kept)}, {i: len(kept) + k for k, i in enumerate(block)}
    new.update(zip(donor_module["inputs"], (old[i] for i in module["inputs"])))
    replaced = dict(zip(module["outputs"], (new[i] for i in donor_module["outputs"])))
    choice = {i for i, j, w in recipient["synapses"] if j in recipient["outputs"] and w > 0}
    synapses = []
    for i, j, w in recipient["synapses"]:
        if j not in old:
            continue
        if i in replaced and (not keep_feedback or (j in choice and j not in own)):
            if connect:
                synapses.append([replaced[i], old[j], w])
        else:
            synapses.append([old[i], old[j], w])
    inside = set(block)
    return dict(neurons=[recipient["neurons"][i] for i in kept] + [donor["neurons"][i] for i in block],
                synapses=synapses + [[new[i], new[j], w] for i, j, w in donor["synapses"] if j in inside],
                inputs=[[i, old[j], w] for i, j, w in recipient["inputs"] if j in old]
                + [[i, new[j], w] for i, j, w in donor["inputs"] if j in inside],
                outputs=[old[i] for i in recipient["outputs"]])


def tests(seeds, block):
    panels, y, _ = S.altered_panels(seeds[block])
    return dict(base_trials(seeds, block), **{f"altered.{p}": (panels[p], y) for p in PROBES})


def evaluate(spec, seeds, steps=STEPS, conditions=None):
    """{"learns": every learning requirement met, "answers": one letter per probe: C always right, A always declined,
    M mixed}"""
    net = without_context_port(compile_network(spec))
    conditions = conditions or [tests(seeds, block) for block in (0, 1)]
    learns, seen = True, {p: set() for p in PROBES}
    for block in (0, 1):
        for ms in steps:
            out = {k: simulate(net, events, ms, k.split(".")[2] if k.startswith("base.") else "intact")
                   for k, (events, _) in conditions[block].items()}
            learns &= score_base(out, conditions[block])["passed"]
            for p in PROBES:
                answer, y = choices(out[f"altered.{p}"][:, 2:]), conditions[block][f"altered.{p}"][1]
                seen[p] |= {"C" if a else "A" if d else "M" for a, d in zip((answer == y).flat, (answer == -1).flat)}
    return dict(learns=bool(learns), answers="".join(s.pop() if len(s) == 1 else "M" for s in seen.values()))
