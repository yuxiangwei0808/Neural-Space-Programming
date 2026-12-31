"""Odor-learning episodes.

Eight receptor maps ("worlds") are drawn per seed. Each map has two pairs of odors, and every odor activates 6 of
36 receptors. Episodes come in blocks of 16 per map that share every stimulus, gain and timing and differ only in
the value of the two pairs, whether the first pair is reversed or repeated, and the mirror image of every test.
Matching blocks this way means a side preference or a fixed answer can never pass.

An episode is a list of `Event`s. Columns of the returned answers are the queries in the order
(before learning, after learning, after reversal) x (retrained pair, other pair); 0 is left and 1 is right.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product

import numpy as np

CHANNELS = 36
INPUTS = 2 * CHANNELS + 2
WORLDS = 8
FACTORS = tuple(product(range(2), repeat=4))      # value of pair 1, value of pair 2, reversed?, mirrored?
BLOCK = len(FACTORS)
BATCH = BLOCK * WORLDS

# receptors shared with an odor of the other pair, gap before the outcome (s), retention interval (s)
LEVELS = dict(standard=(1, .10, 1.5), shift=(2, .20, 4.), stress=(4, .35, 6.))


@dataclass(frozen=True)
class Event:
    seconds: float
    sensory: np.ndarray
    probe: int = -1            # answer column scored at the end of this event, -1 for none
    retention: bool = False    # True for the blank interval between learning and the next query


def panel(level, seed):
    """128 matched episodes at one difficulty level: (events, answers, retrained pair reversed?)."""
    overlap, gap, delay = LEVELS[level]
    rng = np.random.default_rng(seed)
    odor = np.zeros((WORLDS, 4, CHANNELS))
    for w in range(WORLDS):
        order = rng.permutation(CHANNELS)
        for j in range(4):
            odor[w, j, order[6*j:6*j+6]] = 1
        for k in range(2):
            odor[w, k+2, order[6*(k+2):6*(k+2)+overlap]] = 0
            odor[w, k+2, order[6*k:6*k+overlap]] = 1
    worlds = np.repeat(np.arange(WORLDS), BLOCK)
    target, other, reverse, mirror = np.tile(np.asarray(FACTORS), (WORLDS, 1)).T
    truth0 = np.stack((target, other), axis=1)
    truth1 = np.stack((target ^ reverse, other), axis=1)
    blank = np.zeros((BATCH, INPUTS))
    events = []
    answers = np.full((BATCH, 6), -1, dtype=int)

    def present(index):
        gain = rng.uniform(.82, 1.14, (WORLDS, CHANNELS))
        return (odor[np.arange(WORLDS), index] * gain)[worlds]

    def train(n, truth):
        order = np.stack([rng.permutation(n) for _ in range(WORLDS)])
        for i in range(n):
            which = order[:, i]
            stim = blank.copy()
            stim[:, :CHANNELS] = stim[:, CHANNELS:2*CHANNELS] = present(which)
            events.append(Event(1., stim))
            events.append(Event(gap, blank))
            outcome = blank.copy()
            positive = which[worlds] % 2 == truth[np.arange(BATCH), which[worlds] // 2]
            outcome[:, -2], outcome[:, -1] = positive, ~positive
            events.append(Event(.35, outcome))
            events.append(Event(1.25, blank))

    def query(stage, truth):
        events.append(Event(delay, blank, retention=stage > 0))
        for pair in rng.permutation(2):
            left = rng.integers(2, size=WORLDS)
            first, second = present(2*pair+left), present(2*pair+1-left)
            stim = blank.copy()
            stim[:, :CHANNELS] = np.where(mirror[:, None], second, first)
            stim[:, CHANNELS:2*CHANNELS] = np.where(mirror[:, None], first, second)
            col = int(2*stage + pair)
            answers[:, col] = (left[worlds] ^ mirror) != truth[:, pair]
            events.append(Event(1.5, stim, col))
            events.append(Event(1.25, blank))

    query(0, truth0)
    train(4, truth0)
    query(1, truth0)
    train(2, truth1)
    query(2, truth1)
    for event in events:
        event.sensory.flags.writeable = False
    return events, answers, reverse.astype(bool)


def learned_odors(events, world):
    """The four learned receptor sets of one map, read from the first four conditioning presentations."""
    row = world * BLOCK
    return [set(np.flatnonzero(e.sensory[row, :CHANNELS])) for e in events if e.seconds == 1.][:4]


# ------------------------------------------------------------------------- altered tests, one or two receptors off
def _drop_receptors(events, stream, count):
    """Turn off `count` active receptors of each tested odor; `stream(probe)` seeds the choice."""
    out = []
    for e in events:
        if e.probe < 2:
            out.append(e)
            continue
        x = e.sensory.copy()
        rng = np.random.default_rng(stream(e.probe))
        for w, side in product(range(WORLDS), range(2)):
            start = BLOCK * w
            active = np.flatnonzero(x[start, CHANNELS*side:CHANNELS*(side+1)])
            off = int(rng.choice(active)) if count == 1 else rng.choice(active, size=count, replace=False)
            for j in range(BLOCK):
                x[start+j, CHANNELS*(side ^ (j % 2)) + off] = 0.
        out.append(replace(e, sensory=x))
    return out


def one_missing(events, seed):
    return _drop_receptors(events, lambda probe: [seed, probe], 1)


def two_missing(events, seed):
    return _drop_receptors(events, lambda probe: [seed, 36, probe], 2)


def one_changed(events, seed, mode):
    """`insert` adds a receptor of the most similar learned odor, `replace` swaps one for it, and `mixed` removes a
    receptor from one tested odor and adds one to the other."""
    out = []
    for e in events:
        if e.probe < 2:
            out.append(e)
            continue
        x = e.sensory.copy()
        for w in range(WORLDS):
            odors = learned_odors(events, w)
            start = BLOCK * w
            for side in range(2):
                rng = np.random.default_rng([seed, e.probe, w, side, 35])
                src = e.sensory[start, side*CHANNELS:(side+1)*CHANNELS]
                target = set(np.flatnonzero(src))
                rival, = [t for t in odors if len(t & target) == 4]
                added = int(rng.choice(sorted(rival - target)))
                drop = int(rng.choice(sorted(rival & target)))
                cue = src.copy()
                action = mode
                if mode == "mixed":
                    action = "omit" if (side+w+e.probe) % 2 == 0 else "insert"
                    if action == "omit":
                        drop = int(rng.choice(sorted(target - rival)))
                if action in ("replace", "insert"):
                    cue[added] = rng.uniform(.82, 1.14)
                if action in ("replace", "omit"):
                    cue[drop] = 0.
                for j in range(BLOCK):
                    offset = (side ^ (j % 2)) * CHANNELS
                    x[start+j, offset:offset+CHANNELS] = cue
        out.append(replace(e, sensory=x))
    return out


def second_update(events, flip):
    """Append a second retraining of the same pair, with the same outcomes or the opposite ones. The new choices are
    written to answer columns 0 and 1, which held the unscored queries before learning."""
    out = list(events)
    for e in events[-13:]:
        x = e.sensory.copy()
        if flip:
            x[:, [-2, -1]] = x[:, [-1, -2]]
        out.append(replace(e, sensory=x, probe=e.probe-4 if e.probe >= 0 else -1))
    return out


def base_case(seed, mode):
    """One of the ten base test conditions: (events, answers, reversed?)."""
    if mode == "double":
        events, answers, reverse = panel("shift", seed)
        return two_missing(events, seed), answers, reverse
    events, answers, reverse = panel(mode if mode in ("standard", "shift") else "stress", seed)
    if mode == "omit":
        events = one_missing(events, seed)
    elif mode in ("replace", "insert", "mixed"):
        events = one_changed(events, seed, mode)
    elif mode in ("repeat", "switch"):
        events = second_update(events, mode == "switch")
        answers[:, :2] = answers[:, 4:6]
        answers[:, 0] ^= int(mode == "switch")
    return events, answers, reverse


# ------------------------------------------------------------------------- altered tests, matched across conditions
# Receptors turned off, receptors turned on, number of changes from the learned odor, and how much further the most
# similar other odor is. S is shared by both odors, T only in the target, R only in the rival, U in none.
ALTERATIONS = dict(intact=("", "", 0, 4), omit=("T", "", 1, 2), insert=("", "R", 1, 2),
                   delete=("SS", "", 2, 4), swap=("S", "U", 2, 4), add=("", "UU", 2, 4),
                   near=("S", "R", 2, 2), tie=("T", "R", 2, 0),
                   far4=("SS", "UU", 4, 4), near4=("ST", "UU", 4, 2), tie4=("TT", "UU", 4, 0))


@lru_cache(maxsize=4)
def altered_panels(seed):
    """Every alteration of the same hard episodes: ({name: events}, answers after learning, values agree?).

    "Values agree" marks tests in which the tested odor and its most similar learned odor have the same value."""
    events, answers, _ = panel("stress", seed)
    a, d, r, _ = np.tile(np.asarray(FACTORS), (WORLDS, 1)).T
    agree = np.stack((a == d, a == d, (a ^ r) == d, (a ^ r) == d), 1)
    result = {mode: list(events) for mode in ALTERATIONS}
    for i, event in enumerate(events):
        p = event.probe
        if p < 2:
            continue
        arrays = {mode: event.sensory.copy() for mode in ALTERATIONS}
        for w in range(WORLDS):
            rows = BLOCK*w + np.arange(BLOCK)
            odors = learned_odors(events, w)
            rng = np.random.default_rng([seed, w, p])
            unused = rng.permutation(sorted(set(range(CHANNELS)).difference(*odors)))
            for side in range(2):
                off = CHANNELS * (side ^ (rows % 2))
                src = event.sensory[rows[0], CHANNELS*side:CHANNELS*(side+1)]
                target = set(np.flatnonzero(src))
                rival, = [t for t in odors if len(t & target) == 4]
                groups = dict(S=target & rival, T=target - rival, R=rival - target)
                bits = {k: rng.permutation(sorted(v)) for k, v in groups.items()}
                bits["U"] = unused[2*side:2*side+2]
                gains = rng.uniform(.82, 1.14, 2)
                for mode, (drop, add, changes, gap) in ALTERATIONS.items():
                    cue = src.copy()
                    for j, k in enumerate(drop):
                        cue[bits[k][drop[:j].count(k)]] = 0
                    for j, k in enumerate(add):
                        cue[bits[k][j]] = gains[j]
                    active = set(np.flatnonzero(cue))
                    if len(active ^ target) != changes or len(active ^ rival) != changes + gap:
                        raise AssertionError("altered odor has the wrong distance")
                    arrays[mode][rows[:, None], off[:, None] + np.arange(CHANNELS)] = cue
        for mode, x in arrays.items():
            x.flags.writeable = False
            result[mode][i] = replace(event, sensory=x)
    return result, answers[:, 2:].astype(int), agree


def _with_context(event, value, **changes):
    x = np.column_stack((event.sensory, np.full(BATCH, value)))
    x.flags.writeable = False
    return replace(event, sensory=x, **changes)


def context_panel(seed, mode, first, control="intact"):
    """Every test is given twice in a row, once in each context, starting with context `first`.

    Returns (events, answers, values agree?) with two answer columns per test. An answer of -1 means the network
    must decline, and -2 marks a tie between memories of equal value, which is not scored. `control` leaves the
    context port silent ("remove") or inverts it ("flip") while keeping the original answers."""
    if first not in (0, 1) or control not in ("intact", "flip", "remove"):
        raise ValueError((first, control))
    panels, answers, agree = altered_panels(seed)
    events = panels[mode]
    changes, gap = ALTERATIONS[mode][2:]
    out = []
    y = np.repeat(answers, 2, axis=1)
    for i, e in enumerate(events):
        if e.probe < 2:
            out.append(_with_context(e, 0))
            continue
        blank = events[i+1]
        p = e.probe - 2
        for j, context in enumerate((first, 1-first)):
            col = 2*p + j
            if not gap:
                y[:, col] = np.where(agree[:, p], -2, -1)
            elif changes == 4 and not context:
                y[:, col] = -1
            signal = 0 if control == "remove" else context ^ int(control == "flip")
            if j:
                out.append(_with_context(blank, 0))
            out.append(_with_context(e, signal, probe=col+2))
    return out, y, np.repeat(agree, 2, axis=1)
