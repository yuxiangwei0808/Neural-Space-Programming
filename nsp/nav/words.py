"""Navigation tests in which the network must remember two cues at once.

A word is two 1 s cues, at 1 s and at 5 s, each on the left ("L") or right ("R") cue cell. The first cue sets how to
answer a touch, and whether the two cues match sets the direction of navigation:

  B1 match navigation  approach the source after LL and RR, move away from it after LR and RL
  B2 context touch     after a first L an anterior touch reverses and a posterior touch accelerates; after a first R
                       the two answers are exchanged (flat field, three touches)
  B3 pinch             without a word: touching both ends at once stops the network, both cues at once release it, and
                       one touch or one cue alone does neither
"""
import math

import numpy as np

from . import tasks as T
from .simulator import NOISE_SD, PULSE_S

TESTS = ("B1", "B2", "B3")
WORDS = ("LL", "RR", "LR", "RL")
CUE = dict(L="high", R="low")                 # the simulator's names of the two cue cells
CUE_T = ((1., 2.), (5., 6.))
HOLD_S = 18.
B2_TOUCH_T = (26., 38., 50.)
PINCH_T, PINCH_S, BOTH_CUES = (26., 50.), .4, (38., 39.)
MOVES, STOPS = .15, .05                       # mm/s


def make_cases(test, seed, n, prefix):
    rng = np.random.default_rng(int(seed))
    out = []
    for i in range(n):
        magnitude, angle = float(rng.uniform(0., math.pi)), float(rng.uniform(-math.pi, math.pi))
        a = [round(float(x), 3) for x in rng.uniform(*T.AMPLITUDES, size=3)]
        c = dict(id=f"{prefix}_{i:02d}", family=test, release_angle_rad=round(angle, 4),
                 heading_offset_rad=round((1. if (i // 2) % 2 == 0 else -1.) * magnitude, 4),
                 noise_seed=int(rng.integers(1, 2 ** 31 - 1)))
        sites = ("anterior", "posterior") if i % 2 == 0 else ("posterior", "anterior")
        if test == "B2":
            c.update(touches=[[t, s, x] for t, s, x in zip(B2_TOUCH_T, (*sites, sites[0]), a)])
        elif test == "B3":
            c.update(control_site=sites[0], control_cue="L" if i % 2 == 0 else "R")
        out.append(c)
    return out


def episodes(case):
    """{name: episode} for one case."""
    def ep(name, cues, touches=(), sigma=T.FIELD_SIGMA):
        e = T._two_cue_episode(f"{case['id']}:{name}", case, cues, list(touches), sigma)
        return name, dict(e, hold_s=HOLD_S, noise_sd=NOISE_SD)

    def word(w):
        return [(t0, t1, CUE[x]) for (t0, t1), x in zip(CUE_T, w)]

    if case["family"] == "B1":
        return dict(ep(w, word(w)) for w in WORDS)
    if case["family"] == "B2":
        touches = [(t, s, a, PULSE_S) for t, s, a in case["touches"]]
        return dict([ep(f"touch_{w}", word(w), touches, T.SIGMA_FLAT) for w in WORDS]
                    + [ep(f"sham_{w}", word(w), (), T.SIGMA_FLAT) for w in WORDS])
    pinch = [[(t, site, 1., PINCH_S) for site in ("anterior", "posterior")] for t in PINCH_T]
    both = [(*BOTH_CUES, "high"), (*BOTH_CUES, "low")]
    return dict([ep("main", both, pinch[0] + pinch[1]),
                 ep("single_site", both, [(PINCH_T[0], case["control_site"], 1., PINCH_S)] + pinch[1]),
                 ep("single_cue", [(*BOTH_CUES, CUE[case["control_cue"]])], pinch[0] + pinch[1])])


def score_case(case, traces):
    """{component: passed?}"""
    g = {name: traces[e["id"]] for name, e in episodes(case).items()}
    if case["family"] == "B1":
        return {w: T._reached(g[w], "high" if w[0] == w[1] else "low") for w in WORDS}
    if case["family"] == "B2":
        other = dict(anterior="posterior", posterior="anterior")
        return {f"{w}_t{k+1}": T.touch_response(g[f"touch_{w}"], g[f"sham_{w}"], t, s if w[0] == "L" else other[s])
                for w in WORDS for k, (t, s, _) in enumerate(case["touches"])}

    def speed(name, t0, t1):
        return float(np.abs(g[name]["vel"][T._in(g[name], t0, t1)]).mean())

    return dict(moving_before=T._mean(g["main"], "vel", 19., 25.5) >= MOVES, arrested=speed("main", 28., 37.5) <= STOPS,
                released=T._mean(g["main"], "vel", 40.5, 49.5) >= MOVES, arrested_again=speed("main", 52., 62.) <= STOPS,
                single_site_no_arrest=speed("single_site", 28., 37.5) >= MOVES,
                single_cue_no_release=speed("single_cue", 40.5, 49.5) <= STOPS)
