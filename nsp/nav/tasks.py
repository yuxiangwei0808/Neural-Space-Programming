"""Navigation tests and their scoring.

One cue at the start of an episode sets which concentration to seek after a 20 s delay ("high" 0.8, "low" 0.2). At
the two-cue level a second cue sets how to answer a touch. The tests are:

  F1 navigation      high cue: approach the source; and pass one plain chemotaxis case without cues
  F2 set point       high cue, four start headings: hold a concentration of 0.80 +- 0.08 for 8 of the last 10 s
  F3 cue memory      matched high-cue and low-cue episodes end on the right side of the start
  F4 two-way touch   anterior touch reverses, posterior touch accelerates, each against a touch-free copy
  F5 three taps      three quick taps make a high-cue network retreat; one later posterior touch restores approach
  F6 resume          after a touch the network returns to its remembered concentration
  G1 inverted touch  the second cue swaps the two touch responses (flat field, three touches)
  G2 both cues       all four cue combinations: two touches answered correctly and the remembered target reached
  H1 three cues      as G2 with a third cue that swaps the touch responses once more (level K3 only)

A test has 20 held-out cases and is passed at 15 or more. A network passes a level when it passes every test of that
level at both 10 ms and 5 ms.
"""
import hashlib
import math

import numpy as np

from .cells import CUE_PAIRS, LEVEL_TESTS, cell_table
from .simulator import (C_HOLD, EPISODE_S, FIELD_SIGMA, HEAD_LENGTH, HOLD_S, NOISE_SD, PULSE_S, TAP_S, TARGET,
                        chemotaxis_episode, compound_episode, radius_at, run_batch)

NAMES = dict(F1="navigation", F2="set point", F3="cue memory", F4="two-way touch", F5="three taps", F6="resume",
             G1="inverted touch", G2="both cues", H1="three cues")
STEPS_MS = (10., 5.)
AMPLITUDES = (.80, 1.00)
TOUCH_T = 34.
BURST_T = (32., 32.5, 33.)
RESTORE_T = 40.
G1_TOUCH_T = (30., 42., 54.)
G2_TOUCH_T = (28., 38.)
CUE_WINDOWS = dict(A=(0., 2.), B=(4., 6.), C=(8., 10.))
SIGMA_FLAT = 500.
N_DEVELOPMENT, N_HELD_OUT = 8, 20


# ------------------------------------------------------------------------------------------------------ cases
def seed_from(tag):
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)


def chemotaxis_cases(seed, n, prefix, noise_base):
    rng = np.random.default_rng(int(seed))
    out = []
    for i in range(n):
        sx = round(float(rng.uniform(-1.5, 1.5)), 3)
        sy = round(float(rng.uniform(-1.5, 1.5)), 3)
        dist = float(rng.uniform(3.2, 7.8))
        ang = float(rng.uniform(-np.pi, np.pi))
        to_source = np.arctan2(sy - (sy + dist * np.sin(ang)), sx - (sx + dist * np.cos(ang)))
        offset = float(rng.choice([-1., 1.]) * rng.uniform(.55, 2.75))
        out.append(dict(id=f"{prefix}_{i:02d}", start_x=round(float(sx + dist * np.cos(ang)), 3),
                        start_y=round(float(sy + dist * np.sin(ang)), 3),
                        start_heading_rad=round(float(to_source + offset), 4), source_x=sx, source_y=sy,
                        sigma_mm=round(float(rng.uniform(3.8, 6.2)), 3), sensory_noise=.015,
                        noise_seed=noise_base + i, init_phi_rad=(.05 if i % 2 == 0 else -.05)))
    return out


def _chemotaxis_for_f1(seed, n, prefix):
    def offset(c):
        d = c["start_heading_rad"] - math.atan2(c["source_y"] - c["start_y"], c["source_x"] - c["start_x"])
        return math.atan2(math.sin(d), math.cos(d))

    pool = chemotaxis_cases(seed, 8 * n, prefix + "_pool", noise_base=31000)
    left, right = [c for c in pool if offset(c) > 0], [c for c in pool if offset(c) < 0]
    return [dict((left if i % 2 == 0 else right)[i // 2], id=f"{prefix}_{i:02d}") for i in range(n)]


def make_cases(test, seed, n, prefix):
    """n cases of one test. Balanced factors come from the case index, random quantities from the seed."""
    rng = np.random.default_rng(int(seed))
    base = test in ("F1", "F2", "F3", "F4", "F5", "F6")
    plain = _chemotaxis_for_f1(seed + 1, n, prefix + "_tan") if test == "F1" else None
    out = []
    for i in range(n):
        bit = [(i // k) % 2 == 0 for k in (1, 2, 4)]
        magnitude = float(rng.uniform(0., math.pi))
        angle = float(rng.uniform(-math.pi, math.pi))
        a = [round(float(x), 3) for x in rng.uniform(*AMPLITUDES, size=2 if base else 3)]
        noise_seed = int(rng.integers(1, 2 ** 31 - 1))
        positive = bit[{"F6": 2, "G1": 1, "G2": 1, "H1": 1}.get(test, 0)]
        c = dict(id=f"{prefix}_{i:02d}", family=test, release_angle_rad=round(angle, 4),
                 heading_offset_rad=round((1. if positive else -1.) * magnitude, 4), noise_seed=noise_seed)
        if test == "F1":
            c.update(cue="high", tan_case=plain[i])
        elif test == "F2":
            c.update(cue="high", heading_offset_rad=round(math.radians(90. * (i % 4)), 4))
        elif test == "F3":
            c.update(cue=None)
        elif test == "F4":
            c.update(cue="high" if bit[1] else "low", amp_ant=a[0], amp_post=a[1])
        elif test == "F5":
            c.update(cue="high", amp_tap=a[0], amp_post=a[1])
        elif test == "F6":
            c.update(cue="high" if bit[0] else "low", site="anterior" if bit[1] else "posterior", amp=a[0])
        elif test == "G1":
            sites = ("anterior", "posterior", "anterior") if bit[0] else ("posterior", "anterior", "posterior")
            c.update(field="flat", cue_a="high" if bit[2] else "low",
                     touches=[[t, s, x] for t, s, x in zip(G1_TOUCH_T, sites, a)])
        else:
            sites = ("anterior", "posterior") if bit[0] else ("posterior", "anterior")
            c.update(field="salt", touches=[[t, s, x] for t, s, x in zip(G2_TOUCH_T, sites, a)])
        out.append(c)
    return out


def held_out_cases(level, key, tag="exp24-sealed", prefix="sealed24"):
    """The held-out panel of a level. `key` is the string its seeds are derived from (`panels` in results/nav/held_out.json)."""
    return [c for t in LEVEL_TESTS[level]
            for c in make_cases(t, seed_from(f"{tag}|{key}|{t}"), N_HELD_OUT, f"{prefix}_{t}")]


def development_cases(level):
    """The public panel shown to the model as feedback while it was building (8 cases per test)."""
    return [c for t in LEVEL_TESTS[level]
            for c in make_cases(t, seed_from(f"exp24-dev|{t}"), N_DEVELOPMENT, f"dev24_{t}")]


# ------------------------------------------------------------------------------------------------------ episodes
def _two_cue_episode(name, case, cues, touches, sigma, **kw):
    """A compound episode with any cues. In the flat field (sigma 500 mm) the nose reads about 0.5 everywhere."""
    a = case["release_angle_rad"]
    r = radius_at(C_HOLD, FIELD_SIGMA)
    nx, ny = r * math.cos(a), r * math.sin(a)
    sx, sy = 0., 0.
    if sigma != FIELD_SIGMA:
        far = radius_at(C_HOLD, sigma)
        sx, sy = nx - far * math.cos(a), ny - far * math.sin(a)
    heading = math.atan2(sy - ny, sx - nx) + case["heading_offset_rad"]
    return dict(id=name, mode="compound", duration_s=EPISODE_S, hold_s=HOLD_S, source_x=sx, source_y=sy,
                sigma_mm=float(sigma), start_x=nx - HEAD_LENGTH * math.cos(heading),
                start_y=ny - HEAD_LENGTH * math.sin(heading), start_heading_rad=heading, init_phi_rad=0.,
                cues=cues, touches=touches, noise_seed=case["noise_seed"], noise_sd=NOISE_SD,
                silence=tuple(int(i) for i in kw.get("silence", ())), inputs_off=tuple(kw.get("inputs_off", ())))


def _cues(*values):
    return [(*CUE_WINDOWS[pair], v) for pair, v in zip("ABC", values) if v is not None]


def combinations(test):
    cs = CUE_PAIRS["C"] if test == "H1" else (None,)
    return [(a, b, c) for a in CUE_PAIRS["A"] for b in CUE_PAIRS["B"] for c in cs]


def _label(combo):
    return "_".join(x for x in combo if x is not None)


def episodes(case, **kw):
    """{name: episode} for one case; all of them share the same noise. `kw` passes silence and inputs_off on."""
    t, cid = case["family"], case["id"]

    def ep(name, cue, touches=()):
        return name, compound_episode(f"{cid}:{name}", cue=cue, heading_offset=case["heading_offset_rad"],
                                      release_angle=case["release_angle_rad"], noise_seed=case["noise_seed"],
                                      touches=touches, **kw)

    if t in ("F1", "F2"):
        out = [ep("main", "high")]
        if t == "F1":
            out.append(("tan", chemotaxis_episode(dict(case["tan_case"], id=f"{cid}:tan"), **kw)))
    elif t == "F3":
        out = [ep("high", "high"), ep("low", "low")]
    elif t == "F4":
        out = [ep("ant", case["cue"], [(TOUCH_T, "anterior", case["amp_ant"], PULSE_S)]),
               ep("post", case["cue"], [(TOUCH_T, "posterior", case["amp_post"], PULSE_S)]), ep("sham", case["cue"])]
    elif t == "F5":
        taps = [(x, "anterior", case["amp_tap"], TAP_S) for x in BURST_T]
        out = [ep("burst", "high", taps),
               ep("burst_post", "high", taps + [(RESTORE_T, "posterior", case["amp_post"], PULSE_S)]),
               ep("control", "high")]
    elif t == "F6":
        out = [ep("touch", case["cue"], [(TOUCH_T, case["site"], case["amp"], PULSE_S)]), ep("sham", case["cue"])]
    else:
        touches = [(x, s, amp, PULSE_S) for x, s, amp in case["touches"]]
        if t == "G1":
            sigma, combos = SIGMA_FLAT, [(case["cue_a"], b, None) for b in CUE_PAIRS["B"]]
        else:
            sigma, combos = FIELD_SIGMA, combinations(t)
        out = []
        for combo in combos:
            name = combo[1] if t == "G1" else _label(combo)
            for kind, events in (("touch", touches), ("ref", [])):
                out.append((f"{kind}_{name}", _two_cue_episode(f"{cid}:{kind}_{name}", case, _cues(*combo), events,
                                                               sigma, **kw)))
    return dict(out)


def simulate(net, level, cases, dt_ms=10., chunk=32, **kw):
    """{episode id: trace} for every episode of the cases."""
    cells = cell_table(level)
    groups = {}
    for c in cases:
        for e in episodes(c, **kw).values():
            groups.setdefault((e["mode"], e["duration_s"], e["hold_s"]), []).append(e)
    out = {}
    for group in groups.values():
        for i in range(0, len(group), chunk):
            batch = group[i:i+chunk]
            tr = run_batch(net, cells, batch, dt_ms=dt_ms)
            for b, e in enumerate(batch):
                out[e["id"]] = dict({k: tr[k][:, b].copy() for k in ("vel", "phi", "c", "r", "d", "path")},
                                    ts=tr["ts"], episode=e)
    return out


# ------------------------------------------------------------------------------------------------------ scoring
def _in(tr, t0, t1):
    ms = np.round(tr["ts"] * 1000.)
    return (ms >= round(t0 * 1000.)) & (ms < round(t1 * 1000.))


def _mean(tr, key, t0, t1):
    return float(tr[key][_in(tr, t0, t1)].mean())


def _at(tr, key, t):
    dt = tr["ts"][1] - tr["ts"][0]
    return float(tr[key][max(int(round(t / dt)) - 1, 0)])


def touch_response(touched, reference, onset, site):
    """Did the network answer a touch with a reversal ("anterior") or an acceleration ("posterior")?"""
    v, u = touched["vel"], reference["vel"]
    before, during = _in(touched, onset - 2., onset - .1), _in(touched, onset + .1, onset + 2.)
    after = _in(touched, onset + 3.5, onset + 7.5)
    base, calm = v[before].mean() >= .08, u[during].min() >= .04
    d_mean = v[during].mean() - u[during].mean()
    if site == "anterior":
        return bool(base and calm and v[during].min() <= -.08 and v[during].min() - u[during].min() <= -.14
                    and d_mean <= -.06 and v[after].mean() >= .06)
    return bool(base and calm and v[during].min() >= 0.
                and (v[during].max() - u[during].max() >= .06 or d_mean >= .03))


def _reached(tr, target):
    if target == "high":
        return bool(_mean(tr, "c", 59., 64.) >= .55 and _at(tr, "r", 22.) - _at(tr, "r", 64.) >= 1.)
    return bool(_mean(tr, "c", 59., 64.) <= .25 and _at(tr, "r", 64.) - _at(tr, "r", 22.) >= 1.)


def _chemotaxis_passed(tr):
    e, dt = tr["episode"], float(tr["ts"][1] - tr["ts"][0])
    start = float(np.hypot(e["start_x"] - e["source_x"], e["start_y"] - e["source_y"]))
    end = float(tr["d"][-int(round(4. / dt)):].mean())
    return bool((start - end) / max(start, 1e-6) >= .45 and end <= 2.5)


def swapped(b, c=None):
    """Second cue BR swaps the touch responses; third cue CR swaps them again."""
    return (b == "BR") != (c == "CR")


def _expected(site, b, c=None):
    return {"anterior": "posterior", "posterior": "anterior"}[site] if swapped(b, c) else site


def score_case(case, traces):
    """{component: passed?} of one case; the case passes when all components do."""
    t = case["family"]
    g = {name: traces[e["id"]] for name, e in episodes(case).items()}
    if t == "F1":
        m = g["main"]
        return dict(approach=bool(_at(m, "r", 22.) - _at(m, "r", 50.) >= 1.
                                  and _at(m, "path", 50.) - _at(m, "path", 22.) >= 2.),
                    chemotaxis=_chemotaxis_passed(g["tan"]))
    if t == "F2":
        m = g["main"]
        near = np.abs(m["c"][_in(m, 54., 64.)] - .80) <= .08
        return dict(band=bool(float(near.sum() * float(m["ts"][1] - m["ts"][0])) >= 8. - 1e-9))
    if t == "F3":
        return dict(high=_reached(g["high"], "high"), low=_reached(g["low"], "low"))
    if t == "F4":
        return dict(anterior_reversal=touch_response(g["ant"], g["sham"], TOUCH_T, "anterior"),
                    posterior_acceleration=touch_response(g["post"], g["sham"], TOUCH_T, "posterior"))
    if t == "F5":
        burst, restored, control = g["burst"], g["burst_post"], g["control"]
        path = [_at(x, "path", 64.) - _at(x, "path", 22.) for x in (burst, restored, control)]
        return dict(retreat=bool(_mean(burst, "c", 54., 64.) <= .30),
                    restored=bool(_mean(restored, "c", 59., 64.) >= .55),
                    path=bool(path[2] > 0 and min(path[:2]) >= .8 * path[2]))
    if t == "F6":
        touched, sham, target = g["touch"], g["sham"], TARGET[case["cue"]]
        error = [float(np.abs(x["c"][_in(x, 54., 64.)] - target).mean()) for x in (touched, sham)]
        return dict(escape=touch_response(touched, sham, TOUCH_T, case["site"]),
                    resume=bool(error[0] <= .10 and abs(error[0] - error[1]) <= .05))
    combos = [(None, b, None) for b in CUE_PAIRS["B"]] if t == "G1" else combinations(t)
    out = {}
    for combo in combos:
        name = _label(combo)
        for k, (onset, site, _) in enumerate(case["touches"]):
            out[f"{name}_t{k+1}"] = touch_response(g[f"touch_{name}"], g[f"ref_{name}"], onset,
                                                   _expected(site, *combo[1:]))
        if t != "G1":
            out[f"nav_{name}"] = _reached(g[f"touch_{name}"], combo[0])
    return out


def evaluate(net, level, cases, steps_ms=STEPS_MS, **kw):
    """Score a network on a panel. Returns the pass count of every test at every time step and the joint result."""
    counts, rows = {}, {}
    for dt in steps_ms:
        traces = simulate(net, level, cases, dt_ms=dt, **kw)
        rows[dt] = {c["id"]: score_case(c, traces) for c in cases}
        for c in cases:
            n = counts.setdefault(c["family"], {}).setdefault(f"{dt:g}ms", [0, 0])
            n[0] += all(rows[dt][c["id"]].values())
            n[1] += 1
    tests = {t: dict(name=NAMES[t], passes=n, passed=all(4 * k >= 3 * m for k, m in n.values()))
             for t, n in counts.items()}
    return dict(passed=all(t["passed"] for t in tests.values()), tests=tests,
                cases={f"{dt:g}ms": r for dt, r in rows.items()})
