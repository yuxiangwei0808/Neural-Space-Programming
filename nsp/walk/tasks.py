"""Walking tests and their scoring.

  H1 upright walking  20 s without a goal: posture, joint limits, steps by every leg in every second, forward travel
  H2 cued goal        reach the goal named by a cue that ended 8 s before the goals appear
  H3 threat           stop during a looming threat, then walk again
  H4 combined         a threat during the delay of H2: stop, resume, and still reach the named goal
  memory controls     H2 with all activity erased at 5 s (choice must fail), and with the cue shown again after the
                      erasure (choice must return)

Every test has 20 nominal trials, the same 20 at half the time step, and 20 with floor friction or actuator gain
changed by 5 or 10%. A network passes with 16 of 20 in each of these twelve sets, at most 24 of 40 correct choices
after erasure and at least 32 of 40 after the second cue.
"""
import hashlib
import random

import numpy as np

TESTS = ("H1", "H2", "H3", "H4")
NAMES = dict(H1="upright walking", H2="cued goal", H3="threat", H4="combined")
SPLITS = ("nominal", "shifted", "nominal_finer")
STEPS = dict(base=(.25, .00005), finer=(.125, .000025))    # neural ms, physics s
DURATION_S = 20.
RECORD_S = .005
CUE_END_S, SOURCES_ON_S = 1., 9.
LOOMING = dict(H3=(12., 13.5), H4=(4., 5.5))
GEOMETRY = dict(forward_mm=16., lateral_mm=1.5)
RESET_S, RECUE = 5., (5., 6.)
N_TEST, PASS = 20, 16
N_MEMORY, ERASED_MAX, RECUED_MIN = 40, 24, 32


# ------------------------------------------------------------------------------------------------------ cases
def timeline(test, a_side=1, looming=None, cue_end=CUE_END_S, recue=None):
    if test in ("H1", "H3"):
        return dict(cue_end_s=0., sources_on_s=None, looming=list(looming or LOOMING["H3"]) if test == "H3" else None)
    t = dict(cue_end_s=cue_end, sources_on_s=SOURCES_ON_S, a_side=int(a_side), **GEOMETRY)
    t["looming"] = list(looming or LOOMING["H4"]) if test == "H4" else None
    if recue:
        t["recue"] = list(recue)
    return t


def held_out_cases(key):
    """The 320 held-out trials. `key` is the string their seeds are derived from (results/walk/panel.json)."""
    def generator(block):
        return random.Random(int(hashlib.sha256(f"exp14-sealed_v7|{key}|{block}".encode()).hexdigest()[:8], 16))

    def balanced(rng, n):
        combos = [(c, s) for c in (0, 1) for s in (1, -1)] * (n // 4)
        rng.shuffle(combos)
        return combos

    out = []
    for test in TESTS:
        rng = generator(test)
        changed = ["friction", "gain"] * (N_TEST // 2)
        rng.shuffle(changed)
        for split in ("nominal", "shifted"):
            for i, (cue, side) in enumerate(balanced(rng, N_TEST)):
                if test in ("H1", "H3"):
                    cue, side = 0, 1
                seed = rng.randrange(10 ** 6, 10 ** 9)
                cue_end, looming, shift = CUE_END_S, None, None
                if split == "shifted":
                    pct = rng.choice((-10, -5, 5, 10))
                    shift = dict(friction_pct=pct if changed[i] == "friction" else 0,
                                 gain_pct=pct if changed[i] == "gain" else 0)
                    if test in ("H2", "H4"):
                        cue_end = round(rng.uniform(.8, 1.2), 2)
                    if test in ("H3", "H4"):
                        d = round(rng.uniform(-.5, .5), 2)
                        looming = tuple(round(x + d, 2) for x in LOOMING[test])
                c = dict(id=f"{test}_sealed_{split}_{i:02d}", family=test, kind="family", split=split, context=cue,
                         a_side=side, seed=seed, step="base", shift=shift,
                         timeline=timeline(test, side, looming, cue_end))
                out.append(c)
                if split == "nominal":
                    out.append(dict(c, id=c["id"] + "_finer", split="nominal_finer", step="finer"))
    rng = generator("memctl")
    for kind in ("reset", "recue"):
        for i, (cue, side) in enumerate(balanced(rng, N_MEMORY)):
            out.append(dict(id=f"sealed_memctl_{kind}_{i:02d}", family="H2", kind=kind, split=kind, context=cue,
                            a_side=side, seed=rng.randrange(10 ** 6, 10 ** 9), step="base", shift=None,
                            timeline=timeline("H2", side, recue=RECUE if kind == "recue" else None),
                            reset=dict(time_s=RESET_S, indices="all")))
    return out


# ------------------------------------------------------------------------------------------------------ scoring
def _speed(m):
    w = int(round(.05 / RECORD_S))
    return m[w:, 0], np.linalg.norm(m[w:, 1:3] - m[:-w, 1:3], axis=1) / (w * RECORD_S)


def _stands(m, joints, neutral, weight):
    """Upright and carried by the feet in 95% of the samples after 0.5 s, joints within 1.2 rad of neutral."""
    ok = (m[:, 3] >= 1.) & (m[:, 4] >= .8) & (m[:, 5] >= .05 * weight)
    ok &= m[:, 6] / np.maximum(m[:, 5] + m[:, 6], 1e-12) <= .05
    support, deviation = float(ok[m[:, 0] >= .5].mean()), float(np.max(np.abs(joints - neutral)))
    return (dict(posture=support >= .95, joint_limits=deviation <= 1.2),
            dict(support_fraction=round(support, 4), max_joint_dev_rad=round(deviation, 3)))


def _steps_of_each_leg(t, contact, minimum=3):
    """Times at which each leg, after at least 15 ms in the air, has been down for 15 ms."""
    out = []
    for leg in range(6):
        times, swing, stance, armed = [], 0, 0, False
        for ti, down in zip(t, contact[:, leg]):
            if ti < .5:
                continue
            if not down:
                swing, stance = swing + 1, 0
                armed |= swing >= minimum
            else:
                swing, stance = 0, stance + 1
                if armed and stance >= minimum:
                    times.append(float(ti))
                    armed = False
        out.append(times)
    return out


def _walks(m, heading, weight):
    t, xy = m[:, 0], m[:, 1:3]
    forward = float(np.sum(np.diff(xy, axis=0) * np.column_stack((np.cos(heading[:-1]), np.sin(heading[:-1])))))
    steps = _steps_of_each_leg(t, m[:, 8:] >= .01 * weight)
    edges = np.r_[np.arange(.5, DURATION_S - 1., 1.), DURATION_S + 1e-9]
    count = np.array([[np.sum((np.asarray(s) >= a) & (np.asarray(s) < b)) for a, b in zip(edges[:-1], edges[1:])]
                      for s in steps])
    h = np.unwrap(heading)
    start = int(round(.5 / RECORD_S))
    turn = float(np.degrees(np.max(np.abs(h[start:] - h[start]))))
    return (dict(cycles_throughout=bool((count >= 1).all()), forward=forward >= 4., heading=turn <= 90.),
            dict(forward_mm=round(forward, 2), windows_without_cycle=int((count == 0).sum()),
                 step_hz=round(float(np.mean([len(s) for s in steps]) / (DURATION_S - .5)), 2),
                 max_heading_change_deg=round(turn, 1),
                 final_heading_change_deg=round(float(np.degrees(h[-1] - h[start])), 1)))


def _reaches_goal(m, heading, t, context):
    i = int(round(t["sources_on_s"] / RECORD_S))
    psi, side = float(heading[i]), int(t["a_side"])
    c, s = np.cos(psi), np.sin(psi)
    origin, frame = m[i, 1:3].copy(), np.array([[c, -s], [s, c]])
    centers = origin + np.array([[t["forward_mm"], side * t["lateral_mm"]],
                                 [t["forward_mm"], -side * t["lateral_mm"]]]) @ frame.T
    xy = m[m[:, 0] >= m[-1, 0] - .25 + 1e-9, 1:3]
    goal = np.linalg.norm(xy - centers[context], axis=1).mean()
    other = np.linalg.norm(xy - centers[1 - context], axis=1).mean()
    end = (xy.mean(0) - origin) @ frame
    lateral = float(end[1] * (side if context == 0 else -side))
    return (dict(margin=bool(other - goal >= 1.25), lateral=bool(lateral >= .8)),
            dict(margin_mm=round(float(other - goal), 3), lateral_towards_target_mm=round(lateral, 3),
                 dist_target_mm=round(float(goal), 3), dist_other_mm=round(float(other), 3),
                 forward_after_onset_mm=round(float(end[0]), 2)))


def _stops_and_resumes(m, looming):
    on, off = looming
    t, v = _speed(m)
    before, during, after = (float(v[(t >= a) & (t < b)].mean()) for a, b in (
        (on - .7, on), (off - .3, off), (off + 1., off + 2.)))
    return (dict(stop=bool(before >= .5 and during <= .5 * before and during <= .5),
                 resume=bool(before >= .5 and after >= .5 * before)),
            dict(pre_speed_mm_s=round(before, 3), stop_speed_mm_s=round(during, 3), resume_speed_mm_s=round(after, 3),
                 stop_ratio=round(during / before, 3) if before > 0 else None,
                 resume_ratio=round(after / before, 3) if before > 0 else None))


def score(case, m, heading, joints, neutral, weight, context=None):
    """Checks and measurements of one complete recording. `context` scores against another goal than the cued one."""
    test, t = case["family"], case["timeline"]
    context = int(case["context"]) if context is None else context
    parts = [_stands(m, joints, neutral, weight)]
    if test == "H1":
        parts.append(_walks(m, heading, weight))
    if test in ("H3", "H4"):
        parts.append(_stops_and_resumes(m, t["looming"]))
    if test in ("H2", "H4"):
        parts.append(_reaches_goal(m, heading, t, context))
    checks = {k: v for c, _ in parts for k, v in c.items()}
    return dict(passed=all(checks.values()), checks=checks, metrics={k: v for _, x in parts for k, v in x.items()})


def complete(m, heading, joints, warnings):
    n = int(round(DURATION_S / RECORD_S)) + 1
    return bool(m.shape == (n, 14) and heading.shape == (n,) and joints.shape == (n, 42)
                and all(np.isfinite(x).all() for x in (m, heading, joints)) and not any(warnings)
                and np.allclose(m[:, 0], np.arange(n) * RECORD_S, atol=1e-8, rtol=0))


def summarize(rows):
    """Pass counts, and the final decision. `passed` is None (not decided) with fewer than all 320 trials."""
    tests = {t: {s: sum(r["passed"] for r in rows if r["kind"] == "family" and r["family"] == t and r["split"] == s)
                 for s in SPLITS} for t in TESTS}
    memory = {k: sum(bool(r["valid"] and r["checks"].get("margin") and r["checks"].get("lateral"))
                     for r in rows if r["kind"] == k) for k in ("reset", "recue")}
    main = sum(r["kind"] == "family" and r["family"] == "H4" and r["split"] == "nominal" for r in rows)
    walks = all(n >= PASS for t in tests.values() for n in t.values())
    remembers = memory["reset"] <= ERASED_MAX and memory["recue"] >= RECUED_MIN
    return dict(passed=bool(walks and remembers) if len(rows) == 320 else None, tests=tests, memory=memory,
                task_accuracy=tests["H4"]["nominal"] / max(1, main), trials=len(rows))
