"""Train the 302-cell navigation network by backpropagation through a differentiable copy of the nsp.nav simulator.

The network has the cells, signs, bounds and wiring freedom of nsp.nav, at the two-cue level. Every update simulates
eight new cases of each of the eight tests, with the test's membrane noise, and follows the gradient of a loss that
restates the pass rules as margins. The time between cue and release grows from 7 s to the full 22 s. The three best
networks on the development cases are kept and compared at both time steps at the end.

  python baselines/nav.py --seed 0 --out runs/nav        one run of the paper (a GPU is needed in practice)
  python baselines/nav.py --smoke --out runs/smoke       two small updates on a CPU
"""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nsp.nav import tasks  # noqa: E402
from nsp.nav.cells import LEVEL_TESTS, cell_table  # noqa: E402
from nsp.nav.network import BOUNDS, WEIGHT_MAX, Network, save, size, validate  # noqa: E402
from nsp.nav.simulator import (ARENA, C_HOLD, CHANNELS, EPISODE_S, HEAD_ANGLE_MAX, HEAD_LENGTH, HOLD_S,  # noqa: E402
                               NOISE_BLOCK_MS, NOISE_SD, SPEED_MAX, STEERING, TARGET, TAU_DERIVATIVE, TAU_HEAD,
                               current_noise, radius_at)

LEVEL = "K2"
TESTS = LEVEL_TESTS[LEVEL]
CELLS = cell_table(LEVEL)
N = CELLS["n"]
UPDATES = 7000
LEARNING_RATE = .01
CASES = 8                                  # cases per test and update
HOLDS = ((0., 7.), (.08, 11.), (.16, 16.), (.26, 22.))     # from this share of training on: cue to release in s
CHECK = 100                                # updates between development scores
REMAT = 100                                # steps recomputed together in the backward pass
EPISODES = dict(F1=1, F2=1, F3=2, F4=3, F5=3, F6=2, G1=4, G2=8)       # compound episodes per case
SENSORS = 12                               # salt on, salt off, stretch dorsal, stretch ventral, 6 cues, 2 touches


# ------------------------------------------------------------------------------------------------------ network
def _wiring():
    """Which cells read each sensor, and how the motor groups set speed and head bend."""
    sensors, motors = np.zeros((SENSORS, N)), np.zeros((N, 2))
    on, off = CELLS["idx_salt"]
    groups = [[on], [off], CELLS["idx_proprio_dorsal"], CELLS["idx_proprio_ventral"],
              *([CELLS["cue_index"][ch]] for ch in CHANNELS), CELLS["idx_ant_touch"], CELLS["idx_post_touch"]]
    for i, group in enumerate(groups):
        sensors[i, group] = 1.
    for k, (plus, minus) in enumerate((("fwd", "bwd"), ("dorsal", "ventral"))):
        for name, sign in ((plus, 1.), (minus, -1.)):
            group = CELLS["idx_motor_" + name]
            motors[group, k] += sign / len(group)
    return sensors, motors


SENSOR_CELLS, MOTOR_CELLS = _wiring()


def initial_parameters(seed):
    """Very weak random connections; the backward and ventral motor cells rest lower, so the body moves forward."""
    rng = np.random.default_rng(seed)
    values = {k: np.full(N, v) for k, v in dict(tau_m=55., e_leak=-58., theta=-40., beta=.30, input_gain=30.,
                                                bias=0.).items()}
    for group, rest in (("fwd", -42.), ("bwd", -64.), ("dorsal", -46.), ("ventral", -54.)):
        values["e_leak"][CELLS["idx_motor_" + group]] = rest
    p = dict(w=-9.916 + .5 * rng.standard_normal((N, N)), gap=-11.219 + .5 * rng.standard_normal((N, N)),
             sign=.6 + .25 * rng.standard_normal(N))
    for k, (lo, hi) in BOUNDS.items():
        u = np.clip((values[k] - lo) / (hi - lo), 1e-6, 1 - 1e-6)
        p[k] = np.log(u / (1 - u))
    return {k: jnp.asarray(v, jnp.float32) for k, v in p.items()}


def constrain(p):
    """Free parameters to a network inside the bounds. Cells whose sign is not fixed by a known transmitter learn it:
    the forward pass uses the hard sign, the backward pass the slope of tanh."""
    fixed = jnp.asarray(CELLS["fixed_signs"], jnp.float32)
    soft, hard = jnp.tanh(p["sign"]), jnp.where(p["sign"] >= 0, 1., -1.)
    signs = jnp.where(fixed == 0, soft + jax.lax.stop_gradient(hard - soft), fixed)
    w = WEIGHT_MAX * jax.nn.sigmoid(p["w"]) * (1. - jnp.eye(N))
    gap = jnp.triu(WEIGHT_MAX * jax.nn.sigmoid(p["gap"]), 1)
    q = {k: lo + (hi - lo) * jax.nn.sigmoid(p[k]) for k, (lo, hi) in BOUNDS.items()}
    q["input_gain"] = q["input_gain"] * jnp.asarray(CELLS["input_mask"], jnp.float32)
    q.update(excitation=w * jnp.maximum(signs, 0.)[:, None], inhibition=w * jnp.maximum(-signs, 0.)[:, None],
             gap=gap + gap.T)
    return q


def to_network(p):
    q = {k: np.asarray(v, np.float64) for k, v in constrain(p).items()}
    fixed = CELLS["fixed_signs"]
    signs = np.where(fixed == 0, np.where(np.asarray(p["sign"]) >= 0, 1, -1), fixed).astype(np.int8)
    return validate(Network(sparse.csr_matrix(q["excitation"] - q["inhibition"]), sparse.csr_matrix(q["gap"]), signs,
                            {k: np.clip(q[k], *BOUNDS[k]) for k in BOUNDS}), CELLS)


# ------------------------------------------------------------------------------------------------------ simulation
def pack(episodes, dt_ms, replay_noise=False):
    """Episodes of one kind as arrays, and what they share: steps, release step, mode and time step.

    `replay_noise` adds the membrane noise that nsp.nav gives these episodes; training draws its own."""
    first, B = episodes[0], len(episodes)
    events = np.zeros((B, 8, 4))                      # sensor - 4, start ms, stop ms, amplitude
    events[:, :, 1] = 1e9
    for b, e in enumerate(episodes):
        rows = [(CHANNELS.index(ch), round(t0 * 1000), round(t1 * 1000), 1.) for t0, t1, ch in e["cues"]]
        rows += [(6 if site == "anterior" else 7, round(t * 1000), round((t + length) * 1000), amplitude)
                 for t, site, amplitude, length in e["touches"]]
        for i, row in enumerate(rows):
            events[b, i] = row
    out = dict(events=events, **{k: np.array([float(e[k]) for e in episodes]) for k in (
        "start_x", "start_y", "start_heading_rad", "init_phi_rad", "source_x", "source_y", "sigma_mm")})
    steps = int(round(first["duration_s"] * 1000 / dt_ms))
    chemotaxis = first["mode"] == "chemotaxis"
    if chemotaxis:
        out["concentration_noise"] = np.stack([
            np.random.default_rng(e["sensory_seed"]).normal(0., e["sensory_noise"], steps) for e in episodes], 1)
    elif replay_noise:
        noise = {s: current_noise(s, first["duration_s"], NOISE_SD, N) for s in {e["noise_seed"] for e in episodes}}
        out["noise"] = np.stack([noise[e["noise_seed"]] for e in episodes], 1)
    return out, (steps, int(round(first["hold_s"] * 1000 / dt_ms)), chemotaxis, float(dt_ms))


def simulate(q, b, shape, key=None, readout=None, remat=False):
    """The equations of nsp.nav.simulator.run_batch in JAX. Returns traces (step, episode).

    `key` draws fresh membrane noise, shared by the episodes of one case. `readout` is the auxiliary cue decoder."""
    steps, release, chemotaxis, dt = shape
    dt_s = dt / 1000.
    b = {k: jnp.asarray(v, jnp.float32) for k, v in b.items()}
    B = b["start_x"].shape[0]
    falloff = 1. / (2. * b["sigma_mm"] ** 2)
    sensors = jnp.asarray(SENSOR_CELLS, jnp.float32) * q["input_gain"][None]
    motors = jnp.asarray(MOTOR_CELLS, jnp.float32)
    coupling = jnp.concatenate([q["excitation"], q["inhibition"]], 1)
    gap_sum, rest = q["gap"].sum(1), q["e_leak"] + q["bias"]
    channel = jax.nn.one_hot(b["events"][:, :, 0].astype(int), 8) * b["events"][:, :, 3:4]
    block = int(NOISE_BLOCK_MS / dt)

    def nose(x, y, angle):
        return x + HEAD_LENGTH * jnp.cos(angle) - b["source_x"], y + HEAD_LENGTH * jnp.sin(angle) - b["source_y"]

    def concentration(x, y, angle):
        nx, ny = nose(x, y, angle)
        return jnp.exp(-(nx ** 2 + ny ** 2) * falloff)

    def step(carry, k):
        x, y, theta, phi, c_prev, dc, path, v = carry
        held = (k < release) & (not chemotaxis)
        c = concentration(x, y, theta + phi)
        if chemotaxis:
            c = jnp.clip(c + b["concentration_noise"][k], 0., 1.5)
        c = jnp.where(held, C_HOLD, c)
        dc = dc + dt_s / TAU_DERIVATIVE * ((c - c_prev) / dt_s - dc)
        now = k * dt
        live = ((now >= b["events"][:, :, 1]) & (now < b["events"][:, :, 2])).astype(jnp.float32)
        sensed = jnp.stack([jnp.clip(.2 * c + 8. * jax.nn.relu(dc), 0., 2.),
                            jnp.clip(.2 * (1. - c) + 8. * jax.nn.relu(-dc), 0., 2.),
                            jax.nn.relu(-phi / HEAD_ANGLE_MAX), jax.nn.relu(phi / HEAD_ANGLE_MAX)], 1)
        drive = jnp.concatenate([sensed, jnp.einsum("be,bec->bc", live, channel)], 1) @ sensors
        if "noise" in b:
            drive = drive + b["noise"][k // block]
        elif key is not None:
            draw = jax.random.normal(jax.random.fold_in(key, k // block), (B, N))
            drive = drive + (NOISE_SD * draw)[b["case"].astype(int)]

        s = jax.nn.sigmoid(jnp.clip(q["beta"] * (v - q["theta"]), -30., 30.))
        g = s @ coupling
        ge, gi = g[:, :N], g[:, N:]
        total = 1. + ge + gi + gap_sum
        v_inf = (rest + drive - 80. * gi + v @ q["gap"]) / total
        v = jnp.clip(v_inf + (v - v_inf) * jnp.exp(-dt * total / q["tau_m"]), -110., 50.)

        speed, bend = jnp.split(s @ motors, 2, 1)
        vel = jnp.where(held, 0., SPEED_MAX * speed[:, 0])
        turned = jnp.clip(phi + dt_s / TAU_HEAD * (HEAD_ANGLE_MAX * bend[:, 0] - phi), -HEAD_ANGLE_MAX, HEAD_ANGLE_MAX)
        phi = jnp.where(held, 0., turned)
        theta = jnp.where(held, theta, theta + STEERING * (jax.nn.relu(vel) / .25) * phi * dt_s)
        x = jnp.clip(x + vel * jnp.cos(theta) * dt_s, -ARENA, ARENA)
        y = jnp.clip(y + vel * jnp.sin(theta) * dt_s, -ARENA, ARENA)
        path = path + jnp.abs(vel) * dt_s
        nx, ny = nose(x, y, theta + phi)
        out = dict(vel=vel, phi=phi, c=c, r=jnp.sqrt(nx ** 2 + ny ** 2 + 1e-12), path=path,
                   d=jnp.sqrt((x - b["source_x"]) ** 2 + (y - b["source_y"]) ** 2 + 1e-12))
        if readout is not None:
            out["cues"] = s @ readout["W"] + readout["b"]
        return (x, y, theta, phi, c, dc, path, v), out

    x, y, theta, phi = (b[k] for k in ("start_x", "start_y", "start_heading_rad", "init_phi_rad"))
    c0 = concentration(x, y, theta + phi) if chemotaxis else jnp.full(B, C_HOLD)
    carry = (x, y, theta, phi, c0, jnp.zeros(B), jnp.zeros(B), jnp.broadcast_to(q["e_leak"], (B, N)))
    if not remat:
        return jax.lax.scan(step, carry, jnp.arange(steps))[1]
    inner = jax.checkpoint(lambda carry, ks: jax.lax.scan(step, carry, ks))
    out = jax.lax.scan(inner, carry, jnp.arange(steps).reshape(-1, REMAT))[1]
    return {k: v.reshape((steps,) + v.shape[2:]) for k, v in out.items()}


# ------------------------------------------------------------------------------------------------------ training cases
def training_case(test, seed, update, j, n):
    """A case like those of nsp.nav.tasks.make_cases, from seeds that neither panel uses."""
    index = update * n + j
    rng = np.random.default_rng(tasks.seed_from(f"v3|{LEVEL}|{test}|{seed}|{update}|{j}"))
    bit = [(index // k) % 2 == 0 for k in (1, 2, 4)]
    magnitude, angle = float(rng.uniform(0., math.pi)), float(rng.uniform(-math.pi, math.pi))
    a = [round(float(x), 3) for x in rng.uniform(*tasks.AMPLITUDES, size=3)]
    sign = 1. if bit[dict(F6=2, G1=1, G2=1).get(test, 0)] else -1.
    c = dict(id=f"{test}_{j}", family=test, release_angle_rad=angle, heading_offset_rad=sign * magnitude,
             noise_seed=int(rng.integers(1, 2 ** 31 - 1)))
    if test == "F1":
        direction, distance = float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(3.5, 7.5))
        sx, sy = float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-1.5, 1.5))
        x, y = sx + distance * math.cos(direction), sy + distance * math.sin(direction)
        heading = math.atan2(sy - y, sx - x) + sign * float(rng.uniform(.3, 2.8))
        c.update(cue="high", tan_case=dict(
            id="plain", start_x=x, start_y=y, start_heading_rad=heading, source_x=sx, source_y=sy,
            sigma_mm=float(rng.uniform(3.5, 5.5)), sensory_noise=.015, noise_seed=int(rng.integers(40000, 90000)),
            init_phi_rad=.05 if bit[0] else -.05))
    elif test == "F2":
        c.update(cue="high", heading_offset_rad=math.radians(90. * (index % 4)))
    elif test == "F3":
        c.update(cue=None)
    elif test == "F4":
        c.update(cue="high" if bit[1] else "low", amp_ant=a[0], amp_post=a[1])
    elif test == "F5":
        c.update(cue="high", amp_tap=a[0], amp_post=a[1])
    elif test == "F6":
        c.update(cue="high" if bit[0] else "low", site="anterior" if bit[1] else "posterior", amp=a[0])
    else:
        sites = ("anterior", "posterior", "anterior") if bit[0] else ("posterior", "anterior", "posterior")
        c.update(cue_a="high" if bit[2] else "low")
        times = tasks.G1_TOUCH_T if test == "G1" else tasks.G2_TOUCH_T
        c.update(touches=[[t, s, x] for t, s, x in zip(times, sites, a)])
    return c


def with_hold(ep, hold):
    """The episode with a shorter time between cue and release; everything after the release moves with it."""
    shift = hold - HOLD_S
    return dict(ep, duration_s=EPISODE_S + shift, hold_s=hold, touches=[(t + shift, *x) for t, *x in ep["touches"]])


def training_batch(seed, update, n, hold):
    """Compound episodes, plain chemotaxis episodes and the quantities the loss needs."""
    cases = {t: [training_case(t, seed, update, j, n) for j in range(n)] for t in TESTS}
    compound, plain, which = [], [], []
    for i, c in enumerate(c for t in TESTS for c in cases[t]):
        for name, ep in tasks.episodes(c).items():
            if name == "tan":
                plain.append(ep)
            else:
                compound.append(with_hold(ep, hold))
                which.append(i)
    b, shape = pack(compound, 10.)
    b["case"] = np.array(which)
    plain, plain_shape = pack(plain, 10.)
    shown = [{ch for *_, ch in e["cues"]} for e in compound]

    def anterior(sites):
        return np.array([[float(s == "anterior") for s in row] for row in sites])
    labels = dict(
        plain_start=np.hypot(plain["start_x"] - plain["source_x"], plain["start_y"] - plain["source_y"]),
        cue_a=np.array([int("high" not in s) for s in shown]), cue_b=np.array([int("BR" in s) for s in shown]),
        has_b=np.array([float(bool(s & {"BL", "BR"})) for s in shown]),
        target_f4=np.array([radius_at(TARGET[c["cue"]]) for c in cases["F4"]]),
        target_f6=np.array([radius_at(TARGET[c["cue"]]) for c in cases["F6"]]),
        level_f6=np.array([TARGET[c["cue"]] for c in cases["F6"]]),
        anterior_f6=anterior([[c["site"]] for c in cases["F6"]])[:, 0],
        anterior_g1=anterior([[s for _, s, _ in c["touches"]] for c in cases["G1"]]),
        anterior_g2=anterior([[s for _, s, _ in c["touches"]] for c in cases["G2"]]))
    return b, plain, labels, shape, plain_shape


# ------------------------------------------------------------------------------------------------------ loss
def above(x, threshold, margin, scale):
    """Zero once x exceeds the pass threshold by the margin, then linear."""
    return jax.nn.relu(threshold + margin - x) / scale


def below(x, threshold, margin, scale):
    return jax.nn.relu(x - (threshold - margin)) / scale


def loss_fn(o, plain, lab, n, hold):
    """Pass rules of the eight tests as margins, distance to the target radius, forward speed and cue decoding."""
    dt_s, shift = .01, hold - HOLD_S                  # times below are those of the full 22 s hold
    H, L = radius_at(TARGET["high"]), radius_at(TARGET["low"])
    first = dict(zip(TESTS, np.cumsum([0] + [n * EPISODES[t] for t in TESTS])))
    k0 = int(round(hold / dt_s))
    after = np.arange(k0, o["vel"].shape[0]) * dt_s - shift

    def traces(test, j):
        index = first[test] + j + EPISODES[test] * np.arange(n)
        return {k: v[:, index] for k, v in o.items()}

    def at(t):
        return max(int(round((t + shift) / dt_s)) - 1, 0)

    def window(t0, t1):
        return slice(int(round((t0 + shift) / dt_s)), int(round((t1 + shift) / dt_s)))

    def moved_in(t, t1=64.):
        return t["r"][at(22.)] - t["r"][at(t1)]

    def end_level(t):
        return t["c"][window(59., 64.)].mean(0)

    def travelled(t, t1=64.):
        return t["path"][at(t1)] - t["path"][at(22.)]

    def reaches(t, high):
        if high:
            return above(end_level(t), .55, .05, .1) + above(moved_in(t), 1., .3, 1.)
        return below(end_level(t), .25, .05, .1) + above(-moved_in(t), 1., .3, 1.)

    def touch(touched, reference, onset, anterior):
        """Reversal after an anterior touch, acceleration after a posterior one, against the touch-free copy."""
        v, u = touched["vel"], reference["vel"]
        during = window(onset + .1, onset + 2.)
        a, h = v[during], u[during]
        before, later = v[window(onset - 2., onset - .1)].mean(0), v[window(onset + 3.5, onset + 7.5)].mean(0)
        both = above(before, .08, .02, .1) + above(h.min(0), .04, .02, .1)
        reverse = (below(a.min(0), -.08, .02, .1) + below(a.min(0) - h.min(0), -.14, .02, .1)
                   + below(a.mean(0) - h.mean(0), -.06, .02, .1) + above(later, .06, .02, .1))
        accelerate = above(a.min(0), 0., .02, .1) + jnp.minimum(above(a.max(0) - h.max(0), .06, .02, .1),
                                                                above(a.mean(0) - h.mean(0), .03, .02, .1))
        return both + jnp.where(anterior > .5, reverse, accelerate)

    def off_target(t, radius, retreat=False, restore=False):
        """Mean distance from the target radius after release, in units of the starting radius."""
        goal = jnp.broadcast_to(jnp.asarray(radius), (n,))[None] * jnp.ones((len(after), 1))
        if retreat:
            goal = jnp.where((after >= 33.)[:, None], radius_at(.25), goal)
        if restore:
            goal = jnp.where((after >= 40.)[:, None], H, goal)
        return jnp.abs(t["r"][k0:] - goal).mean(0) / radius_at(C_HOLD)

    rules, distance = {}, []
    t = traces("F1", 0)
    end = plain["d"][-int(round(4. / dt_s)):].mean(0)
    rules["F1"] = .5 * (above(moved_in(t, 50.), 1., .3, 1.) + above(travelled(t, 50.), 2., .3, 1.)
                        + above((lab["plain_start"] - end) / lab["plain_start"], .45, .05, .1)
                        + below(end, 2.5, .3, 1.))
    distance.append(off_target(t, H).mean())

    t = traces("F2", 0)
    error = jnp.abs(t["c"][window(54., 64.)] - TARGET["high"])
    eight_seconds = jnp.sort(error, axis=0)[int(math.ceil(8. / dt_s - 1e-9)) - 1]
    rules["F2"] = below(eight_seconds, .08, .02, .1) + .5 * jax.nn.relu(error - .06).mean(0) / .1
    distance.append(off_target(t, H).mean())

    high, low = traces("F3", 0), traces("F3", 1)
    rules["F3"] = .5 * (reaches(high, True) + reaches(low, False))
    distance.append(.5 * (off_target(high, H) + off_target(low, L)).mean())

    ant, post, sham = (traces("F4", j) for j in range(3))
    rules["F4"] = .5 * (touch(ant, sham, tasks.TOUCH_T, jnp.ones(n)) + touch(post, sham, tasks.TOUCH_T, jnp.zeros(n)))
    distance.append(sum(off_target(t, lab["target_f4"]) for t in (ant, post, sham)).mean() / 3.)

    burst, restored, control = (traces("F5", j) for j in range(3))
    length = travelled(control)
    rules["F5"] = (below(burst["c"][window(54., 64.)].mean(0), .30, .05, .1) + above(end_level(restored), .55, .05, .1)
                   + above(travelled(burst), .8 * length, .3, 1.) + above(travelled(restored), .8 * length, .3, 1.)
                   + jnp.where(length > 0, 0., 1. + jax.nn.relu(-length))) / 3.
    distance.append((off_target(burst, H, retreat=True) + off_target(restored, H, retreat=True, restore=True)
                     + off_target(control, H)).mean() / 3.)

    touched, sham = traces("F6", 0), traces("F6", 1)
    e1, e0 = (jnp.abs(t["c"][window(54., 64.)] - lab["level_f6"]).mean(0) for t in (touched, sham))
    rules["F6"] = .5 * (touch(touched, sham, tasks.TOUCH_T, lab["anterior_f6"]) + below(e1, .10, .02, .1)
                        + below(jnp.abs(e1 - e0), .05, .02, .1))
    distance.append(.5 * (off_target(touched, lab["target_f6"]) + off_target(sham, lab["target_f6"])).mean())

    total = 0.
    for b in range(2):                                # the second cue BR inverts the touch rule
        touched, reference = traces("G1", 2 * b), traces("G1", 2 * b + 1)
        for k, onset in enumerate(tasks.G1_TOUCH_T):
            site = lab["anterior_g1"][:, k]
            total = total + touch(touched, reference, onset, 1. - site if b else site)
    rules["G1"] = total / 6.

    total, far = 0., 0.
    for a in range(2):                                # first cue high or low, second cue BL or BR
        for b in range(2):
            touched, reference = traces("G2", 4 * a + 2 * b), traces("G2", 4 * a + 2 * b + 1)
            for k, onset in enumerate(tasks.G2_TOUCH_T):
                site = lab["anterior_g2"][:, k]
                total = total + touch(touched, reference, onset, 1. - site if b else site)
            total = total + reaches(touched, a == 0)
            far = far + off_target(touched, L if a else H)
    rules["G2"] = total / 12.
    distance.append(far.mean() / 4.)

    rules = {t: v.mean() for t, v in rules.items()}
    keep_moving = (jax.nn.relu(.12 - o["vel"][k0:].mean(0)) / .03) ** 2
    loss = sum(rules.values()) + 10. * sum(distance) / len(distance) + keep_moving.mean()

    # A linear read-out must recover both cues during the hold. It gives the memory a gradient and is then discarded.
    log_a, log_b = jax.nn.log_softmax(o["cues"][..., :2]), jax.nn.log_softmax(o["cues"][..., 2:])
    every, decoding, count = jnp.arange(log_a.shape[1]), 0., 0
    for when in sorted({x for x in (2.2, 4., 6.2, hold * .5, hold - .1) if 2.2 <= x <= hold - .05}):
        k = int(round(when / dt_s))
        decoding, count = decoding - log_a[k, every, lab["cue_a"]].mean(), count + 1
        if when >= 6.05:
            decoding = decoding - (log_b[k, every, lab["cue_b"]] * lab["has_b"]).sum() / lab["has_b"].sum()
            count += 1
    return loss + 2. * decoding / count, rules


OPTIMIZER = optax.chain(optax.clip_by_global_norm(1.), optax.scale_by_adam())


@lru_cache(maxsize=None)
def updater(shape, plain_shape, n, hold):
    def loss(p, b, plain, labels, key):
        q = constrain(p["network"])
        o = simulate(q, b, shape, key, p["readout"], remat=True)
        return loss_fn(o, simulate(q, plain, plain_shape, remat=True), labels, n, hold)

    def update(p, state, b, plain, labels, key, rate):
        (value, rules), g = jax.value_and_grad(loss, has_aux=True)(p, b, plain, labels, key)
        norm = optax.global_norm(g)
        step, new_state = OPTIMIZER.update(g, state, p)
        fine = jnp.isfinite(value) & jnp.isfinite(norm)         # skip the update if anything overflowed

        def keep(a, b):
            return jax.tree_util.tree_map(lambda x, y: jnp.where(fine, x, y), a, b)
        new = jax.tree_util.tree_map(lambda x, s: x - rate * s, p, step)
        return keep(new, p), keep(new_state, state), value, rules, norm
    return jax.jit(update)


def learning_rate(update, updates):
    """Linear warm-up over 100 updates and a cosine down to 3%."""
    warm = max(1, min(100, updates // 50))
    return LEARNING_RATE * min(1., update / warm) * (.03 + .97 * .5 * (1 + math.cos(math.pi * (update - 1) / updates)))


def noise_key(seed, update):
    """The paper trained five seeds side by side, each with its own key."""
    key = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(17), update), 5)[seed % 5]
    return jax.random.split(key)[0]


# ------------------------------------------------------------------------------------------------------ selection
_traces = jax.jit(lambda p, b, shape: simulate(constrain(p), b, shape), static_argnums=2)


def development_score(p, steps_ms=(10.,), chunk=128):
    """(tests passed, lowest pass rate, mean pass rate) on the development cases, each at the worse time step."""
    cases, rates = tasks.development_cases(LEVEL), []
    for dt in steps_ms:
        groups, traces = {}, {}
        for c in cases:
            for e in tasks.episodes(c).values():
                groups.setdefault(e["mode"], []).append(e)
        for group in groups.values():
            for i in range(0, len(group), chunk):
                part = group[i:i + chunk]
                padded = part + part[-1:] * (min(chunk, len(group)) - len(part))
                b, shape = pack(padded, dt, replay_noise=True)
                out = {k: np.asarray(v, np.float64) for k, v in _traces(p, b, shape).items()}
                for j, e in enumerate(part):
                    traces[e["id"]] = dict({k: v[:, j] for k, v in out.items()}, ts=np.arange(shape[0]) * (dt / 1000.),
                                           episode=e)
        passed = [(c["family"], all(tasks.score_case(c, traces).values())) for c in cases]
        rates.append([np.mean([ok for t, ok in passed if t == test]) for test in TESTS])
    worst = np.min(rates, axis=0)
    return int((worst >= .75 - 1e-9).sum()), round(float(worst.min()), 4), round(float(worst.mean()), 4)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--seed", type=int, default=0, help="the paper uses 0 to 29")
    a.add_argument("--updates", type=int, default=UPDATES)
    a.add_argument("--out", type=Path, default=Path("runs/nav"))
    a.add_argument("--smoke", action="store_true", help="two updates on one case per test, no development score")
    args = a.parse_args()
    updates, n = (2, 1) if args.smoke else (args.updates, CASES)
    args.out.mkdir(parents=True, exist_ok=True)

    p = dict(network=initial_parameters(args.seed),
             readout=dict(W=jnp.asarray(np.random.default_rng(1000 + args.seed).normal(0, .01, (N, 4)), jnp.float32),
                          b=jnp.zeros(4)))
    state, start, best = OPTIMIZER.init(p), time.time(), []

    def check(update):
        score = development_score(p["network"])
        best.append((score, update, jax.tree_util.tree_map(np.asarray, p["network"])))
        best.sort(key=lambda x: x[:2], reverse=True)
        del best[3:]
        print(f"update {update} development: {score[0]} of {len(TESTS)} tests, mean {score[2]:.3f}", flush=True)

    if not args.smoke:
        check(0)
    for update in range(1, updates + 1):
        hold = 7. if args.smoke else [h for since, h in HOLDS if (update - 1) / updates >= since][-1]
        b, plain, labels, shape, plain_shape = training_batch(args.seed, update, n, hold)
        p, state, loss, rules, norm = updater(shape, plain_shape, n, hold)(
            p, state, b, plain, labels, noise_key(args.seed, update), learning_rate(update, updates))
        if update <= 3 or update % 25 == 0:
            print(f"update {update} hold {hold:g} s loss {float(loss):.3f} gradient {float(norm):.2f} "
                  + " ".join(f"{t} {float(v):.2f}" for t, v in rules.items()) + f" {time.time() - start:.0f} s",
                  flush=True)
        if not args.smoke and (update % CHECK == 0 or update == updates):
            check(update)
    if args.smoke:
        chosen, update = p["network"], updates
    else:                                             # the best of the three at both time steps, the later one on a tie
        score, update, chosen = max(((development_score(x, (10., 5.)), u, x) for _, u, x in best), key=lambda x: x[:2])
        print("chosen: update", update, "development", json.dumps(score))
    net = to_network(chosen)
    path = args.out / f"seed_{args.seed:02d}.npz"
    save(path, net)
    print("saved", path, size(net))


if __name__ == "__main__":
    main()
