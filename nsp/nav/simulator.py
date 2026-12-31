"""The navigation simulator: network, sensors and body advance together at 10 or 5 ms.

Every cell has a voltage v and a graded release s = sigmoid(beta (v - theta)). Chemical input changes conductance
(reversal 0 mV for excitation, -80 mV for inhibition), gap junctions couple voltages, and each step is exact for
constant input. The mean release of the motor groups sets forward speed and head angle. The nose reads the local
concentration, and the head bend feeds back through stretch input.

A compound episode has two parts. During the hold (22 s) the body is fixed, cues are shown and the nose reads a
constant 0.5. At release the network state carries over, and the body starts 5.9 mm from the source, where the
concentration is also 0.5, so only activity held since the cue can tell the network where to go.
"""
import math

import numpy as np

SPEED_MAX = .50           # mm/s
HEAD_LENGTH = .40         # mm
HEAD_ANGLE_MAX = .90      # rad
TAU_HEAD = .14            # s
STEERING = 1.80           # body turning rate per rad of head bend at full forward speed (1/s)
TAU_DERIVATIVE = .20      # s, filter on the rate of change of concentration
ARENA = 18.               # mm

CUE_AMPLITUDE = 1.
FIELD_SIGMA = 5.          # mm
C_HOLD = .50
HOLD_S = 22.
EPISODE_S = 64.
CUE_S = 2.
NOISE_SD = .5             # current noise, constant over 50 ms blocks
NOISE_BLOCK_MS = 50
PULSE_S = .5              # single touch
TAP_S = .25               # taps of the three-tap burst
TARGET = dict(high=.80, low=.20)
CHANNELS = ("high", "low", "BL", "BR", "CL", "CR")


def radius_at(c, sigma=FIELD_SIGMA):
    """Distance from the source at which the field equals c."""
    return sigma * math.sqrt(-2. * math.log(c))


R_RELEASE = radius_at(C_HOLD)


def compound_episode(name, cue="high", heading_offset=0., release_angle=0., touches=(), noise_seed=None,
                     silence=(), inputs_off=()):
    """Cue at 0-2 s, hold until 22 s, then free movement until 64 s in a field centred on the origin.

    `touches` are (start, "anterior" or "posterior", amplitude, duration). `silence` lists cells to remove.
    `inputs_off` may contain "cue", "salt" and "touch"."""
    nx, ny = R_RELEASE * math.cos(release_angle), R_RELEASE * math.sin(release_angle)
    heading = math.atan2(-ny, -nx) + heading_offset
    bx, by = nx - HEAD_LENGTH * math.cos(heading), ny - HEAD_LENGTH * math.sin(heading)
    return dict(id=name, mode="compound", duration_s=EPISODE_S, hold_s=HOLD_S, source_x=0., source_y=0.,
                sigma_mm=FIELD_SIGMA, start_x=bx, start_y=by, start_heading_rad=heading, init_phi_rad=0.,
                cues=[] if cue is None else [(0., CUE_S, cue)], touches=[tuple(t) for t in touches],
                noise_seed=noise_seed, noise_sd=float(NOISE_SD if noise_seed is not None else 0.),
                inputs_off=tuple(inputs_off), silence=tuple(int(i) for i in silence))


def chemotaxis_episode(case, silence=(), inputs_off=()):
    """28 s of plain chemotaxis with no cue and no hold, with noise on the sensed concentration."""
    return dict(id=case["id"], mode="chemotaxis", duration_s=28., hold_s=0., source_x=float(case["source_x"]),
                source_y=float(case["source_y"]), sigma_mm=float(case["sigma_mm"]), start_x=float(case["start_x"]),
                start_y=float(case["start_y"]), start_heading_rad=float(case["start_heading_rad"]),
                init_phi_rad=float(case.get("init_phi_rad", .05)), sensory_noise=float(case.get("sensory_noise", 0.)),
                sensory_seed=int(case.get("noise_seed", 0)), cues=[], touches=[], noise_seed=None, noise_sd=0.,
                inputs_off=tuple(inputs_off), silence=tuple(int(i) for i in silence))


def current_noise(seed, duration_s, sd, n=302):
    """Gaussian current, one row per 50 ms; it depends only on the seed, so matched episodes share it."""
    blocks = int(math.ceil(duration_s * 1000. / NOISE_BLOCK_MS - 1e-9))
    return np.random.default_rng(int(seed)).normal(0., sd, size=(blocks, n))


def concentration_noise(ep, duration_s, dt_ms):
    """One draw per 10 ms, held across the substeps of a finer run."""
    draws = int(round(duration_s * 1000. / 10.))
    seq = np.random.default_rng(ep["sensory_seed"]).normal(0., ep["sensory_noise"], size=draws)
    steps = int(round(duration_s * 1000. / dt_ms))
    return seq[(np.arange(steps) * dt_ms).astype(np.int64) // 10]


def run_batch(net, cells, episodes, dt_ms=10., record_v=False, swap_state=None):
    """Simulate episodes that share a mode, duration and hold.

    Returns arrays (step, episode): vel (mm/s), phi (head angle), c (concentration at the nose), r (nose to source),
    d (body to source), path (distance travelled), and ts. With `record_v`, V holds every voltage.
    `swap_state` = (time in s, list of (episode a, episode b, cells)) exchanges those cells' voltages between two
    episodes at that time.
    """
    keys = {(e["mode"], e["duration_s"], e["hold_s"]) for e in episodes}
    if len(keys) != 1:
        raise ValueError("one batch needs one mode, duration and hold")
    mode, duration_s, hold_s = keys.pop()
    compound = mode == "compound"
    n, B = cells["n"], len(episodes)
    p = net.parameters
    w = net.w_chem.toarray()
    w_exc = np.ascontiguousarray(np.maximum(w, 0.))
    w_inh = np.ascontiguousarray(np.maximum(-w, 0.))
    gap = np.ascontiguousarray(net.g_gap.toarray())
    dt_s = dt_ms / 1000.
    steps = int(round(duration_s * 1000. / dt_ms))
    release = int(round(hold_s * 1000. / dt_ms))
    t_ms = np.arange(steps, dtype=np.float64) * dt_ms

    keep = np.ones((B, n))
    for b, e in enumerate(episodes):
        if e["silence"]:
            keep[b, list(e["silence"])] = 0.
    lesioned = bool((keep < 1.).any())
    gap_sum = keep @ gap if lesioned else gap.sum(axis=1)

    fwd, bwd = cells["idx_motor_fwd"], cells["idx_motor_bwd"]
    dorsal, ventral = cells["idx_motor_dorsal"], cells["idx_motor_ventral"]
    salt_on, salt_off = (int(i) for i in cells["idx_salt"])
    stretch_d, stretch_v = cells["idx_proprio_dorsal"], cells["idx_proprio_ventral"]
    touch_a, touch_p = cells["idx_ant_touch"], cells["idx_post_touch"]
    gain = p["input_gain"]

    def window(t0, t1):
        return (t_ms >= round(t0 * 1000.)) & (t_ms < round(t1 * 1000.))

    cue = {ch: np.zeros((steps, B)) for ch in CHANNELS}
    anterior, posterior = np.zeros((steps, B)), np.zeros((steps, B))
    for b, e in enumerate(episodes):
        if "cue" not in e["inputs_off"]:
            for t0, t1, ch in e["cues"]:
                cue[ch][window(t0, t1), b] = CUE_AMPLITUDE
        if "touch" not in e["inputs_off"]:
            for t0, site, amplitude, duration in e["touches"]:
                (anterior if site == "anterior" else posterior)[window(t0, t0 + duration), b] += amplitude
    salt = np.array([0. if "salt" in e["inputs_off"] else 1. for e in episodes])
    used = [ch for ch in CHANNELS if ch in ("high", "low") or cue[ch].any()]

    seeds = sorted({(e["noise_seed"], e["noise_sd"]) for e in episodes if e["noise_seed"] is not None})
    if seeds:
        noise = np.stack([current_noise(s, duration_s, sd, n) for s, sd in seeds], axis=1)
        which = np.array([seeds.index((e["noise_seed"], e["noise_sd"])) if e["noise_seed"] is not None else 0
                          for e in episodes])
        noisy = np.array([1. if e["noise_seed"] is not None else 0. for e in episodes])[:, None]

    x, y, theta, sx, sy, sigma, phi = (np.array([e[k] for e in episodes], dtype=np.float64) for k in (
        "start_x", "start_y", "start_heading_rad", "source_x", "source_y", "sigma_mm", "init_phi_rad"))
    falloff = 1. / (2. * sigma ** 2)
    if compound:
        c_prev = np.full(B, C_HOLD)
        sensed_noise = None
    else:
        nx = x + HEAD_LENGTH * np.cos(theta + phi)
        ny = y + HEAD_LENGTH * np.sin(theta + phi)
        c_prev = np.exp(-((nx - sx) ** 2 + (ny - sy) ** 2) * falloff)
        has = np.array([e["sensory_noise"] > 0. for e in episodes])
        sensed_noise = np.zeros((steps, B))
        for b, e in enumerate(episodes):
            if has[b]:
                sensed_noise[:, b] = concentration_noise(e, duration_s, dt_ms)
    dc = np.zeros(B)

    v = np.broadcast_to(p["e_leak"], (B, n)).copy()
    out = {k: np.zeros((steps, B)) for k in ("vel", "phi", "c", "r", "d", "path")}
    V = np.zeros((steps, B, n)) if record_v else None
    drive = np.zeros((B, n))
    alpha_d, alpha_h = dt_s / TAU_DERIVATIVE, dt_s / TAU_HEAD
    path = np.zeros(B)
    swap_step = int(round(swap_state[0] * 1000. / dt_ms)) if swap_state else -1

    for k in range(steps):
        held = compound and k < release
        if k == swap_step:
            for a, b, group in swap_state[1]:
                v[a, group], v[b, group] = v[b, group].copy(), v[a, group].copy()
        drive.fill(0.)
        if held:
            c = np.full(B, C_HOLD)
        else:
            angle = theta + phi
            nx = x + HEAD_LENGTH * np.cos(angle)
            ny = y + HEAD_LENGTH * np.sin(angle)
            c = np.exp(-((nx - sx) ** 2 + (ny - sy) ** 2) * falloff)
            if sensed_noise is not None and has.any():
                c = np.where(has, np.clip(c + sensed_noise[k], 0., 1.5), c)
        dc += alpha_d * ((c - c_prev) / dt_s - dc)
        c_prev = c
        drive[:, salt_on] = gain[salt_on] * np.clip(.20 * c + 8. * np.maximum(0., dc), 0., 2.) * salt
        drive[:, salt_off] = gain[salt_off] * np.clip(.20 * (1. - c) + 8. * np.maximum(0., -dc), 0., 2.) * salt
        drive[:, stretch_d] = np.maximum(0., -phi / HEAD_ANGLE_MAX)[:, None] * gain[stretch_d][None, :]
        drive[:, stretch_v] = np.maximum(0., phi / HEAD_ANGLE_MAX)[:, None] * gain[stretch_v][None, :]
        if compound:
            for ch in used:
                i = cells["cue_index"][ch]
                drive[:, i] += gain[i] * cue[ch][k]
        if anterior[k].any():
            drive[:, touch_a] += anterior[k][:, None] * gain[touch_a][None, :]
        if posterior[k].any():
            drive[:, touch_p] += posterior[k][:, None] * gain[touch_p][None, :]
        if seeds:
            drive += noisy * noise[int(t_ms[k]) // NOISE_BLOCK_MS, which]

        s = 1. / (1. + np.exp(-np.clip(p["beta"] * (v - p["theta"]), -30., 30.)))
        if lesioned:
            s = s * keep
            coupled = (v * keep) @ gap
        else:
            coupled = v @ gap
        ge, gi = s @ w_exc, s @ w_inh
        total = 1. + ge + gi + gap_sum
        v_inf = (p["e_leak"] + p["bias"] + drive - 80. * gi + coupled) / total
        v = np.clip(v_inf + (v - v_inf) * np.exp(-dt_ms * total / p["tau_m"]), -110., 50.)
        if record_v:
            V[k] = v

        if held:
            vel, phi = np.zeros(B), np.zeros(B)
        else:
            vel = SPEED_MAX * (s[:, fwd].mean(axis=1) - s[:, bwd].mean(axis=1))
            bend = s[:, dorsal].mean(axis=1) - s[:, ventral].mean(axis=1)
            phi = np.clip(phi + alpha_h * (HEAD_ANGLE_MAX * bend - phi), -HEAD_ANGLE_MAX, HEAD_ANGLE_MAX)
            theta = theta + STEERING * (np.maximum(0., vel) / .25) * phi * dt_s
            x = np.clip(x + vel * np.cos(theta) * dt_s, -ARENA, ARENA)
            y = np.clip(y + vel * np.sin(theta) * dt_s, -ARENA, ARENA)
        path = path + np.abs(vel) * dt_s
        angle = theta + phi
        out["r"][k] = np.hypot(x + HEAD_LENGTH * np.cos(angle) - sx, y + HEAD_LENGTH * np.sin(angle) - sy)
        out["d"][k] = np.hypot(x - sx, y - sy)
        out["c"][k], out["phi"][k], out["path"][k], out["vel"][k] = c, phi, path, vel
    out["ts"] = np.arange(steps) * dt_s
    if record_v:
        out["V"] = V
    return out
