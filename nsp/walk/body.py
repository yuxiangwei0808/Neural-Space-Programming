"""The body and its fixed wiring to the network.

The body is the FlyGym fly, compiled for MuJoCo 3.9.0. Sensory cells turn one local measurement each (joint angle,
joint velocity, foot contact, odor channel, looming) into input events. Motor cells form 84 pools, one per joint and
direction, whose summed activity sets joint torque. None of this contains a gait, a target angle or a clock.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("data")
LEGS = ("lf", "lm", "lh", "rf", "rm", "rh")
FIELDS = (("joint_angles_rad", 42), ("joint_velocities_rad_s", 42), ("foot_contact", 6), ("odor_intensity", 46),
          ("visual_intensity", 2))


@lru_cache(maxsize=None)
def interface():
    """The cell-to-body wiring: (description, arrays)."""
    spec = json.loads((DATA / "interface.json").read_text())
    with np.load(DATA / "interface.npz", allow_pickle=False) as z:
        return spec, {k: z[k].copy() for k in z.files}


def _friction_and_gain(model, mj, friction_pct, gain_pct):
    ground = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "ground_plane")
    pairs = [i for i in range(model.npair) if ground in (model.pair_geom1[i], model.pair_geom2[i])]
    model.pair_friction[pairs, :2] *= 1 + friction_pct / 100.
    model.actuator_gainprm[:, 0] *= 1 + gain_pct / 100.


class Body:
    """MuJoCo body with local sensors. `shift` changes floor friction and actuator gain by a few percent."""

    def __init__(self, stimulus, dt_s, shift=None):
        import mujoco as mj
        self.mj, self.stimulus, self.dt_s, self.steps = mj, stimulus, float(dt_s), 0
        self.model = m = mj.MjModel.from_binary_path(str(DATA / "body.mjb"))
        if shift:
            _friction_and_gain(m, mj, int(shift["friction_pct"]), int(shift["gain_pct"]))
        m.opt.timestep = dt_s
        self.data = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, self.data, mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, "neutral"))
        mj.mj_forward(m, self.data)
        joints = m.actuator_trnid[:, 0]
        self.positions, self.velocities = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.torque_range = m.actuator_forcerange.copy()
        self.thorax = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "candidate_body/c_thorax")
        self.ground = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "ground_plane")
        self.leg_of_geom = np.full(m.ngeom, -1, np.int64)
        for leg, name in enumerate(LEGS):
            for k in range(1, 6):
                self.leg_of_geom[mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, f"candidate_body/{name}_tarsus{k}")] = leg
        self.weight = float(m.body_mass.sum() * abs(m.opt.gravity[2]))

    @property
    def time_s(self):
        return float(self.data.time)

    def observe(self):
        """What the sensory cells can read now."""
        d = self.data
        self.mj.mj_forward(self.model, d)
        contact = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist > c.includemargin or c.efc_address < 0:
                continue
            a, b = int(c.geom1), int(c.geom2)
            if a == self.ground and self.leg_of_geom[b] >= 0:
                contact[self.leg_of_geom[b]] = 1.
            elif b == self.ground and self.leg_of_geom[a] >= 0:
                contact[self.leg_of_geom[a]] = 1.
        out = dict(joint_angles_rad=d.qpos[self.positions].copy(), joint_velocities_rad_s=d.qvel[self.velocities].copy(),
                   foot_contact=contact)
        out.update(self.stimulus.observe(d.xpos[self.thorax], d.xmat[self.thorax].reshape(3, 3), self.time_s))
        return out

    def advance(self, torque, steps):
        if ((torque < self.torque_range[:, 0]) | (torque > self.torque_range[:, 1])).any():
            raise ValueError("torque outside the actuator limits")
        self.data.ctrl[:] = torque
        for _ in range(steps):
            self.mj.mj_step(self.model, self.data)
            self.steps += 1
        if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
            raise FloatingPointError("nonfinite body state")

    def record(self):
        """One row for scoring: time, thorax position, uprightness, foot and other ground forces; and the heading."""
        d = self.data
        self.mj.mj_forward(self.model, d)
        feet, other, count = np.zeros(6), 0., 0
        for i in range(d.ncon):
            pair = {int(d.contact[i].geom1), int(d.contact[i].geom2)}
            if self.ground not in pair or len(pair) != 2:
                continue
            geom, force = next(iter(pair - {self.ground})), np.zeros(6)
            self.mj.mj_contactForce(self.model, d, i, force)
            if force[0] <= 0:
                continue
            if self.leg_of_geom[geom] >= 0:
                feet[self.leg_of_geom[geom]] += force[0]
            else:
                other += force[0]
                count += 1
        rot = d.xmat[self.thorax].reshape(3, 3)
        return ([self.time_s, *d.xpos[self.thorax], rot[2, 2], feet.sum(), other, count, *feet],
                float(np.arctan2(rot[1, 0], rot[0, 0])))

    def joints(self):
        return self.data.qpos[self.positions].copy()


class SensoryEncoder:
    """Each sensory cell fires input events at a rate linear in one local measurement."""

    def __init__(self, phase_seed):
        _, a = interface()
        self.cells, self.offset, self.coefficient = a["neuron_ids"], a["offsets_hz"], a["coefficients_hz_per_unit"]
        self.maximum = a["max_rates_hz"]
        self.phase = np.random.default_rng(phase_seed).uniform(size=len(self.cells))

    def __call__(self, observation, dt_s):
        x = np.concatenate([observation[name] for name, _ in FIELDS])
        rates = np.clip(self.offset + self.coefficient @ x, 0., self.maximum)
        accumulated = self.phase + rates * dt_s
        counts = np.floor(accumulated + 1e-12).astype(np.int64)
        self.phase = np.maximum(0., accumulated - counts)
        return np.repeat(self.cells, counts)


class MotorReadout:
    """Pool activity, filtered over 20 ms, sets the 42 joint torques."""

    def __init__(self, kind):
        spec, a = interface()
        self.torque_per_hz, self.lower, self.upper = a["torque_per_hz"], a["torque_lower_nNm"], a["torque_upper_nNm"]
        self.tau = spec["motor_tau_seconds"]
        pools = [p["indices"] for p in spec["motor_pools"]]
        self.sizes = np.array([len(p) for p in pools])
        pool_of = np.full(len(kind), -1, np.int64)
        for i, p in enumerate(pools):
            pool_of[p] = i
        self.pool_of = pool_of
        self.graded_pool = pool_of[np.flatnonzero(kind == "graded")]
        self.used = self.graded_pool >= 0
        self.rates_hz = np.zeros(len(pools))

    def __call__(self, fired, release, dt_s):
        n = len(self.sizes)
        pool = self.pool_of[fired]
        counts = np.bincount(pool[pool >= 0], minlength=n).astype(float)
        counts += np.bincount(self.graded_pool[self.used], weights=release[self.used], minlength=n)
        self.rates_hz = self.rates_hz * np.exp(-dt_s / self.tau) + counts / (self.sizes * self.tau)
        return np.clip(self.torque_per_hz @ self.rates_hz, self.lower, self.upper)
