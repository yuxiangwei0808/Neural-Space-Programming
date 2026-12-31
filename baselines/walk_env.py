"""Training environment for the walking body: random trials, a shaped reward, and many bodies in parallel processes.

The body, stimuli, sensors and torque limits are those of nsp.walk. The reward follows the description of the tests:
stay up on the feet, walk forward, step with every leg, stop for the looming object, walk to the goal named by the cue.
Training varies friction, actuator gain, cue length and looming time, and may use a coarser physics step.
"""
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nsp.walk.body import Body, interface  # noqa: E402
from nsp.walk.stimuli import Timeline  # noqa: E402
from nsp.walk.tasks import CUE_END_S, DURATION_S, GEOMETRY, LOOMING, SOURCES_ON_S, TESTS, complete, score  # noqa: E402

TICK = .005                       # s between torque updates
TICKS = 2                         # per control step, so the network reads its sensors every 10 ms
STEP_S = TICK * TICKS
STEPS = int(round(DURATION_S / STEP_S))
SENSES, JOINTS, PRIVILEGED = 138, 42, 24
TORQUE = 30.                      # largest joint torque in nNm
NEUTRAL = interface()[1]["neutral_angles_rad"]
FORGET = -2                       # context label that tells the trainer to erase the network state


def random_case(test, rng, i=0, jitter=True, erase=.25):
    """One training trial. In a share `erase` of the H2 trials the network is erased during the delay and the cue is
    given again."""
    side, context = 1 if rng.random() < .5 else -1, int(rng.integers(2))
    cue_end = float(rng.uniform(.8, 1.2)) if jitter else CUE_END_S
    if test in ("H1", "H3"):
        t = dict(cue_end_s=0., sources_on_s=None, looming=None)
        if test == "H3":
            on = float(rng.uniform(4., 14.)) if jitter else LOOMING["H3"][0]
            t["looming"] = [on, on + 1.5]
    else:
        on = float(rng.uniform(3.5, 4.5)) if jitter else LOOMING["H4"][0]
        t = dict(cue_end_s=cue_end, sources_on_s=SOURCES_ON_S, a_side=side, **GEOMETRY,
                 looming=[on, on + 1.5] if test == "H4" else None)
        if erase and test == "H2" and rng.random() < erase:
            again = round(float(rng.uniform(3.5, 6.5)) * 50) / 50
            t["recue"] = [again, again + cue_end]
    return dict(id=f"{test}_{i}", family=test, context=context, a_side=side, seed=int(rng.integers(1 << 30)),
                step="base", shift=None, timeline=t)


class Walker:
    """The body with the sensors of the network, read right after a physics step."""

    def __init__(self, substeps, shift=None):
        self.body = b = Body(None, TICK / substeps, shift)
        self.mj, self.model, self.data, self.substeps = b.mj, b.model, b.data, substeps
        self.model.opt.enableflags &= ~int(self.mj.mjtEnableBit.mjENBL_ENERGY)       # not needed, saves time
        self.neutral_pose = self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_KEY, "neutral")

    def pose(self):
        r = self.data.xmat[self.body.thorax].reshape(3, 3)
        return self.data.xpos[self.body.thorax].copy(), r.copy(), math.atan2(r[1, 0], r[0, 0])

    def ground_forces(self):
        """Normal force under each foot, and under the rest of the body."""
        feet, other, force = np.zeros(6), 0., np.zeros(6)
        ground, leg_of = self.body.ground, self.body.leg_of_geom
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            geom = c.geom2 if c.geom1 == ground else (c.geom1 if c.geom2 == ground else -1)
            if geom < 0:
                continue
            self.mj.mj_contactForce(self.model, self.data, i, force)
            if force[0] <= 0:
                continue
            if leg_of[geom] >= 0:
                feet[leg_of[geom]] += force[0]
            else:
                other += force[0]
        return feet, other

    def senses(self, stimulus, t):
        """Joint angles from neutral, joint velocities, foot contacts, odor and vision, scaled to similar size."""
        d, ground, leg_of = self.data, self.body.ground, self.body.leg_of_geom
        contact = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist > c.includemargin or c.efc_address < 0:
                continue
            for a, b in ((int(c.geom1), int(c.geom2)), (int(c.geom2), int(c.geom1))):
                if a == ground and leg_of[b] >= 0:
                    contact[leg_of[b]] = 1.
        position, rotation, _ = self.pose()
        s = stimulus.observe(position, rotation, t)
        return np.concatenate([d.qpos[self.body.positions] - NEUTRAL, d.qvel[self.body.velocities] * .05, contact,
                               s["odor_intensity"] * 10., s["visual_intensity"]])

    def push(self, torque):
        self.data.ctrl[:] = np.clip(torque, -TORQUE, TORQUE)
        self.mj.mj_step(self.model, self.data, self.substeps)


class TrainingBody(Walker):
    """An endless series of random trials. `penalty` scales the terms for late legs, turning and heading."""

    def __init__(self, seed, substeps, penalty=1.):
        super().__init__(substeps)
        self.rng, self.penalty, self.first = np.random.default_rng(seed), penalty, True
        self.friction, self.gain = self.model.pair_friction.copy(), self.model.actuator_gainprm.copy()

    def reset(self):
        rng, m, d = self.rng, self.model, self.data
        self.case = random_case(TESTS[rng.choice(4, p=np.full(4, .25))], rng)
        m.pair_friction[:] = self.friction
        m.pair_friction[:, :2] *= rng.uniform(.88, 1.12)
        m.actuator_gainprm[:] = self.gain * rng.uniform(.88, 1.12)
        self.mj.mj_resetDataKeyframe(m, d, self.neutral_pose)
        d.qpos[self.body.positions] += rng.normal(0., .03, JOINTS)
        self.mj.mj_forward(m, d)
        self.stimulus = Timeline(self.case)
        self.t, self.k, self.previous = 0., 0, np.zeros(JOINTS)
        self.heading0 = self.wrapped = self.heading = self.pose()[2]       # wrapped to (-pi, pi] and unwrapped
        self.velocity, self.contact, self.turning = np.zeros(2), np.ones(6), 0.
        self.swing, self.stance, self.armed = np.zeros(6, int), np.zeros(6, int), np.zeros(6, bool)
        self.last_cycle, self.excused, self.low_s = np.zeros(6), 0., 0.    # step times, looming time, time spent low
        self.goals_from, self.distance = None, None                        # frame in which the goals are placed
        c = self.case
        self.goal_side = 0 if c["timeline"]["sources_on_s"] is None else c["a_side"] * (1 - 2 * c["context"])
        self.totals = dict(reward=0., forward=0., support=0., steps=0, cycles=0)
        if self.first:                                                     # bodies should not all reset together
            self.first = False
            self.k = int(rng.integers(0, STEPS // 2)) if c["family"] == "H1" else 0
        return self.senses(self.stimulus, self.t)

    def privileged(self):
        """Inputs for the critic only: test, time, posture, velocity, contacts, looming and position of the goal."""
        p, r, _ = self.pose()
        t = self.case["timeline"]
        v = np.zeros(PRIVILEGED)
        v[TESTS.index(self.case["family"])] = 1.
        v[4:7] = self.t / 20., p[2], r[2, 2]
        v[7:9] = self.velocity / 10.
        v[9] = np.clip(self.heading - self.heading0, -3, 3)
        v[10:16] = self.contact
        if t["looming"]:
            on, off = t["looming"]
            v[16:18] = np.clip(on - self.t, -2, 5) / 5., float(on <= self.t < off)
        if t["sources_on_s"]:
            v[18:21] = 2. * self.case["context"] - 1., self.goal_side, float(self.t >= SOURCES_ON_S)
            if self.goals_from is not None:
                q = (p[:2] - self.goals_from[0]) @ self.goals_from[1]
                v[21:23] = (16. - q[0]) / 16., (1.5 * self.goal_side - q[1]) / 3.
        v[23] = self.low_s
        return v

    def label(self):
        """The cued context (-1 if there is none), or FORGET when the network state must be erased."""
        t = self.case["timeline"]
        if t.get("recue") and t["recue"][0] - 1e-6 < self.t <= t["recue"][0] - 1e-6 + STEP_S:
            return FORGET
        return -1 if t["sources_on_s"] is None or self.t < .3 else self.case["context"]

    def _move(self, torque):
        """Physics of one control step. Returns path along and across the heading, support, step cycles, largest joint
        deviation, height, uprightness, position and foot forces."""
        along = across = support = 0.
        cycles, deviation = 0, 0.
        for j in range(TICKS):
            a, _, h = self.pose()
            self.push(torque[j])
            b, r, new = self.pose()
            dx = b[:2] - a[:2]
            along += dx[0] * math.cos(h) + dx[1] * math.sin(h)
            across += -dx[0] * math.sin(h) + dx[1] * math.cos(h)
            self.heading += (new - self.wrapped + math.pi) % (2 * math.pi) - math.pi
            self.wrapped = new
            feet, other = self.ground_forces()
            weight, total = self.body.weight, feet.sum()
            support += float(b[2] >= 1. and r[2, 2] >= .8 and total >= .05 * weight and other <= .05 * (total + other))
            down = feet >= .01 * weight
            self.contact = down.astype(float)
            self.swing, self.stance = np.where(down, 0, self.swing + 1), np.where(down, self.stance + 1, 0)
            self.armed |= self.swing >= 3
            done, now = self.armed & (self.stance >= 3), self.t + (j + 1) * TICK
            cycles += int((done & (now - self.last_cycle > .12)).sum())
            self.last_cycle[done] = now
            self.armed &= ~done
            deviation = max(deviation, float(np.abs(self.data.qpos[self.body.positions] - NEUTRAL).max()))
        return along, across, support / TICKS, cycles, deviation, b[2], r[2, 2], b, feet

    def step(self, torque):
        """`torque`: (TICKS, 42) in nNm. Returns senses, reward, fell, time is over."""
        start, heading = self.pose()[0], self.heading
        along, across, support, cycles, deviation, z, up, b, feet = self._move(torque)
        self.t += STEP_S
        self.k += 1
        if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
            return np.zeros(SENSES), -5., True, False
        speed = float(np.linalg.norm(b[:2] - start[:2]) / STEP_S)
        self.velocity = np.array([along, across]) / STEP_S
        a = STEP_S / .5                                            # turning rate averaged over half a second
        self.turning = (1 - a) * self.turning + a * (self.heading - heading) / STEP_S
        t = self.case["timeline"]
        looming = t["looming"]

        # Posture and joint limits.
        gate = float(np.clip((z - .8) / .2, 0., 1.)) * (.25 + .75 * support)
        reward = .35 * float(np.clip((z - .7) / .4, 0., 1.)) + .5 * support + .1 * up - .6 * max(0., z - 1.5)
        reward -= 2. * max(0., deviation - 1.) + (.5 if deviation > 1.2 else 0.)

        # Stand still for the looming object. Otherwise walk forward, up to 3 mm/s, with a step of every leg in every
        # second and without turning. Once the goals have appeared these terms count one fifth.
        if looming is not None and looming[0] <= self.t < looming[1] + .5:
            self.excused = self.t
        if looming is not None and looming[0] + .3 <= self.t < looming[1]:
            reward += gate * (1.5 * math.exp(-speed / .5) + .5 * float(speed <= .5))
        else:
            w = 1. if self.goals_from is None else .2
            reward += w * gate * (1.5 * float(np.clip(along / STEP_S, -2., 3.)) / 3. + .15 * cycles)
            idle = self.t - np.maximum(self.last_cycle, self.excused)
            loaded = np.where(self.swing < 40, .2 + .8 * np.clip(feet / (.2 * self.body.weight), 0., 1.), 1.)
            late = np.clip((idle - .5) / .4, 0., 1.) * loaded      # less for a late leg that unloads or lifts
            reward -= self.penalty * w * .3 * float(late.sum())
            if self.goals_from is None:
                reward -= self.penalty * 1.2 * min(1., abs(self.turning) / .3)
                straight = float(t["sources_on_s"] is None)
                reward -= self.penalty * .5 * min(1.5, abs(self.heading - self.heading0)) * straight

        # Approach the named goal and end nearer to it than to the other one.
        if t["sources_on_s"] is not None and self.t >= SOURCES_ON_S:
            if self.goals_from is None:
                c, s = math.cos(self.wrapped), math.sin(self.wrapped)
                self.goals_from = (b[:2].copy(), np.array([[c, -s], [s, c]]))
            q = (b[:2] - self.goals_from[0]) @ self.goals_from[1]
            goal, other = (np.linalg.norm(q - np.array([16., 1.5 * s])) for s in (self.goal_side, -self.goal_side))
            if self.distance is not None:
                reward += gate * float(np.clip((self.distance - goal) / STEP_S, -4., 4.)) / 3.
            self.distance = goal
            reward += gate * (1.2 * float(np.clip((other - goal) / 1.5, -1., 1.))
                              + .3 * float(np.clip(q[1] * self.goal_side / .8, -1., 1.)))

        # Small and smooth torques, and no falls.
        x = torque.mean(0) / TORQUE
        reward -= .02 * float(np.mean(x ** 2)) + .05 * float(np.mean((x - self.previous) ** 2))
        self.previous = x
        self.low_s = self.low_s + STEP_S if (z < .85 or up < .6) else 0.
        for k, v in dict(reward=reward, forward=along, support=support, steps=1, cycles=cycles).items():
            self.totals[k] += v
        fell = self.low_s > .6
        return self.senses(self.stimulus, self.t), float(reward - 3. * fell), bool(fell), bool(self.k >= STEPS)

    # ---- what the worker processes call
    def begin(self):
        return self.reset(), self.privileged()

    def advance(self, torque):
        """Step, and start the next trial if this one ended. The last state of a trial that ran out of time is returned
        too, because its value enters the learning target."""
        senses, reward, fell, over = self.step(torque)
        out = dict(reward=reward, fell=fell, over=over, last=np.zeros(SENSES + PRIVILEGED), totals=None)
        if over and not fell:
            out["last"] = np.concatenate([senses, self.privileged()])
        if fell or over:
            out["totals"] = dict(self.totals, seconds=self.t)
            senses = self.reset()
        return dict(out, senses=senses, privileged=self.privileged(), label=self.label())


class ScoredTrial(Walker):
    """One fixed trial with the physics step and the scoring of nsp.walk."""

    def __init__(self, case):
        super().__init__(dict(base=100, finer=200)[case["step"]], case["shift"])
        self.case, self.stimulus = case, Timeline(case)
        self.rows, self.result = [], None

    def record(self):
        self.mj.mj_forward(self.model, self.data)
        position, rotation, heading = self.pose()
        feet, other = self.ground_forces()
        self.rows.append(([len(self.rows) * TICK, *position, rotation[2, 2], feet.sum(), other, 0., *feet], heading,
                          self.body.joints()))

    def begin(self):
        self.record()
        return self.senses(self.stimulus, 0.)

    def advance(self, torque):
        if self.result is not None:
            return np.zeros(SENSES)
        for j in range(TICKS):
            t = len(self.rows) * TICK
            self.push(torque[j])
            self.record()
        if len(self.rows) > STEPS * TICKS or not np.isfinite(self.data.qpos).all():
            m, heading, joints = (np.array(x) for x in zip(*self.rows))
            valid = complete(m, heading, joints, [int(w.number) for w in self.data.warning])
            self.result = dict(passed=False, checks={}, metrics={})
            if valid:
                self.result = score(self.case, m, heading, joints, NEUTRAL, self.body.weight)
        return self.senses(self.stimulus, t)


def _worker(pipe, kind, arguments):
    bodies = [kind(*a) for a in arguments]
    pipe.send([b.begin() for b in bodies])
    while (torque := pipe.recv()) is not None:
        pipe.send([b.advance(u) for b, u in zip(bodies, torque)])
    pipe.send([getattr(b, "result", None) for b in bodies])


class Bodies:
    """Bodies of one kind, spread evenly over worker processes and stepped together."""

    def __init__(self, kind, arguments, workers):
        self.parts = [p for p in np.array_split(np.arange(len(arguments)), workers) if len(p)]
        context = mp.get_context("forkserver")                     # the workers must not inherit JAX threads
        self.pipes, self.processes = [], []
        for part in self.parts:
            mine, theirs = context.Pipe()
            p = context.Process(target=_worker, args=(theirs, kind, [arguments[i] for i in part]), daemon=True)
            p.start()
            theirs.close()
            self.pipes.append(mine)
            self.processes.append(p)
        self.first = self._gather()

    def _gather(self):
        return [x for pipe in self.pipes for x in pipe.recv()]

    def step(self, torque):
        for pipe, part in zip(self.pipes, self.parts):
            pipe.send(torque[part])
        return self._gather()

    def close(self):
        """Stop the workers and return the results of scored trials."""
        for pipe in self.pipes:
            pipe.send(None)
        out = self._gather()
        for p in self.processes:
            p.join(10)
        return out


def training_check_cases(n=8, seed=77001):
    """Fixed trials that rank the states of one training run."""
    rng, out = np.random.default_rng(seed), []
    for test in TESTS:
        cases = [random_case(test, rng, i, jitter=test != "H1", erase=0.) for i in range(n)]
        if test in ("H2", "H4"):                                   # both cues and both sides equally often
            for i, c in enumerate(cases):
                c["context"], c["a_side"] = i % 2, 1 if (i // 2) % 2 else -1
                c["timeline"]["a_side"] = c["a_side"]
        out += cases
    return out
