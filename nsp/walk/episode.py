"""Run one 20 s walking trial.

Network and body exchange information every neural step: the body is measured, the network advances on those
measurements, and the body moves under the torques set in the previous step. Nothing else enters the loop.
"""
import numpy as np

from .body import Body, MotorReadout, SensoryEncoder, interface
from .stepper import NeuralStepper
from .stimuli import Timeline
from .tasks import DURATION_S, RECORD_S, STEPS, complete, score

NOISE = .10                 # membrane noise, relative to the distance from rest to threshold
NOISE_SEED_OFFSET = 50_000


def run_trial(net, case, keep_recording=False, state_at_s=None, transplant=None):
    """Simulate and score one trial.

    `state_at_s` also returns the network state at that time. `transplant` = (time in s, state, cells) overwrites the
    state of the given cells at that time with a state recorded in another trial.
    """
    dt, physics_dt = STEPS[case["step"]]
    dt_s = dt / 1000.
    substeps = int(round(dt_s / physics_dt))
    steps, stride = int(round(DURATION_S * 1000 / dt)), int(round(RECORD_S * 1000 / dt))
    body = Body(Timeline(case), physics_dt, case.get("shift"))
    encode, readout, cells = SensoryEncoder(case["seed"]), MotorReadout(net.kind), NeuralStepper(net, dt)
    rng = np.random.default_rng(int(case["seed"]) + NOISE_SEED_OFFSET)
    p = net.parameters
    noise = NOISE * np.maximum(p["threshold"] - p["rest"], 5.) * np.sqrt(2. * dt / np.maximum(p["tau_m"], 1.))

    def at(seconds):
        return int(round(seconds * 1000. / dt))

    reset = at(case["reset"]["time_s"]) if case.get("reset") else -1
    save = at(state_at_s) if state_at_s is not None else -1
    swap = at(transplant[0]) if transplant else -1
    torque, state = np.zeros(42), None
    recording = [(*body.record(), body.joints())]
    try:
        for i in range(steps):
            if i == save:
                state = cells.state()
            if i == swap:
                cells.transplant(*transplant[1:])
            if i == reset:
                cells.reset()
            cells.v += rng.normal(0., 1., size=len(cells.v)) * noise
            events = encode(body.observe(), dt_s)
            fired, release = cells.step(events)
            body.advance(torque, substeps)
            torque = readout(fired, release, dt_s)
            if (i + 1) % stride == 0:
                cells.check()
                recording.append((*body.record(), body.joints()))
    except (FloatingPointError, ValueError) as e:
        return dict(valid=False, passed=False, checks={}, metrics={}, error=f"{type(e).__name__}: {e}", state=state)
    m, heading, joints = (np.array(x) for x in zip(*recording))
    neutral = interface()[1]["neutral_angles_rad"]
    valid = complete(m, heading, joints, [int(w.number) for w in body.data.warning])
    out = dict(valid=valid, checks={}, metrics={}, passed=False, state=state)
    out.update(score(case, m, heading, joints, neutral, body.weight))
    out["passed"] = bool(valid and out["passed"])
    if case["family"] in ("H2", "H4"):
        other = score(case, m, heading, joints, neutral, body.weight, 1 - int(case["context"]))
        out["passed_as_other_goal"] = bool(valid and other["passed"])
    if keep_recording:
        out["recording"] = dict(measurements=m, heading_rad=heading, joint_angles_rad=joints)
    return out
