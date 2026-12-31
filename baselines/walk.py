"""Train the 1,024-cell walking network by recurrent proximal policy optimization (PPO).

The network has the fixed sensory and motor cells of nsp.walk, 90,000 random synapses, one sign per cell and the
parameter limits of nsp.walk. It acts on the body of walk_env.py every 10 ms, computes in 1 ms steps with the membrane
noise of the tests, and is exported to the format of nsp.walk. Exploration noise acts on the torques only. A critic,
used in training only, also sees the true state of the trial.

  python baselines/walk.py train --seed 0 --out runs/walk        400 million control steps
  python baselines/walk.py select --out runs/walk                choose the final network on the development trials
  python baselines/walk.py train --smoke --out runs/smoke        two tiny updates on a CPU
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from multiprocessing import get_context
import pickle
from pathlib import Path
import random
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import walk_env as env  # noqa: E402
from nsp.walk import tasks  # noqa: E402
from nsp.walk.body import interface  # noqa: E402
from nsp.walk.episode import NOISE, run_trial  # noqa: E402
from nsp.walk.network import BOUNDS, N_CELLS as N, Network, load, save, size, validate  # noqa: E402
from nsp.walk.sandbox import ROLES  # noqa: E402

BODIES, HORIZON, CHUNK = 432, 128, 64            # control steps per update and per stretch of backpropagation
EPOCHS, MINIBATCHES = 3, 4
LEARNING_RATE, RATE_RANGE = 3e-4, (1e-5, 1e-3)   # adapted to keep the policy change near TARGET_KL
TARGET_KL, CLIP = .02, .2
DISCOUNT, TRACE = .99 ** .5, .95 ** .5           # per 10 ms
CUE_WEIGHT, LIMIT_WEIGHT = .2, 5.                # decoding of the cue from the cells, torques beyond the limit
NOISE_FINAL, NOISE_STEPS = .03, 16e6             # exploration noise in units of the largest torque
CHECK_EVERY = 3e6                                # control steps between saved networks

# Until this many steps: (steps, weight of the late-leg, turning and heading penalties, physics steps per 5 ms). Every
# block starts new trials and resets the learning rate. The coarser physics steps save time early on.
COARSE, EXACT = (75, 100, 100), (100, 100, 200)
LATER = tuple((m * 1e6, 1., EXACT) for m in (200, 250, 300, 350, 400))
SCHEDULES = dict(scratch=((9.0e6, .1, COARSE), (12.0e6, .3, COARSE), (13_013_248, .3, EXACT), (17_013_248, .6, EXACT),
                          *LATER),
                 continued=((45e6, 1., COARSE), *LATER))
NOISE_START = dict(scratch=.15, continued=.10)

SPEC, WIRES = interface()
SENSORY = len(WIRES["neuron_ids"])                                      # cells 0 to 233
POOLS = np.zeros((N, len(SPEC["motor_pools"])))                         # mean activity of each motor pool
for _i, _pool in enumerate(SPEC["motor_pools"]):
    POOLS[_pool["indices"], _i] = 1. / len(_pool["indices"])
OFFSET, COEFFICIENT, RATE_MAX, TORQUE_PER_HZ = (jnp.asarray(WIRES[k], jnp.float32) for k in (
    "offsets_hz", "coefficients_hz_per_unit", "max_rates_hz", "torque_per_hz"))
ANGLE_OFFSET = jnp.asarray(np.r_[env.NEUTRAL, np.zeros(env.SENSES - env.JOINTS)], jnp.float32)
LIMITS = {**{k: BOUNDS[k] for k in ("rest", "tau_m", "tau_e", "tau_i", "graded_gain", "input_weight")},
          "distance": (3, 25)}                                          # threshold above rest in mV


# ------------------------------------------------------------------------------------------------------ network
class Policy:
    """The constrained network. Signs and the set of synapses are drawn once; strengths and cell parameters learn."""

    def __init__(self, signs, mask):
        self.signs, self.mask = np.asarray(signs), jnp.asarray(mask, jnp.float32)
        self.excites, self.inhibits = np.flatnonzero(self.signs > 0), np.flatnonzero(self.signs <= 0)

    @classmethod
    def random(cls, rng):
        signs = np.where(rng.random(N) < .7, 1., -1.)
        signs[:SENSORY] = 1.
        allowed = ~np.eye(N, dtype=bool)
        allowed[POOLS.any(1)] = False                       # motor cells project only to the body
        mask = np.zeros(N * N, bool)
        mask[rng.choice(np.flatnonzero(allowed), 90_000, replace=False)] = True
        mask = mask.reshape(N, N)
        excitation, inhibition = 1.2 / mask[signs > 0].sum(0).mean(), 2.2 / mask[signs < 0].sum(0).mean()
        w = np.where(signs[:, None] > 0, excitation, inhibition) * rng.lognormal(-.3, .8, (N, N))
        p = dict(w=np.log(np.expm1(np.clip(w, 1e-4, 9.))) * mask)
        for name, value in dict(rest=(-64, -58), distance=(5, 10), tau_m=(8, 30), tau_e=(3, 12), tau_i=(4, 20),
                                graded_gain=(8, 20), input_weight=None).items():
            x = np.full(N, .35) if value is None else rng.uniform(*value, N)
            lo, hi = LIMITS[name]
            p[name] = np.log((x - lo) / (hi - x))
        return cls(signs, mask), {k: jnp.asarray(v, jnp.float32) for k, v in p.items()}

    def constrain(self, p):
        """Free parameters to a network inside the limits. Rows of the weight matrix are sources."""
        q = {k: lo + (hi - lo) * jax.nn.sigmoid(p[k]) for k, (lo, hi) in LIMITS.items()}
        q["threshold"] = jnp.maximum(jnp.clip(q["rest"] + q["distance"], *BOUNDS["threshold"]), q["rest"] + 3.)
        q["weights"] = jnp.minimum(jax.nn.softplus(p["w"]), 10.) * self.mask
        q["input_weight"] = q["input_weight"] * (jnp.arange(N) < SENSORY)
        return q

    def rest(self, p, keys):
        """Resting state with random phases of the sensory cells. The last entry is the random key of each body."""
        lo, hi = LIMITS["rest"]
        zero = jnp.zeros((len(keys), N))
        phase = jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, 0), (SENSORY,)))(keys)
        return (jnp.broadcast_to(lo + (hi - lo) * jax.nn.sigmoid(p["rest"]), zero.shape), zero, zero, zero,
                jnp.zeros((len(keys), POOLS.shape[1])), phase, keys)

    def erase(self, p, state, where):
        new = self.rest(p, jax.vmap(lambda k: jax.random.fold_in(k, 1))(state[-1]))
        return jax.tree_util.tree_map(
            lambda a, b: jnp.where(where.reshape((-1,) + (1,) * (a.ndim - 1)), b, a), state, new)

    def step(self, q, state, senses, steps=10, dt=1.):
        """10 ms of the network. Returns state, torque (body, tick, joint) in units of the largest torque, activity."""
        measured = jnp.concatenate([senses[:, :42], senses[:, 42:84] / .05, senses[:, 84:90], senses[:, 90:136] / 10.,
                                    senses[:, 136:]], 1)
        rate = jnp.clip(OFFSET + (measured + ANGLE_OFFSET) @ COEFFICIENT.T, 0., RATE_MAX)
        decay_e, decay_i = jnp.exp(-dt / q["tau_e"]), jnp.exp(-dt / q["tau_i"])
        half_e, half_i = jnp.sqrt(decay_e), jnp.sqrt(decay_i)
        tau = SPEC["motor_tau_seconds"]
        decay_motor, pools = math.exp(-dt / 1000. / tau), jnp.asarray(POOLS, jnp.float32)
        excitation, inhibition = q["weights"][self.excites], q["weights"][self.inhibits]
        scale = NOISE * jnp.maximum(q["threshold"] - q["rest"], 5.) * jnp.sqrt(2. * dt / jnp.maximum(q["tau_m"], 1.))
        *cells, keys = state
        noise = jax.vmap(lambda k: jax.random.normal(jax.random.fold_in(k, 3), (steps, N)), out_axes=1)(keys)

        def millisecond(cells, noise):
            v, ge, gi, release, motor, phase = cells
            v = v + noise * scale
            e, i = ge * half_e, gi * half_i
            total = 1. + e + i
            target = (q["rest"] - 80. * i) / total
            v = target + (v - target) * jnp.exp(-dt * total / q["tau_m"])
            new = jnp.clip(q["graded_gain"] * (v - q["threshold"]), 0., 300.) * dt / 1000.
            ge = ge * decay_e + release[:, self.excites] @ excitation             # 1 ms after the release
            gi = gi * decay_i + release[:, self.inhibits] @ inhibition
            phase = phase + rate * dt / 1000.
            events = jnp.floor(phase + 1e-6)
            ge = ge.at[:, :SENSORY].add(events * q["input_weight"][:SENSORY])
            motor = motor * decay_motor + (new @ pools) / tau
            torque = jnp.clip(motor @ TORQUE_PER_HZ.T, -env.TORQUE, env.TORQUE)
            return (v, ge, gi, new, motor, phase - events), torque
        cells, torque = jax.lax.scan(millisecond, tuple(cells), noise, unroll=steps)
        torque = torque.reshape(env.TICKS, steps // env.TICKS, -1, env.JOINTS).mean(1).transpose(1, 0, 2) / env.TORQUE
        keys = jax.vmap(lambda k: jax.random.fold_in(k, 2))(keys)
        return cells + (keys,), torque, cells[3] * 1000. / dt / 100.

    def export(self, p):
        """The network in the format of nsp.walk."""
        q = {k: np.asarray(v, np.float64) for k, v in self.constrain(p).items()}
        w = sparse.csr_matrix(np.where(q["weights"] > 1e-4, q["weights"], 0.) * self.signs[:, None])
        w.sort_indices()
        roles, channels = np.full(N, "INTERNEURON", dtype="<U16"), np.full(N, -1, dtype=np.int64)
        for r in SPEC["sensory_records"]:
            roles[r["index"]], channels[r["index"]] = ROLES[r["field"]], r["local_index"]
        for pool in SPEC["motor_pools"]:
            roles[pool["indices"]], channels[pool["indices"]] = "LEG_MOTOR", pool["actuator"]
        x = dict(q, reset=np.minimum(np.clip(q["rest"], *BOUNDS["reset"]), q["threshold"] - 2.), tau_a=np.full(N, 100.),
                 adapt_jump=np.zeros(N), refractory=np.full(N, 2.))
        return validate(Network(w, {k: np.clip(x[k], *BOUNDS[k]) for k in BOUNDS}, np.full(N, "graded", dtype="<U6"),
                                self.signs.astype(np.int8), roles, channels))


# ------------------------------------------------------------------------------------------------------ critic
def layer(rng, inputs, outputs, gain=math.sqrt(2)):
    n = max(inputs, outputs)
    q = np.linalg.qr(rng.standard_normal((n, n)))[0][:inputs, :outputs]
    return dict(w=jnp.asarray(q * gain, jnp.float32), b=jnp.zeros(outputs))


def apply(p, x):
    return x @ p["w"] + p["b"]


def critic(layers, x):
    for p in layers[:-1]:
        x = jax.nn.elu(apply(p, x))
    return apply(layers[-1], x)[..., 0]


def initial_parameters(seed):
    rng = np.random.default_rng(seed)
    policy, p = Policy.random(rng)
    sizes = (env.SENSES + env.PRIVILEGED, 512, 512, 256, 1)
    value = [layer(rng, a, b, 1. if b == 1 else math.sqrt(2)) for a, b in zip(sizes, sizes[1:])]
    return policy, dict(policy=p, critic=value, cue=layer(rng, N, 2, .01))


# ------------------------------------------------------------------------------------------------------ learner
OPTIMIZER = optax.chain(optax.clip_by_global_norm(1.), optax.scale_by_adam(eps=1e-5))


def log_probability(x, mean, log_sd):
    return (-.5 * ((x - mean) / jnp.exp(log_sd)) ** 2 - log_sd - .9189385).sum(-1)


class Learner:
    """Compiled functions of one training run."""

    def __init__(self, policy):
        self.policy = policy
        self.erase = jax.jit(policy.erase)
        self.act, self.mean_torque, self.update = jax.jit(self._act), jax.jit(self._mean_torque), jax.jit(self._update)
        self.value = jax.jit(critic)

    def _act(self, p, state, senses, key, log_sd):
        """One control step with exploration noise, constant over the step, on the torque."""
        state, torque, _ = self.policy.step(self.policy.constrain(p), state, senses)
        mean = torque.mean(1)
        action = mean + jnp.exp(log_sd) * jax.random.normal(key, mean.shape)
        return state, action, torque + (action - mean)[:, None], mean

    def _mean_torque(self, p, state, senses):
        state, torque, _ = self.policy.step(self.policy.constrain(p), state, senses)
        return state, torque * env.TORQUE

    def loss(self, p, b):
        q = self.policy.constrain(p["policy"])

        def step(state, x):
            senses, ended = x
            state = self.policy.erase(p["policy"], state, ended)
            state, torque, activity = self.policy.step(q, state, senses)
            return state, (torque.mean(1), activity)
        _, (mean, activity) = jax.lax.scan(step, b["state"], (b["senses"], b["ended"]))
        change = log_probability(b["action"], mean, b["log_sd"]) - b["log_probability"]
        ratio = jnp.exp(jnp.clip(change, -10, 10))
        gain = -jnp.minimum(ratio * b["advantage"], jnp.clip(ratio, 1 - CLIP, 1 + CLIP) * b["advantage"]).mean()
        v = critic(p["critic"], b["inputs"])
        near = b["value"] + jnp.clip(v - b["value"], -CLIP, CLIP)
        value = .5 * jnp.maximum((v - b["target"]) ** 2, (near - b["target"]) ** 2).mean()
        cue = jax.nn.log_softmax(apply(p["cue"], activity))
        known, label = (b["label"] >= 0).astype(jnp.float32), jnp.maximum(b["label"], 0)
        right = jnp.take_along_axis(cue, label[..., None], -1)[..., 0]
        decoding = -(right * known).sum() / jnp.maximum(known.sum(), 1.)
        limit = jnp.mean(jax.nn.relu(jnp.abs(mean) - 1.) ** 2)
        return (gain + value + CUE_WEIGHT * decoding + LIMIT_WEIGHT * limit,
                dict(kl=((ratio - 1.) - change).mean(), value_loss=value))

    def _update(self, p, opt, b, rate):
        (loss, info), g = jax.value_and_grad(self.loss, has_aux=True)(p, b)
        step, new_opt = OPTIMIZER.update(g, opt, p)
        fine = jnp.isfinite(loss) & jnp.isfinite(optax.global_norm(g))

        def keep(a, b):
            return jax.tree_util.tree_map(lambda x, y: jnp.where(fine, x, y), a, b)
        return keep(jax.tree_util.tree_map(lambda x, s: x - rate * s, p, step), p), keep(new_opt, opt), info


def running(old, x, limit):
    """Running mean and variance with the weight of old data capped at `limit` samples."""
    mean, var, n = old
    n += len(x)
    w = len(x) / min(n, limit)
    d = x.mean(0) - mean
    return mean + w * d, (1 - w) * var + w * x.var(0) + w * (1 - w) * d ** 2, n


def advantages(reward, value, last_value, fell, over):
    """Generalized advantage estimates. A fall is worth nothing; a trial that ran out of time keeps its value."""
    out, trace = np.zeros_like(reward), np.zeros(reward.shape[1])
    for t in reversed(range(len(reward))):
        ended = fell[t] | over[t]
        following = np.where(ended, np.where(fell[t], 0., last_value[t]), value[t + 1])
        trace = reward[t] + DISCOUNT * following - value[t] + DISCOUNT * TRACE * (1 - ended) * trace
        out[t] = trace
    return out


# ------------------------------------------------------------------------------------------------------ training
def training_block(run, learner, until, penalty, substeps, scale, seed, workers, out):
    """Train from new trials up to `until` steps. `run` holds everything that is saved."""
    n, horizon, chunk = scale
    first = run["steps"]
    body_seed = seed + 1000 * (1 + first // 1000)
    bodies = env.Bodies(env.TrainingBody, [([body_seed, i], substeps[i % len(substeps)], penalty) for i in range(n)],
                        workers)
    senses, privileged = (np.array([b[k] for b in bodies.first]) for k in (0, 1))
    key = jax.random.PRNGKey(seed + first)
    state = learner.policy.rest(run["params"]["policy"],
                                jax.random.split(jax.random.PRNGKey(1000003 * (seed + 1) + first), n))
    ended, rate, collected = np.ones(n, bool), LEARNING_RATE, np.zeros(n)
    next_check, iteration, trials, start = first + CHECK_EVERY, 0, [], time.time()
    while run["steps"] < until:
        iteration += 1
        p, (mean, var, _) = run["params"], run["inputs"]
        sd = np.sqrt(var) + 1e-4
        progress = min(1., (run["steps"] - run["origin"]) / NOISE_STEPS)
        sd0 = NOISE_START[run["schedule"]]
        log_sd = jnp.full(env.JOINTS, math.log(sd0) + progress * math.log(NOISE_FINAL / sd0), jnp.float32)

        # Collect `horizon` steps of all bodies.
        steps, starts = [], []
        for t in range(horizon):
            if t % chunk == 0:
                starts.append(state)
            state = learner.erase(p["policy"], state, jnp.asarray(ended))
            key, k = jax.random.split(key)
            state, action, torque, mu = learner.act(p["policy"], state, jnp.asarray(senses, jnp.float32), k, log_sd)
            result = bodies.step(np.asarray(torque) * env.TORQUE)
            r = {k: np.array([b[k] for b in result]) for k in ("reward", "fell", "over", "last", "label")}
            steps.append(dict(r, x=np.concatenate([senses, privileged], 1), action=action, mean=mu, ended=ended))
            ended = r["fell"] | r["over"] | (r["label"] == env.FORGET)
            trials += [b["totals"] for b in result if b["totals"]]
            senses, privileged = (np.array([b[k] for b in result]) for k in ("senses", "privileged"))
        d = {k: np.array([s[k] for s in steps]) for k in ("x", "reward", "fell", "over", "last", "label", "ended")}

        # Scale rewards by the spread of the discounted return, then estimate advantages.
        sums = []
        for reward, was_ended in zip(d["reward"], d["ended"]):
            collected = collected * DISCOUNT * (1 - was_ended) + reward
            sums.append(collected)
        spread, count = run["returns"]
        count += d["reward"].size
        spread += (np.var(sums) - spread) * d["reward"].size / min(count, 5e6)
        run["returns"] = spread, count

        def scaled(x):
            return np.clip((x - mean) / sd, -8, 8).astype(np.float32)
        now = np.concatenate([senses, privileged], 1)[None]
        value = np.asarray(learner.value(p["critic"], scaled(np.concatenate([d["x"], now]))))
        last_value = np.asarray(learner.value(p["critic"], scaled(d["last"])))
        advantage = advantages(d["reward"] / (math.sqrt(spread) + 1e-6), value, last_value, d["fell"], d["over"])
        target = advantage + value[:-1]
        action, mu = (jnp.stack([s[k] for s in steps]) for k in ("action", "mean"))
        batch = dict(senses=d["x"][..., :env.SENSES].astype(np.float32), inputs=scaled(d["x"]), action=action,
                     log_probability=log_probability(action, mu, log_sd), value=value[:-1], label=d["label"],
                     target=target.astype(np.float32), ended=d["ended"],
                     advantage=((advantage - advantage.mean()) / (advantage.std() + 1e-8)).astype(np.float32))
        batch = {k: jnp.concatenate(jnp.split(jnp.asarray(v), horizon // chunk), 1) for k, v in batch.items()}
        starts = jax.tree_util.tree_map(lambda *x: jnp.concatenate(x), *starts)

        # Three passes over the data in random quarters. Stop early if the policy moved too far.
        for epoch in range(EPOCHS):
            order = np.random.default_rng([seed, iteration, epoch]).permutation(n * (horizon // chunk))
            kl = []
            for part in np.array_split(order, MINIBATCHES):
                b = dict({k: v[:, part] for k, v in batch.items()}, log_sd=log_sd,
                         state=jax.tree_util.tree_map(lambda x: x[part], starts))
                run["params"], run["optimizer"], info = learner.update(run["params"], run["optimizer"], b, rate)
                kl.append(float(info["kl"]))
            kl = np.mean(kl)
            if kl > 2.5 * TARGET_KL:
                break
        used = rate
        rate = rate / 1.5 if kl > 2 * TARGET_KL else (rate * 1.2 if kl < TARGET_KL / 2 else rate)
        rate = float(np.clip(rate, *RATE_RANGE))
        run["inputs"] = running(run["inputs"], d["x"].reshape(-1, d["x"].shape[-1]), 2e7)
        run["steps"] += n * horizon

        if iteration <= 3 or iteration % 10 == 0:
            trials = trials[-400:]
            mean_of = {k: np.mean([t[k] for t in trials]) if trials else 0. for k in ("reward", "seconds", "forward")}
            print(f"{run['steps'] / 1e6:.2f}M steps: reward {mean_of['reward']:.1f}, {mean_of['seconds']:.1f} s, "
                  f"{mean_of['forward']:.1f} mm per trial, kl {kl:.4f}, rate {used:.1e}, value loss "
                  f"{float(info['value_loss']):.3f}, {time.time() - start:.0f} s", flush=True)
        if out is not None and (run["steps"] >= next_check or run["steps"] >= until):
            next_check += CHECK_EVERY
            keep(run, learner, workers, out)
    bodies.close()


def training_check(policy_step, p, state, workers, steps=env.STEPS):
    """(share of trials passed, share of checks met) on fixed trials, without exploration noise."""
    cases = env.training_check_cases()
    bodies = env.Bodies(env.ScoredTrial, [(c,) for c in cases], workers)
    senses = np.array(bodies.first)
    for _ in range(steps):
        state, torque = policy_step(p, state, jnp.asarray(senses, jnp.float32))
        senses = np.array(bodies.step(np.asarray(torque)))
    results, passed, checks = bodies.close(), [], []
    for test in tasks.TESTS:
        r = [x for x, c in zip(results, cases) if c["family"] == test]
        shares = [np.mean([x["checks"].get(k, False) for x in r]) for k in {k for x in r for k in x["checks"]}]
        passed.append(np.mean([x["passed"] for x in r]))
        checks.append(np.mean([round(float(x), 3) for x in shares] or [0.]))
    return round(float(np.mean(passed)), 4), round(float(np.mean(checks)), 4)


def keep(run, learner, workers, out):
    """Score the present network on the fixed training-side trials, then save the best one so far and the full state."""
    p = run["params"]["policy"]
    state = learner.policy.rest(p, jax.random.split(jax.random.PRNGKey(0), 32))
    score = training_check(learner.mean_torque, p, state, workers)
    if run["best"] is None or score >= run["best"]["score"]:
        run["best"] = dict(score=score, steps=run["steps"], policy=jax.tree_util.tree_map(np.asarray, p))
    steps = run["steps"] - run["origin"]
    path = out / f"network_{steps / 1e6:07.2f}M.npz"
    save(path, learner.policy.export(run["best"]["policy"]))
    with open(out / "networks.jsonl", "a") as f:
        f.write(json.dumps(dict(file=path.name, steps=steps, score=score, best=run["best"]["score"])) + "\n")
    state = dict(run, params=jax.tree_util.tree_map(np.asarray, run["params"]),
                 optimizer=jax.tree_util.tree_map(np.asarray, run["optimizer"]),
                 signs=learner.policy.signs, mask=np.asarray(learner.policy.mask))
    (out / "state.tmp").write_bytes(pickle.dumps(state))
    (out / "state.tmp").replace(out / "state.pkl")
    print(f"{run['steps'] / 1e6:.2f}M steps: training-side check {score[0]:.2f} of trials, {score[1]:.2f} of checks",
          flush=True)


def train(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        run = pickle.loads(args.resume.read_bytes())            # only open states you saved yourself
        policy = Policy(run.pop("signs"), run.pop("mask"))
        if run["schedule"] != args.schedule:                    # a new schedule counts its steps from here
            run.update(schedule=args.schedule, origin=run["steps"], best=None)
    else:
        policy, params = initial_parameters(args.seed)
        inputs = env.SENSES + env.PRIVILEGED
        run = dict(params=params, optimizer=OPTIMIZER.init(params), steps=0, origin=0, schedule=args.schedule,
                   best=None, inputs=(np.zeros(inputs), np.ones(inputs), 1e-4), returns=(1., 1e-4))
    learner = Learner(policy)
    if args.smoke:
        training_block(run, learner, 128, .1, COARSE, (4, 16, 8), args.seed, 2, None)
        path = args.out / f"seed_{args.seed:02d}.npz"
        save(path, policy.export(run["params"]["policy"]))
        print("saved", path, size(load(path)))
        return
    for until, penalty, substeps in SCHEDULES[args.schedule]:
        if run["steps"] - run["origin"] < until:
            training_block(run, learner, run["origin"] + until, penalty, substeps, (BODIES, HORIZON, CHUNK), args.seed,
                           args.workers, args.out)


# ------------------------------------------------------------------------------------------------------ selection
def development_cases():
    """80 trials: per test 8 nominal, 4 with changed friction or gain and 4 at the finer step; 16 memory controls."""
    used = set()

    def generator(block):
        return random.Random(int(hashlib.sha256(f"exp19-dev|{block}".encode()).hexdigest()[:8], 16))

    def new_seed(rng):
        while (s := rng.randrange(200_000, 900_000)) in used:
            pass
        used.add(s)
        return s

    def cue_and_side(i):
        return i % 2, 1 if (i // 2) % 2 == 0 else -1

    out = []
    for test in tasks.TESTS:
        cued = test in ("H2", "H4")
        rng, nominal = generator(f"{test}|nominal"), []
        for i in range(8):
            cue, side = cue_and_side(i) if cued else (0, 1)
            nominal.append(dict(id=f"{test}_dev_{i}", family=test, kind="family", split="nominal", context=cue,
                                a_side=side, seed=new_seed(rng), step="base", shift=None,
                                timeline=tasks.timeline(test, side)))
        rng, shifted = generator(f"{test}|shifted"), []
        changed, combinations = ["friction", "gain"] * 2, [(c, s) for c in (0, 1) for s in (1, -1)]
        rng.shuffle(changed)
        rng.shuffle(combinations)
        for i, (cue, side) in enumerate(combinations):
            cue, side = (cue, side) if cued else (0, 1)
            seed, pct = new_seed(rng), rng.choice((-10, -5, 5, 10))
            cue_end, looming = round(rng.uniform(.8, 1.2), 2) if cued else tasks.CUE_END_S, None
            if test in tasks.LOOMING:
                delta = round(rng.uniform(-.5, .5), 2)
                looming = [round(x + delta, 2) for x in tasks.LOOMING[test]]
            shift = {f"{k}_pct": pct if changed[i] == k else 0 for k in ("friction", "gain")}
            shifted.append(dict(id=f"{test}_dev_shifted_{i}", family=test, kind="family", split="shifted", context=cue,
                                a_side=side, seed=seed, step="base", shift=shift,
                                timeline=tasks.timeline(test, side, looming, cue_end)))
        out += nominal + shifted + [dict(c, id=c["id"] + "_finer", split="nominal_finer", step="finer")
                                    for c in nominal[:4]]
    for kind, first_seed in (("reset", 9000), ("recue", 9100)):
        for i in range(8):
            cue, side = cue_and_side(i)
            out.append(dict(id=f"memctl_{kind}_{i:02d}", family="H2", kind=kind, context=cue, a_side=side,
                            seed=first_seed + i, step="base", shift=None,
                            reset=dict(time_s=tasks.RESET_S, indices="all"),
                            timeline=tasks.timeline("H2", side, recue=tasks.RECUE if kind == "recue" else None)))
    return out


def rank(cases, results):
    """(criteria met of 14, test trials passed of 64). A criterion is 80% in one test and condition, at most 60% correct
    choices after erasure, or at least 80% after the second cue."""
    groups = {}
    for c, r in zip(cases, results):
        family = c["kind"] == "family"
        ok = r["passed"] if family else r["valid"] and all(r["checks"].get(k) for k in ("margin", "lateral"))
        groups.setdefault((c["family"], c["split"]) if family else c["kind"], []).append(bool(ok))
    met = sum(np.mean(v) <= .6 if k == "reset" else np.mean(v) >= .8 for k, v in groups.items())
    return int(met), sum(sum(v) for k, v in groups.items() if isinstance(k, tuple))


def _trial(job):
    path, case = job
    r = run_trial(load(path), case)
    return {k: r[k] for k in ("passed", "valid", "checks")}


def select(args):
    """Run every fourth saved network, the last one and the three best of the rest by the training-side check on the
    development trials. Most criteria wins, then most trials, then the later network."""
    kept = [json.loads(line) for line in open(args.out / "networks.jsonl")]
    chosen = [k for k in kept if args.schedule == "continued" or k["steps"] >= 48e6][::4] + kept[-1:]
    rest = [k for k in kept if k not in chosen]
    chosen += sorted(rest, key=lambda k: (k["best"], k["steps"]), reverse=True)[:3]
    cases, scores = development_cases(), []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("forkserver")) as pool:
        for k in {k["file"]: k for k in chosen}.values():
            met, passed = rank(cases, list(pool.map(_trial, [(args.out / k["file"], c) for c in cases])))
            scores.append((met, passed, k["steps"], k["file"]))
            print(f"{k['file']}: {met} of 14 criteria, {passed} of 64 trials", flush=True)
    path = args.out / f"seed_{args.seed:02d}.npz"
    path.write_bytes((args.out / max(scores)[3]).read_bytes())
    print("saved", path, "from", max(scores)[3])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=["train", "select"])
    a.add_argument("--seed", type=int, default=0, help="the paper uses 0 to 9 from step 0 and 0 to 4 continued")
    a.add_argument("--out", type=Path, default=Path("runs/walk"), help="one folder per run")
    a.add_argument("--workers", type=int, default=32, help="processes for the bodies")
    a.add_argument("--schedule", choices=sorted(SCHEDULES), default="scratch")
    a.add_argument("--resume", type=Path, help="state.pkl to go on from; a new --schedule starts there")
    a.add_argument("--smoke", action="store_true", help="two updates of 64 steps with 4 bodies, no checks")
    args = a.parse_args()
    train(args) if args.what == "train" else select(args)


if __name__ == "__main__":
    main()
