"""Train a Dale's-law rate network on context switching by backpropagation through time.

The network obeys the limits of nsp.odor: the same rate equation, signed cells, bounded weights, biases and time
constants, and at most 50,000 edges. Which edges exist is drawn once at the start. Every update uses 256 fresh
episodes, and the difficulty (delays, altered odors, the finer time step) rises along a fixed schedule. The result is
the saved state with the best score on development odors.

  python baselines/odor.py --seed 0 --out runs/odor        one run of the paper (a GPU is needed in practice)
  python baselines/odor.py --smoke --out runs/smoke        three small updates on a CPU
"""
import argparse
from dataclasses import replace
from functools import partial
import json
import math
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nsp.odor import scoring, stimuli  # noqa: E402
from nsp.odor.network import PORTS, compile_network, simulate, size  # noqa: E402

N = 512
EXCITATORY = 333              # cells 0 to 332; cells 0 and 1 are the two outputs
EDGES = 48_000                # 12,000 input and 36,000 recurrent edges
UPDATES = 135_000
LEARNING_RATE = 1e-3
PANELS = 2                    # sets of 128 episodes per update
LEAK = .05                    # slope of the surrogate gradient where the rate function is flat
CHECKPOINT = 50               # steps recomputed together in the backward pass
DEVELOPMENT_SEEDS = (320001, 320002)


# --------------------------------------------------------------------------------------------- initial network
def initial_network(seed):
    """(parameters, constants). The random draws use PyTorch's generator, so a seed gives the paper's network."""
    import torch
    n, k, ne = N, PORTS, EXCITATORY
    signs = torch.ones(n)
    signs[ne:] = -1.

    # Edges. Outputs receive every cell and port, half-slow excitatory cells keep their self-connection, and the rest
    # of the budget is spread at random.
    gen = torch.Generator().manual_seed(seed)
    input_edges = EDGES // 4
    chosen = torch.topk(torch.rand((n - 2) * k, generator=gen), input_edges - 2 * k).indices
    inputs = torch.zeros((n - 2) * k)
    inputs[chosen] = 1.
    u_mask = torch.cat([torch.ones(2, k), inputs.view(n - 2, k)])
    w_mask = torch.zeros(n, n)
    w_mask[range(2, ne), range(2, ne)] = 1.
    w_mask[:2] = 1.
    free = (w_mask == 0.).nonzero()
    chosen = free[torch.randperm(len(free), generator=gen)[:EDGES - input_edges - int(w_mask.sum())]]
    w_mask[chosen[:, 0], chosen[:, 1]] = 1.

    # Weak random weights with slightly stronger inhibition; half of the excitatory cells integrate slowly through a
    # self-connection near 1.
    gen = torch.Generator().manual_seed(seed + 100)
    fan_e, fan_i = (float(m.sum()) / n for m in (w_mask[:, :ne], w_mask[:, ne:]))
    scale = .02 / math.sqrt(fan_e)
    w = torch.empty(n, n).uniform_(0., 1., generator=gen)
    w[:, :ne] *= scale
    w[:, ne:] *= scale * (fan_e / fan_i) * 1.10
    w.fill_diagonal_(0.)
    slow = (ne - 2) // 2
    w[range(2, 2 + slow), range(2, 2 + slow)] = torch.empty(slow).uniform_(.85, .98, generator=gen)
    u = torch.empty(n, k).normal_(0., .30 / math.sqrt(float(u_mask.sum()) / n), generator=gen)
    tau = torch.empty(n).uniform_(.15, 1., generator=gen)
    tau[:2] = .15
    bias = torch.zeros(n)
    bias[:2] = .45

    def array(x):
        return jnp.asarray(x.numpy())
    return (dict(w=array(w * w_mask), u=array(u * u_mask), b=array(bias), tau=array(tau)),
            dict(w_mask=array(w_mask), u_mask=array(u_mask), signs=array(signs)))


def project(p, c):
    """The nearest parameters inside the limits. `w` holds magnitudes, rows are destinations."""
    return dict(w=jnp.clip(p["w"], 0., 12.) * c["w_mask"], u=jnp.clip(p["u"], -12., 12.) * c["u_mask"],
                b=jnp.clip(p["b"], -8., 8.), tau=jnp.clip(p["tau"], .1, 1.))


def export(p, c):
    """The trained network as an nsp.odor dictionary."""
    p, c = ({k: np.asarray(v, np.float64) for k, v in d.items()} for d in (p, c))
    w = np.clip(p["w"], 0., 12.) * c["w_mask"] * c["signs"][None]
    u = np.clip(p["u"], -12., 12.) * c["u_mask"]
    neurons = [dict(type="E" if s > 0 else "I", tau=float(np.clip(t, .1, 1.)), bias=float(np.clip(b, -8., 8.)))
               for s, t, b in zip(c["signs"], p["tau"], p["b"])]

    def edges(m):
        return [[int(a), int(b), float(m[b, a])] for b, a in zip(*np.nonzero(np.abs(m) > 1e-6))]
    return dict(neurons=neurons, synapses=edges(w), inputs=edges(u), outputs=[0, 1])


# --------------------------------------------------------------------------------------------- training episodes
def retimed(events, gap, delay):
    """The same episodes with another gap before the outcome and another retention interval."""
    _, stress_gap, stress_delay = stimuli.LEVELS["stress"]
    new = {stress_gap: gap, stress_delay: delay}
    return [e if e.sensory.any() else replace(e, seconds=new.get(e.seconds, e.seconds)) for e in events]


def training_condition(step, steps, rng):
    """Alteration, first context, gap, delay and time step of one update. Difficulty rises with step / steps."""
    done = step / max(1, steps)
    if done < .20:
        gap, delay, modes = .10, .5, ["intact", "far4", "near4"]
    elif done < .45:
        gap, delay, modes = .20, 2., ["intact", "omit", "insert", "swap", "far4", "near4", "tie"]
    else:
        gap, delay = .35, 6.
        modes = ["intact", "omit", "insert", "delete", "swap", "add", "near", "far4", "far4", "near4", "near4",
                 "tie", "tie4"]
    mode, first = str(rng.choice(modes)), int(rng.integers(0, 2))
    ms = 25 if done >= .60 and rng.random() < .40 else 50
    return mode, first, gap, delay, ms


def training_batch(seed, update, steps, panels):
    """Episodes of one update: inputs (event, episode, port), answers (episode, query), event of every step, and the
    step at which every query ends (episode, query)."""
    mode, first, gap, delay, ms = training_condition(update - 1, steps, np.random.default_rng([4242, update]))

    def episodes(run, panel):
        maps = 20_000_000 + (10 * run + 50 + panel) * 1_000_000 + 500_000 + update - 1    # new odors every update
        events, y, _ = stimuli.context_panel(maps, mode, first)
        return retimed(events, gap, delay), y
    sets = [episodes(seed, panel) for panel in range(panels)]
    x = np.concatenate([np.stack([e.sensory for e in events]).astype(np.float32) for events, _ in sets], 1)
    axes = [time_axis(events, ms) for events, _ in sets]                              # each set has its own query order
    stop = np.concatenate([np.tile(stop, (128, 1)) for _, stop in axes])
    return x, np.concatenate([y for _, y in sets]), axes[0][0], stop, mode, ms


def time_axis(events, ms):
    """(event of every step, last step of every query). Padded to whole checkpoint blocks."""
    steps = [round(e.seconds * 1000 / ms) for e in events]
    index, end = np.repeat(np.arange(len(steps)), steps), np.cumsum(steps)
    stop = np.zeros(1 + max(e.probe for e in events), int)
    for e, last in zip(events, end):
        if e.probe >= 0:
            stop[e.probe] = last
    index = np.concatenate([index, np.full(-len(index) % CHECKPOINT, len(steps) - 1)])
    return index, stop


# --------------------------------------------------------------------------------------------- simulation and loss
@jax.custom_vjp
def rate(z):
    """clip(z, 0, 1) with a small slope outside the linear range in the backward pass."""
    return jnp.clip(z, 0., 1.)


rate.defvjp(lambda z: (jnp.clip(z, 0., 1.), (z >= 0) & (z <= 1)), lambda inside, g: (jnp.where(inside, g, LEAK * g),))


def forward(p, c, x, index, stop, ms):
    """Output rates (episode, query, side), averaged over the last 0.25 s of every query."""
    q = project(p, c)
    wt = (q["w"] * c["signs"][None]).T
    drive = x @ q["u"].T + q["b"]
    alpha = (ms / 1000.) / q["tau"]

    def step(r, i):
        r = r + alpha * (rate(drive[i] + r @ wt) - r)
        return r, r[:, :2]

    def block(r, steps):
        return jax.lax.scan(step, r, steps)
    _, y = jax.lax.scan(jax.checkpoint(block), jnp.zeros((x.shape[1], N)), index.reshape(-1, CHECKPOINT))
    y = y.reshape((-1,) + y.shape[2:])
    last = stop[:, :, None] - 1 - jnp.arange(250 // ms)
    return y[last, jnp.arange(x.shape[1])[:, None, None]].mean(2)


def loss_fn(p, c, x, y, index, stop, ms):
    """Choose the right side by a margin, or keep the outputs equal where the network must decline (answer -1).

    The first term holds the mean of the two outputs near 0.45. Without it both saturate and learning stops."""
    out = forward(p, c, x, index, stop, ms)
    d = out[..., 1] - out[..., 0]
    loss = 2. * ((out.mean(-1) - .45) ** 2).mean() + .05 * (d[:, :2] ** 2).mean()    # no preference before learning
    d = d[:, 2:]
    choose, decline = (y >= 0).astype(jnp.float32), (y == -1).astype(jnp.float32)
    right = (y == 1).astype(jnp.float32)
    n = jnp.maximum(choose.sum(), 1.)
    loss += (optax.sigmoid_binary_cross_entropy(10. * d, right) * choose).sum() / n
    loss += .5 * (jax.nn.relu(.2 - (2 * right - 1) * d) * choose).sum() / n
    return loss + ((2. * jax.nn.relu(jnp.abs(d) - .015) + d ** 2) * decline).sum() / jnp.maximum(decline.sum(), 1.)


OPTIMIZER = optax.chain(optax.clip_by_global_norm(1.), optax.scale_by_adam())


@partial(jax.jit, static_argnames="ms")
def train_step(p, state, c, x, y, index, stop, rate_now, ms):
    """One Adam step followed by projection onto the limits."""
    loss, g = jax.value_and_grad(loss_fn)(p, c, x, y, index, stop, ms)
    norm = optax.global_norm(g)
    step, new_state = OPTIMIZER.update(g, state, p)
    new = project(jax.tree_util.tree_map(lambda v, d: v - rate_now * d, p, step), c)
    fine = jnp.isfinite(loss) & jnp.isfinite(norm)              # skip the update if anything overflowed

    def keep(a, b):
        return jax.tree_util.tree_map(lambda m, n: jnp.where(fine, m, n), a, b)
    return keep(new, p), keep(new_state, state), loss, norm


def learning_rate(update, steps, base):
    """Linear warm-up over the first 2% of the updates, then a cosine down to 5%."""
    warm = max(10, steps // 50)
    progress = max(0, update - warm) / max(1, steps - warm)
    return base * min(1., update / warm) * (.05 + .95 * .5 * (1 + math.cos(math.pi * progress)))


# --------------------------------------------------------------------------------------------- development score
def paired_accuracy(spec, seeds=DEVELOPMENT_SEEDS, ms=50):
    """Share of pairs answered correctly in both contexts, on development odors."""
    net, hit, total = compile_network(spec), 0, 0
    for seed in seeds:
        for mode in scoring.FOUR:
            for first in (0, 1):
                events, y, _ = stimuli.context_panel(seed, mode, first)
                right = scoring.choices(simulate(net, events, ms)[:, 2:]) == y
                both = right[:, 0::2] & right[:, 1::2]
                hit, total = hit + int(both.sum()), total + both.size
    return hit / total


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--seed", type=int, default=0, help="the paper uses 0 to 15")
    a.add_argument("--updates", type=int, default=UPDATES)
    a.add_argument("--check", type=int, default=5000, help="updates between development scores")
    a.add_argument("--out", type=Path, default=Path("runs/odor"))
    a.add_argument("--smoke", action="store_true", help="three updates on 128 episodes, no development score")
    args = a.parse_args()
    steps, panels = (3, 1) if args.smoke else (args.updates, PANELS)
    args.out.mkdir(parents=True, exist_ok=True)

    p, c = initial_network(args.seed)
    state, start, best = OPTIMIZER.init(p), time.time(), 0.
    for update in range(1, steps + 1):
        x, y, index, stop, mode, ms = training_batch(args.seed, update, steps, panels)
        p, state, loss, norm = train_step(p, state, c, x, y, index, stop, learning_rate(update, steps, LEARNING_RATE),
                                          ms=ms)
        if update <= 3 or update % 100 == 0:
            print(f"update {update} {mode} {ms} ms loss {float(loss):.4f} gradient {float(norm):.2f} "
                  f"{time.time() - start:.0f} s", flush=True)
        if update == steps or (update % args.check == 0 and not args.smoke):
            spec = export(p, c)
            path = args.out / f"seed_{args.seed:02d}.json"
            score = 0. if args.smoke else min(paired_accuracy(spec, ms=step) for step in (50, 25))
            print(f"update {update} development pairs {score:.3f}", flush=True)
            if score >= best:                                    # the later one on a tie
                best = score
                path.write_text(json.dumps(spec, separators=(",", ":")))
                print("saved", path, size(compile_network(spec)), flush=True)


if __name__ == "__main__":
    main()
