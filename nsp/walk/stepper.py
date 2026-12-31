"""One neural step of the walking network (0.25 or 0.125 ms).

Synaptic input changes conductance (reversal 0 mV for excitation, -80 mV for inhibition) and decays exponentially;
every connection has the same 1 ms delay. Spiking cells emit when they cross threshold; graded cells release at a
rate that grows with voltage above threshold, up to 300 per second.
"""
import numpy as np


class NeuralStepper:
    def __init__(self, net, dt_ms=.25):
        delay = int(round(1. / dt_ms))
        if delay < 1 or abs(delay * dt_ms - 1.) > 1e-10:
            raise ValueError("dt must divide the fixed 1-ms delay")
        self.n, self.dt_ms, self.delay, self.tick = len(net.roles), float(dt_ms), delay, 0
        self.p = {k: np.array(v, dtype=float) for k, v in net.parameters.items()}
        p = self.p
        self.weights = net.weights.tocsr()
        self.spiking = net.kind == "spike"
        self.graded = np.flatnonzero(~self.spiking)
        self.graded_transpose = self.weights[self.graded].T.tocsr() if len(self.graded) else None
        signs = np.asarray(net.signs)[self.graded]
        self.excites, self.inhibits = (signs > 0).astype(float), (signs < 0).astype(float)
        self.graded_index = np.full(self.n, -1, dtype=np.int64)
        self.graded_index[self.graded] = np.arange(len(self.graded))
        self.de, self.di, self.da = (np.exp(-self.dt_ms / p[k]) for k in ("tau_e", "tau_i", "tau_a"))
        self.he, self.hi, self.ha = np.sqrt(self.de), np.sqrt(self.di), np.sqrt(self.da)
        self.v = p["rest"].copy()
        self.ge, self.gi, self.ga = (np.zeros(self.n) for _ in range(3))
        self.last = np.full(self.n, -10 ** 9, np.int64)
        self.refractory = np.ceil(p["refractory"] / self.dt_ms - 1e-10).astype(int)
        self.spike_ring = [np.empty(0, np.int32) for _ in range(delay + 1)]
        self.graded_ring = [np.zeros(len(self.graded)) for _ in range(delay + 1)]

    def step(self, events):
        """Advance one step. `events` lists sensory cells that receive an input event; returns spikes and release."""
        k, p = self.tick, self.p
        em, im, am = self.ge * self.he, self.gi * self.hi, self.ga * self.ha
        total = 1. + em + im + am
        equilibrium = (p["rest"] - 80. * (im + am)) / total
        available = (k - self.last) >= self.refractory
        v = equilibrium + (self.v - equilibrium) * np.exp(-self.dt_ms * total / p["tau_m"])
        self.v = np.where(available | ~self.spiking, v, p["reset"])
        self.ge *= self.de
        self.gi *= self.di
        self.ga *= self.da
        fired = np.flatnonzero(self.spiking & available & (self.v > p["threshold"])).astype(np.int32)
        now, due = k % (self.delay + 1), (k - self.delay) % (self.delay + 1)
        self.spike_ring[now] = fired
        release = np.empty(0)
        if len(self.graded):
            g = self.graded
            release = np.clip(p["graded_gain"][g] * (self.v[g] - p["threshold"][g]), 0., 300.) * self.dt_ms / 1000.
            self.graded_ring[now] = release
        if k >= self.delay:
            ids = self.spike_ring[due]
            if len(ids):
                out = self.weights[ids]
                up = out.data > 0
                self.ge += np.bincount(out.indices[up], weights=out.data[up], minlength=self.n)
                self.gi += np.bincount(out.indices[~up], weights=-out.data[~up], minlength=self.n)
            if len(self.graded):
                self.ge += self.graded_transpose.dot(self.graded_ring[due] * self.excites)
                self.gi -= self.graded_transpose.dot(self.graded_ring[due] * self.inhibits)
        if len(events):
            np.add.at(self.ge, events, p["input_weight"][events])
        if len(fired):
            self.v[fired] = p["reset"][fired]
            self.ga[fired] += p["adapt_jump"][fired]
            self.last[fired] = k
        self.tick += 1
        return fired, release

    def check(self):
        if not all(np.isfinite(x).all() for x in (self.v, self.ge, self.gi, self.ga)):
            raise FloatingPointError("nonfinite neural state")
        if any((x < -1e-10).any() for x in (self.ge, self.gi, self.ga)):
            raise FloatingPointError("negative conductance")

    def reset(self):
        """Erase all activity: resting voltage, no conductance, nothing in transit."""
        self.v[:] = self.p["rest"]
        for x in (self.ge, self.gi, self.ga):
            x[:] = 0.
        self.last[:] = -10 ** 9
        self.spike_ring = [np.empty(0, np.int32) for _ in self.spike_ring]
        for x in self.graded_ring:
            x[:] = 0.

    def state(self):
        return dict(v=self.v.copy(), ge=self.ge.copy(), gi=self.gi.copy(), ga=self.ga.copy(), last=self.last.copy(),
                    spike_ring=[x.copy() for x in self.spike_ring], graded_ring=[x.copy() for x in self.graded_ring])

    def transplant(self, donor, cells):
        """Overwrite the state of `cells`, and nothing else, with the state recorded in another episode."""
        cells = np.asarray(cells, dtype=np.int64)
        for k in ("v", "ge", "gi", "ga", "last"):
            getattr(self, k)[cells] = donor[k][cells]
        graded = self.graded_index[cells]
        graded = graded[graded >= 0]
        for i, other in enumerate(donor["spike_ring"]):
            mine = self.spike_ring[i]
            self.spike_ring[i] = np.sort(np.concatenate(
                [mine[~np.isin(mine, cells)], other[np.isin(other, cells)]])).astype(np.int32)
            if len(graded):
                self.graded_ring[i][graded] = donor["graded_ring"][i][graded]
