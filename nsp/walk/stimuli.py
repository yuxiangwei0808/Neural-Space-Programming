"""What the walker smells and sees during a 20 s trial.

Four odor mixtures over 23 channels per antenna have the same total and drive each antenna equally: goal A, goal B,
cue 0 and cue 1. A cue at the start of the trial names the goal. The air is then neutral until 9 s, when both goals
appear 16 mm ahead, 1.5 mm to either side of the current heading. A looming object is a brightness ramp in both eyes.
"""
import numpy as np

from .body import interface


class Timeline:
    """The stimulus of one trial, computed from time and body pose only."""

    def __init__(self, case):
        spec, arrays = interface()
        t = case["timeline"]
        p = arrays["odor_profiles"]
        self.profiles = p / p.sum(axis=1, keepdims=True)
        self.neutral = self.profiles.mean(axis=0)
        self.probes = np.asarray(spec["body_probe_offsets_mm"], dtype=float)
        self.context = int(case["context"])
        self.cue_end, self.recue, self.sources_on = t["cue_end_s"], t.get("recue"), t["sources_on_s"]
        self.looming = t["looming"]
        self.onset = None
        if self.sources_on is not None:
            ahead, side = t["forward_mm"], int(t["a_side"]) * t["lateral_mm"]
            self.centers = np.array([[ahead, side], [ahead, -side]], float)

    def _mixture(self, probes):
        delta = probes[:, None] - self.centers[None]
        dx, dy = delta[:, :, 0], delta[:, :, 1]
        r2 = ((dx - .72) / .48) ** 2 + (dy / .92) ** 2
        logits = 1.10 - .025 * np.abs(dx) - .5 * (dy / .68) ** 2 + 3.60 * np.exp(-.5 * r2)
        logits = np.column_stack((logits, np.full(len(probes), .95)))
        mixture = np.exp(logits - logits.max(axis=1, keepdims=True))
        mixture /= mixture.sum(axis=1, keepdims=True)
        return mixture @ np.vstack((self.profiles[:2], self.neutral))

    def observe(self, position, rotation, t):
        if t < self.cue_end or (self.recue and self.recue[0] <= t < self.recue[1]):
            odor = np.tile(self.profiles[2 + self.context], (2, 1))
        elif self.sources_on is None or t < self.sources_on:
            odor = np.tile(self.neutral, (2, 1))
        else:
            if self.onset is None:
                heading = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
                c, s = np.cos(heading), np.sin(heading)
                self.onset = (position[:2].copy(), np.array([[c, -s], [s, c]]))
            origin, frame = self.onset
            odor = self._mixture(((position + self.probes @ rotation.T)[:, :2] - origin) @ frame)
        visual = np.zeros(2)
        if self.looming and self.looming[0] <= t < self.looming[1]:
            visual[:] = (t - self.looming[0]) / (self.looming[1] - self.looming[0])
        return dict(odor_intensity=odor.reshape(-1), visual_intensity=visual)
