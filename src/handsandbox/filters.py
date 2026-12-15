"""One Euro filter (Casiez et al. 2012) for smoothing jittery signals."""
import math

import numpy as np


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        if not min_cutoff > 0:
            raise ValueError("min_cutoff must be > 0")
        if not d_cutoff > 0:
            raise ValueError("d_cutoff must be > 0")
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._t = None
        self._x = None
        self._dx = None

    def __call__(self, t: float, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        finite = bool(np.all(np.isfinite(x))) and math.isfinite(t)
        if self._t is None:
            if finite:
                self._t, self._x, self._dx = t, x.copy(), np.zeros_like(x)
            return x.copy()
        dt = t - self._t
        if not finite or not (dt > 1e-9):
            return self._x.copy()
        dx = (x - self._x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = 1.0 / (1.0 + (1.0 / (2.0 * np.pi * cutoff)) / dt)
        x_hat = a * x + (1 - a) * self._x
        self._t, self._x, self._dx = t, x_hat, dx_hat
        return x_hat.copy()
