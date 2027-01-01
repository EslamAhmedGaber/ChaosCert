"""Exact laws of two functions of one Gaussian variable: the built-in class and a truncated Hermite expansion.

Both are written as X = h(xi) with xi standard normal.  If the set {h <= x} is known as a union of intervals, the
distribution function is a sum of normal probabilities, and tail means are integrals of h over the same intervals.
``ImageLaw`` does this once; the two classes supply the intervals and the integral of h.
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
from numpy.polynomial import hermite_e
from scipy.optimize import brentq
from scipy.special import lambertw, ndtr, ndtri, wrightomega

INF = math.inf
MAX_ORDER = 170  # 171! exceeds double precision


def normal_density(x: float) -> float:
    return 0.0 if math.isinf(x) else math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def normal_probability(a: float, b: float) -> float:
    """P(a < xi < b), computed in the tail where the two values are small."""
    return float(ndtr(-a) - ndtr(-b)) if a > 0 else float(ndtr(b) - ndtr(a))


class ImageLaw:
    """Distribution of X = h(xi).  Subclasses define ``sublevel``, ``pdf``, ``_integral`` and ``_start``."""

    def sublevel(self, x: float) -> list[tuple[float, float]]:
        """{xi : h(xi) <= x} as ordered, disjoint intervals."""
        raise NotImplementedError

    def superlevel(self, x: float) -> list[tuple[float, float]]:
        ends = [-INF] + [e for interval in self.sublevel(x) for e in interval] + [INF]
        return [(a, b) for a, b in zip(ends[::2], ends[1::2]) if a < b]

    def cdf(self, x: float) -> float:
        return math.fsum(normal_probability(a, b) for a, b in self.sublevel(x))

    def quantile(self, p: float) -> float:
        if not 0 < p < 1:
            raise ValueError("p must lie in (0, 1)")
        x, step = self._start(p)
        excess = self.cdf(x) - p
        if excess == 0:
            return x
        direction = -1.0 if excess > 0 else 1.0
        near, far = x, x + direction * step
        while (self.cdf(far) - p) * direction < 0:
            step *= 2
            near, far = far, far + direction * step
        return float(brentq(lambda v: self.cdf(v) - p, min(near, far), max(near, far), xtol=1e-300, rtol=1e-15, maxiter=300))

    def lower_mean(self, p: float, quantile: float | None = None) -> float:
        """E[X | X <= quantile(p)]."""
        x = self.quantile(p) if quantile is None else quantile
        return math.fsum(self._integral(a, b) for a, b in self.sublevel(x)) / p

    def upper_mean(self, p: float, quantile: float | None = None) -> float:
        """E[X | X >= quantile(1 - p)]."""
        x = self.quantile(1 - p) if quantile is None else quantile
        return math.fsum(self._integral(a, b) for a, b in self.superlevel(x)) / p


class TiltedLaw(ImageLaw):
    """Exact law of X = A exp(sigma Z - sigma^2 lam/2) (1 + q (Z - sigma lam)), Z ~ N(0, lam).

    With s = sigma sqrt(lam), r = q / sigma and v = s xi - s^2 this is X = C e^v (1 + r v), C = A e^(s^2/2).  The form
    stays regular as q -> 0, where X is lognormal.  Its inverse is v = W(y e^(1/r) / r) - 1/r with y = x / C, where W
    is the Lambert function: W_0 to the right of the turning point v = -1 - 1/r and W_-1 to the left.
    """

    def __init__(self, A: float, sigma: float, q: float, lam: float):
        if not (math.isfinite(lam) and lam > 0):
            raise ValueError("the variance must be positive")
        self.A, self.sigma, self.q, self.lam = float(A), float(sigma), float(q), float(lam)
        self.s, self.r = self.sigma * math.sqrt(self.lam), self.q / self.sigma
        self.C = self.A * math.exp(self.s**2 / 2)

    def __call__(self, z):
        v = self.sigma * np.asarray(z, float) - self.s**2
        return self.C * np.exp(v) * (1 + self.r * v)

    def roots(self, x: float) -> dict[str, float]:
        """Solutions v of C e^v (1 + r v) = x, labelled "right" and "left" of the turning point."""
        y, r = x / self.C, self.r
        if r == 0:
            return {"right": math.log(y)} if y > 0 else {}
        if abs(r) < 1e-9:  # W - 1/r would lose every digit, and the normal law has no mass near the other root
            other = {"right": -1 / r} if r < 0 or y == 0 else {}
            return {"right" if r > 0 else "left": self._polish(math.log(y), y), **other} if y > 0 else other
        if y == 0:
            return {"right": -1 / r}
        size = math.log(abs(y)) - math.log(abs(r)) + 1 / r  # the argument of W is exp(size) or -exp(size)
        if (y > 0) == (r > 0):
            w = {"right": float(wrightomega(size))}
        elif size > -1:
            return {}
        elif size > -700:
            t = -math.exp(size)
            w = {"right": float(lambertw(t, 0).real), "left": float(lambertw(t, -1).real)}
        else:
            w = {"right": 0.0, "left": _far_branch(size)}
        return {side: self._polish(value - 1 / r, y) for side, value in w.items()}

    def _polish(self, v: float, y: float) -> float:
        """Newton steps on v + log|1 + r v| = log|y|; they remove the cancellation in W - 1/r when r is small."""
        for _ in range(4):
            factor = 1 + self.r * v
            if factor == 0 or (factor > 0) != (y > 0):
                break
            slope = 1 + self.r / factor  # zero at the turning point, where W itself is the better value
            step = (v + math.log(abs(factor)) - math.log(abs(y))) / slope if abs(slope) > 1e-3 else math.inf
            if not abs(step) < 0.1 * (1 + abs(v)):
                break
            v -= step
        return v

    def sublevel(self, x: float) -> list[tuple[float, float]]:
        cut = {side: (v + self.s**2) / self.s for side, v in self.roots(x).items()}
        if self.r >= 0:  # X falls, then rises; for r = 0 it only rises
            return [(cut.get("left", -INF), cut["right"])] if cut else []
        if not cut:  # X rises, then falls, and x is above its maximum
            return [(-INF, INF)]
        return ([(-INF, cut["left"])] if "left" in cut else []) + [(cut["right"], INF)]

    def pdf(self, x: float) -> float:
        out = 0.0
        for v in self.roots(x).values():
            slope, xi = abs(1 + self.r + self.r * v), (v + self.s**2) / self.s
            if slope > 0:
                out += math.exp(-xi * xi / 2 - v) / slope
        return out / (math.sqrt(2 * math.pi) * self.s * self.C)

    def _integral(self, a: float, b: float) -> float:
        """E[X; a < xi < b]: the factor e^v moves xi to N(s, 1)."""
        a, b = a - self.s, b - self.s
        return self.A * (normal_probability(a, b) + self.r * self.s * (normal_density(a) - normal_density(b)))

    def _start(self, p: float) -> tuple[float, float]:
        x = float(self(math.sqrt(self.lam) * ndtri(p if self.r > -0.5 else min(p, 0.5))))
        return x, 0.05 * max(abs(x), 1e-3 * self.C)


def _far_branch(size: float) -> float:
    """W_-1(-e^size) for size << 0, from w + log(-w) = size."""
    w = size - math.log(-size)
    for _ in range(6):
        w -= (w + math.log(-w) - size) / (1 + 1 / w)
    return w


class HermiteSeriesLaw(ImageLaw):
    """Exact law of a truncated expansion X_N = sum_k c_k lam^(k/2) He_k(Z / sqrt(lam))."""

    def __init__(self, coefficients, lam: float):
        c = np.atleast_1d(np.asarray(coefficients, float))
        if c.ndim != 1 or len(c) > MAX_ORDER + 1 or not np.all(np.isfinite(c)):
            raise ValueError(f"coefficients must be a one-dimensional array of finite numbers, up to order {MAX_ORDER}")
        if not (math.isfinite(lam) and lam > 0):
            raise ValueError("the variance must be positive")
        k = np.arange(len(c))
        a = c * math.sqrt(lam) ** k
        size = np.abs(a) * np.array([math.sqrt(math.factorial(j)) for j in k])  # standard deviation of each term
        used = np.nonzero(size > 1e-30 * size.max())[0] if size.any() else []
        if not len(used) or used[-1] == 0:
            raise ValueError("the truncated expansion is constant")
        self.a, self.lam = a[: used[-1] + 1], float(lam)
        self.slope = hermite_e.hermeder(self.a)

    def __call__(self, xi):
        return hermite_e.hermeval(np.asarray(xi, float), self.a)

    def crossings(self, x: float) -> np.ndarray:
        """Real solutions of X_N = x: eigenvalues of the companion matrix, then three Newton steps."""
        shifted = self.a.copy()
        shifted[0] -= x
        found = hermite_e.hermeroots(shifted)
        xi = found.real[np.abs(found.imag) < 1e-7 * np.maximum(1.0, np.abs(found.real))]
        for _ in range(3):
            slope = hermite_e.hermeval(xi, self.slope)
            step = np.divide(hermite_e.hermeval(xi, shifted), slope, out=np.zeros_like(xi), where=slope != 0)
            xi = np.where(np.abs(step) < 1e-4 * (1 + np.abs(xi)), xi - step, xi)
        return np.sort(xi)

    def sublevel(self, x: float) -> list[tuple[float, float]]:
        cuts = self.crossings(x)
        if not len(cuts):
            return [(-INF, INF)] if self(0.0) <= x else []
        inner = (cuts[:-1] + cuts[1:]) / 2
        low = self(np.concatenate([[cuts[0] - 1], inner, [cuts[-1] + 1]])) <= x
        out: list[tuple[float, float]] = []
        for (a, b), keep in zip(pairwise([-INF, *map(float, cuts), INF]), low):
            if keep and out and out[-1][1] == a:
                out[-1] = (out[-1][0], b)
            elif keep:
                out.append((a, b))
        return out

    def pdf(self, x: float) -> float:
        slopes = [(xi, abs(float(hermite_e.hermeval(xi, self.slope)))) for xi in self.crossings(x)]
        return math.fsum(normal_density(xi) / d for xi, d in slopes if d > 0)

    def _integral(self, a: float, b: float) -> float:
        """Integral of X_N against the normal density: d/dxi (He_(k-1) phi) = -He_k phi."""
        edge = lambda xi: 0.0 if math.isinf(xi) else normal_density(xi) * float(hermite_e.hermeval(xi, self.a[1:]))
        return float(self.a[0]) * normal_probability(a, b) + edge(a) - edge(b)

    def _start(self, p: float) -> tuple[float, float]:
        sample = self(ndtri((np.arange(2000) + 0.5) / 2000))
        low, x, high = np.quantile(sample, [max(p - 0.01, 0.0), p, min(p + 0.01, 1.0)])
        return float(x), max(float(high - low), 1e-12 * float(np.abs(sample).max()))
