"""Functionals of one centred Gaussian variable Z with variance ``lam``, and their Wick-Hermite coefficients.

``WickTilted``   X = A exp^(sigma Z) <> (1 + q Z), the class treated in closed form by
                 Ahmed, El-Beltagy and Elnady, CNSNS 166 (2027) 111045 ("the paper" below).
``Projection``   coefficients of any square-integrable function of Z (Definition 1 of the paper), by quadrature.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.hermite_e import hermeval
from scipy.special import roots_hermitenorm

from .laws import MAX_ORDER, TiltedLaw


@dataclass(frozen=True)
class WickTilted:
    """X = A exp(sigma Z - sigma^2 lam/2) (1 + q (Z - sigma lam)),  A > 0, sigma > 0.

    q = 0 is the lognormal case.  In rough Bergomi, A = xi0 and sigma = eta give the spot variance
    v_t, and q != 0 adds q times its sensitivity to eta.
    """

    A: float
    sigma: float
    q: float = 0.0

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.A, self.sigma, self.q)):
            raise ValueError("A, sigma and q must be finite")
        if self.A <= 0 or self.sigma <= 0:
            raise ValueError("WickTilted needs A > 0 and sigma > 0")

    def coefficients(self, order: int) -> np.ndarray:
        """c_0 = A and c_k = A sigma^(k-1)/(k-1)! (sigma/k + q)."""
        c, power = [self.A], self.A
        for k in range(1, order + 1):
            c.append(power * (self.sigma / k + self.q))
            power *= self.sigma / k
        return np.array(c)

    def tail(self, order: int, lam: float) -> float:
        """Mean-square truncation error E|X - X_N|^2 = A^2 sum_(k > N) mu^k/k! (1 + k q/sigma)^2, mu = sigma^2 lam.

        The series of Lemma 2 and Theorem 1 of the paper is summed until the rest is negligible.  Its terms are not
        negative, so double precision loses nothing to cancellation.
        """
        mu, beta, k = self.sigma**2 * lam, self.q / self.sigma, order + 1
        weight = math.exp(k * math.log(mu) - math.lgamma(k + 1))
        total = 0.0
        while True:
            term = weight * (1 + beta * k) ** 2
            total += term
            if k > 2 * mu + 4 and weight * (1 + abs(beta) * k) ** 2 <= 1e-18 * total:
                return total * self.A * self.A
            k += 1
            weight *= mu / k

    def second_moment(self, lam: float) -> float:
        mu, beta = self.sigma**2 * lam, self.q / self.sigma
        return self.A**2 * math.exp(mu) * ((1 + beta * mu) ** 2 + beta**2 * mu)

    def law(self, lam: float) -> TiltedLaw:
        return TiltedLaw(self.A, self.sigma, self.q, lam)


class Projection:
    """Chaos coefficients of X = F(Z) by Gauss-Hermite quadrature, with E|X - X_N|^2 for every order N.

    The mean-square error is the quadrature value of (F - X_N)^2 itself, so it stays accurate when it is far below
    E[X^2].  It is a numerical value, not a proved bound: the larger of the values from two rules is used, and
    ``tail`` warns if they differ by more than one per cent.  Kinks and jumps of F are the usual cause.
    """

    def __init__(self, F, lam: float, max_order: int, nodes: int = 400):
        if not (math.isfinite(lam) and lam > 0):
            raise ValueError("the variance must be positive")
        if not 0 <= max_order <= min(MAX_ORDER, nodes - 1):
            raise ValueError(f"the order must lie between 0 and {min(MAX_ORDER, nodes - 1)}")
        self.lam, self.max_order = float(lam), int(max_order)
        _, self._rough, _ = self._run(F, nodes)
        self.normalised, self._fine, self.second_moment = self._run(F, 2 * nodes)

    def _run(self, F, m: int) -> tuple[np.ndarray, np.ndarray, float]:
        x, w = roots_hermitenorm(m)
        keep = w > 0
        x, w = x[keep], w[keep] / w[keep].sum()
        y = np.asarray(F(math.sqrt(self.lam) * x), float)
        if y.shape != x.shape or not np.all(np.isfinite(y)):
            raise ValueError("F must map an array to an array of finite values of the same shape")
        h_prev, h, partial = np.zeros_like(x), np.ones_like(x), np.zeros_like(x)  # h = He_k / sqrt(k!)
        a, tail = np.empty(self.max_order + 1), np.empty(self.max_order + 1)
        for k in range(self.max_order + 1):
            a[k] = float(np.sum(w * y * h))
            partial = partial + a[k] * h
            tail[k] = float(np.sum(w * (y - partial) ** 2))
            h_prev, h = h, (x * h - math.sqrt(k) * h_prev) / math.sqrt(k + 1)
        return a, tail, float(np.sum(w * y * y))

    def coefficients(self, order: int) -> np.ndarray:
        """Wick coefficients c_0..c_order, X_N = sum_k c_k lam^(k/2) He_k(Z / sqrt(lam))."""
        return wick_from_orthonormal(self.normalised[: order + 1], self.lam)

    def tail(self, order: int, warn: bool = True) -> float:
        """E|X - X_N|^2, never reported below 1e-27 E[X^2], where rounding takes over."""
        a, b, floor = self._rough[order], self._fine[order], 1e-27 * self.second_moment
        if warn and abs(a - b) > max(0.01 * max(a, b), floor):
            text = f"E|X - X_N|^2 changed from {a:.3g} to {b:.3g} when the quadrature was doubled; do not rely on the bounds"
            warnings.warn(text, RuntimeWarning, stacklevel=3)
        return max(a, b, floor)


def wick_from_orthonormal(a, lam: float = 1.0) -> np.ndarray:
    """Coefficients c_k = a_k / sqrt(k! lam^k) from those of He_k / sqrt(k!), the basis of most polynomial chaos codes."""
    a = np.atleast_1d(np.asarray(a, float))
    if len(a) > MAX_ORDER + 1:
        raise ValueError(f"orders above {MAX_ORDER} are not supported")
    return np.array([v / math.sqrt(math.factorial(k)) / lam ** (k / 2) for k, v in enumerate(a)])


def project(F, lam: float, order: int, nodes: int = 400) -> tuple[np.ndarray, float]:
    """Wick-Hermite coefficients c_0..c_order of X = F(Z) and E|X - X_N|^2, both by quadrature (see ``Projection``)."""
    p = Projection(F, lam, order, nodes)
    return p.coefficients(order), p.tail(order)


def mean_square_error(F, coefficients, lam: float = 1.0, basis: str = "wick", nodes: int = 400) -> float:
    """E|F(Z) - X_N|^2 by quadrature for a series with any coefficients, for example fitted ones."""
    c = np.atleast_1d(np.asarray(coefficients, float))
    if basis == "orthonormal":
        c = wick_from_orthonormal(c, lam)
    elif basis != "wick":
        raise ValueError("basis must be 'wick' or 'orthonormal'")
    a = c * math.sqrt(lam) ** np.arange(len(c))
    values = []
    for m in (nodes, 2 * nodes):
        x, w = roots_hermitenorm(m)
        y = np.asarray(F(math.sqrt(lam) * x), float)
        values.append(float(np.sum(w * (y - hermeval(x, a)) ** 2) / w.sum()))
    if abs(values[1] - values[0]) > 0.01 * max(values):
        warnings.warn(f"the error changed from {values[0]:.3g} to {values[1]:.3g} when the quadrature was doubled", RuntimeWarning, stacklevel=2)
    return max(values)
