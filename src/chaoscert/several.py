"""Several Gaussian inputs: bounds for X = F(xi_1, ..., xi_d) from an expansion X_N or any other surrogate of F.

The ES bound and the density-free VaR interval need only R = E|X - X_N|^2, whatever the number of inputs.  What changes
with d > 1 is the law of X_N, which has no closed form.  It is sampled here, and the sampling error is part of the result.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np
from scipy.special import ndtri
from scipy.stats import binom

from .bounds import check, es_bound
from .certify import RiskCertificate, _level, _versions

SCOPE = (
    "Bounds cover the error E|X - X_N|^2 and the sampling of X_N. The sampling error of ES uses the normal approximation; "
    "that of VaR uses exact binomial limits. Each holds at the stated confidence. A tail taken from validation runs is a further "
    "statistical limit, and its confidence is approximate. Rounding and model error are not included."
)
CHUNK, BLOCK = 1 << 16, 1 << 13  # points per call of the surrogate, and per step of an expansion (fits into the cache)


@dataclass(frozen=True)
class SampledCertificate(RiskCertificate):
    """A ``RiskCertificate`` whose law of X_N was sampled; ``es_bound`` is the sum of the two parts given here."""

    es_truncation: float = 0.0
    es_sampling: float = 0.0
    dimension: int = 1
    samples: int = 0
    seed: int = 0
    confidence: float = 0.99

    def __str__(self) -> str:
        low, high = self.var_interval
        name = f"order N = {self.order}" if self.order is not None else "surrogate"
        return (
            f"ES_{self.alpha:g}  = {self.es:.6g}  +/- {self.es_bound:.2e}  (truncation {self.es_truncation:.1e}, sampling {self.es_sampling:.1e})\n"
            f"VaR_{self.alpha:g} = {self.var:.6g}  in [{low:.6g}, {high:.6g}]\n"
            f"{name}, {self.dimension} inputs, {self.side} tail\n"
            f"E|X - X_N|^2 = {self.mean_square_tail:.3e} ({self.tail_source})"
        )


class HermiteExpansion:
    """X_N = sum_j a_j prod_i h_(n_ji)(xi_i) with h_k = He_k / sqrt(k!) and independent standard normal xi_i.

    ``indices`` has one row of orders (n_j1, ..., n_jd) for each coefficient.
    """

    def __init__(self, indices, coefficients):
        n, a = np.asarray(indices), np.asarray(coefficients, float)
        if n.ndim != 2 or n.size == 0 or a.shape != (len(n),):
            raise ValueError("indices must be a table with one row for each coefficient")
        if not np.issubdtype(n.dtype, np.integer) or n.min() < 0:
            raise ValueError("indices must be nonnegative integers")
        if not np.all(np.isfinite(a)):
            raise ValueError("the coefficients must be finite")
        self.indices, self.coefficients = n, a

    @property
    def dimension(self) -> int:
        return self.indices.shape[1]

    @property
    def order(self) -> int:
        return int(self.indices.sum(axis=1).max())

    def __call__(self, points) -> np.ndarray:
        x = _points(points, self.dimension)
        out = np.zeros(len(x))
        for start in range(0, len(x), BLOCK):
            part = slice(start, start + BLOCK)
            for j, term in _terms(self.indices, x[part]):
                out[part] += self.coefficients[j] * term
        return out

    @classmethod
    def fit(cls, points, values, order: int) -> HermiteExpansion:
        """Least-squares fit of all terms up to the total ``order`` to runs of a model at standard normal points."""
        x = np.asarray(points, float)
        x = _points(x, x.shape[1] if x.ndim == 2 else 0)
        y = _values(values, len(x))
        n = total_degree(x.shape[1], order)
        if len(x) < len(n):
            raise ValueError(f"order {order} in {x.shape[1]} inputs has {len(n)} terms and needs at least as many runs; twice as many are advisable")
        matrix = np.empty((len(x), len(n)))
        for j, term in _terms(n, x):
            matrix[:, j] = term
        a, _, rank, _ = np.linalg.lstsq(matrix, y, rcond=None)
        if rank < len(n):
            raise ValueError("the points do not determine all coefficients")
        return cls(n, a)


def total_degree(dimension: int, order: int) -> np.ndarray:
    """All rows of orders with sum at most ``order``, sorted by that sum."""
    if dimension < 1 or order < 0:
        raise ValueError("the dimension must be positive and the order nonnegative")
    rows = [np.bincount(c, minlength=dimension) for k in range(order + 1) for c in combinations_with_replacement(range(dimension), k)]
    return np.array(rows, dtype=int)


def validation_spread(dimension: int, order: int) -> float:
    """How much further out than the inputs to draw validation runs: sqrt(1 + 3 (order + 1) / dimension).

    The error of an expansion of order N is led by its terms of order N + 1.  Under the weight with which such a term enters
    E|X - X_N|^2, the mean of |xi|^2 is d + 2 (N + 1), against d for the inputs.  Few standard normal points fall there.  The
    factor 2 would match that mean; 3 also serves errors that lie along a single direction (validation/limit_from_runs.py).
    One set of runs, drawn for the highest order, serves the lower orders as well.
    """
    if dimension < 1 or order < 0:
        raise ValueError("the dimension must be positive and the order nonnegative")
    return math.sqrt(1 + 3 * (order + 1) / dimension)


def tail_from_runs(surrogate, points, values, spread: float, confidence: float = 0.99) -> float:
    """Upper confidence limit of E|X - X_N|^2 from validation runs, which were not used to build the surrogate.

    ``points`` are ``spread`` times standard normal draws, with ``spread`` from ``validation_spread`` or any other value above
    1.  Each squared error is weighted by the ratio of the two densities.  The limit is m + s sqrt(c / (1 - c) / n), with m and
    s the mean and standard deviation of the n weighted squares and c the confidence (Cantelli's inequality with s in place
    of the true value).  ``docs/bounds.md`` reports how often it holds.
    """
    if not 0 < confidence < 1:
        raise ValueError("the confidence must lie in (0, 1)")
    if not 1 < spread < math.inf:
        raise ValueError("the spread must be above 1: plain standard normal points miss the largest errors, see validation_spread")
    x = np.asarray(points, float)
    if x.ndim != 2 or len(x) < 30:
        raise ValueError("give a table with at least 30 validation runs, one row for each")
    if abs(float(np.mean(x**2)) / spread**2 - 1) > 5 * math.sqrt(2 / x.size):
        warnings.warn(f"the points do not look like {spread:.3g} times standard normal draws; the limit may be wrong", RuntimeWarning, stacklevel=2)
    weight = spread ** x.shape[1] * np.exp(-np.sum(x**2, axis=1) * (1 - spread**-2) / 2)
    squares = weight * (_values(values, len(x)) - _values(surrogate(x), len(x))) ** 2
    return float(squares.mean() + squares.std(ddof=1) * math.sqrt(confidence / (1 - confidence) / len(x)))


def certify_surrogate(
    surrogate,
    dimension: int | None = None,
    *,
    tail: float | None = None,
    runs: tuple | None = None,
    alpha: float = 0.975,
    side: str = "lower",
    samples: int = 1_000_000,
    seed: int = 0,
    confidence: float = 0.99,
) -> SampledCertificate:
    """ES and VaR of X = F(xi) with bounds, from a surrogate X_N of F in d independent standard normal inputs.

    ``surrogate`` is a ``HermiteExpansion`` or any function that maps an (m, d) array of points to m values; give
    ``dimension`` for the latter.  Correlated inputs Z = L xi enter through the Cholesky factor L of their covariance.

    Give ``tail``, which is E|X - X_N|^2 or an upper bound of it, or ``runs`` = (points, values, spread): runs of the model
    that were not used to build the surrogate, at points drawn as ``spread`` times standard normal.  ``tail_from_runs`` then
    supplies the limit at the same ``confidence``.

    The free parameter of the VaR interval is chosen on a separate sample, so the binomial limits stay exact.
    """
    dimension = getattr(surrogate, "dimension", None) if dimension is None else dimension
    if not callable(surrogate):
        raise TypeError("the surrogate must be a HermiteExpansion or a function of an (m, d) array")
    if not isinstance(dimension, (int, np.integer)) or dimension < 1:
        raise ValueError("give the number of inputs as dimension")
    if (tail is None) == (runs is None):
        raise ValueError("give either tail or runs")
    if not 0 < confidence < 1:
        raise ValueError("the confidence must lie in (0, 1)")
    source = "user"
    if runs is not None:
        points, values, spread = runs
        tail = tail_from_runs(surrogate, _points(points, dimension), values, spread, confidence)
        source = f"{confidence:.4g} limit from {len(values)} validation runs"
    check(tail, alpha)
    _level(alpha, side)
    p, sign = 1.0 - alpha, 1.0 if side == "lower" else -1.0
    if samples * min(p, alpha) < 1000:
        raise ValueError(f"{samples} samples leave fewer than 1000 in the tail; ask for more")

    pilot_stream, main_stream = np.random.default_rng(seed).spawn(2)
    u = _free_parameter(_draw(surrogate, dimension, samples // 5, pilot_stream, sign), tail, p)
    y = _draw(surrogate, dimension, samples, main_stream, sign)  # the adverse side is now always the lower one
    if y[0] == y[-1]:
        raise ValueError("the surrogate is constant")
    count = round(samples * p)
    quantile, adverse = float(y[count - 1]), y[:count]
    mean = float(adverse.mean())
    error = math.sqrt((adverse.var() + (1 - p) * (quantile - mean) ** 2) / (samples * p))
    sampling = float(ndtri((1 + confidence) / 2)) * error
    low, high = _quantile_limits(y, p - u, p + u, (1 - confidence) / 2)
    shift = math.sqrt(tail / u)
    interval = (low - shift, high + shift) if sign > 0 else (-high - shift, -low + shift)

    truncation = es_bound(tail, alpha)
    inputs = {"surrogate": type(surrogate).__name__, "tail": float(tail)}
    if isinstance(surrogate, HermiteExpansion):
        inputs |= {"indices": surrogate.indices.tolist(), "coefficients": surrogate.coefficients.tolist()}
    return SampledCertificate(
        alpha=alpha,
        side=side,
        variance=1.0,
        order=getattr(surrogate, "order", None),
        mean_square_tail=float(tail),
        tail_source=source,
        es=sign * mean,
        es_bound=truncation + sampling,
        var=sign * quantile,
        var_bound=None,
        var_interval=interval,
        var_status="density-free interval: the density of X is not known",
        inputs=inputs,
        versions=_versions(),
        scope=SCOPE,
        es_truncation=truncation,
        es_sampling=sampling,
        dimension=int(dimension),
        samples=int(samples),
        seed=int(seed),
        confidence=confidence,
    )


def _draw(surrogate, dimension: int, m: int, stream, sign: float) -> np.ndarray:
    """Sorted sample of sign * X_N."""
    sizes = [CHUNK] * (m // CHUNK) + ([m % CHUNK] if m % CHUNK else [])
    return np.sort(sign * np.concatenate([_values(surrogate(stream.standard_normal((k, dimension))), k) for k in sizes]))


def _free_parameter(pilot: np.ndarray, R: float, p: float) -> float:
    """The u that makes the VaR interval shortest on the pilot sample; any u gives a valid interval."""
    room = min(p, 1 - p)
    u = np.geomspace(1e-4 * room, 0.95 * room, 80)
    width = np.quantile(pilot, p + u) - np.quantile(pilot, p - u) + 2 * np.sqrt(R / u)
    return float(u[np.argmin(width)])


def _quantile_limits(y: np.ndarray, below: float, above: float, miss: float) -> tuple[float, float]:
    """Order statistics that lie under the ``below``- and over the ``above``-quantile, each except with probability ``miss``."""
    first = int(binom.ppf(miss, len(y), below))  # P(fewer than ``first`` values under the quantile) < miss
    last = int(binom.isf(miss, len(y), above)) + 1
    return (float(y[first - 1]) if first >= 1 else -math.inf, float(y[last - 1]) if last <= len(y) else math.inf)


def _terms(indices: np.ndarray, x: np.ndarray):
    """Pairs (j, product of normalised Hermite polynomials for row j); rows in lexicographic order share leading factors."""
    m, d = x.shape
    table = np.ones((int(indices.max()) + 1, d, m))
    if len(table) > 1:
        table[1] = x.T
    for k in range(1, len(table) - 1):
        table[k + 1] = (x.T * table[k] - math.sqrt(k) * table[k - 1]) / math.sqrt(k + 1)
    partial, before = [np.ones(m)] * (d + 1), np.full(d, -1)
    for j in np.lexsort(indices.T[::-1]):
        row = indices[j]
        for i in range(int(np.argmax(row != before)), d):  # from the first order that changed
            partial[i + 1] = partial[i] * table[row[i], i] if row[i] else partial[i]
        before = row
        yield j, partial[d]


def _points(points, dimension: int) -> np.ndarray:
    x = np.asarray(points, float)
    if x.ndim != 2 or x.shape[1] != dimension or not len(x) or not np.all(np.isfinite(x)):
        raise ValueError("points must be a table of finite numbers, one row for each point and one column for each input")
    return x


def _values(values, m: int) -> np.ndarray:
    y = np.asarray(values, float)
    if y.shape != (m,) or not np.all(np.isfinite(y)):
        raise ValueError("one finite value is needed for each point")
    return y
