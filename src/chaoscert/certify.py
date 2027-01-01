"""The two calls: ``certify`` expands a functional and chooses the order from a tolerance, ``certify_series`` takes an
expansion that the user already has."""

from __future__ import annotations

import json
import math
import platform
from dataclasses import asdict, dataclass, field

import numpy as np
import scipy

from .bounds import check, density_floor, es_bound, var_bound, var_interval
from .functionals import Projection, WickTilted, wick_from_orthonormal
from .laws import MAX_ORDER, HermiteSeriesLaw

SCOPE = (
    "Bounds cover the truncation error E|X - X_N|^2 only. Quantile searches and polynomial evaluations use double precision; "
    "their rounding is not included."
)


@dataclass(frozen=True)
class RiskCertificate:
    """ES and VaR of the truncated expansion with bounds on their distance from those of X."""

    alpha: float
    side: str  # "lower": small X is adverse; "upper": large X is adverse
    variance: float  # variance of the Gaussian generator
    order: int
    mean_square_tail: float
    tail_source: str  # "closed form", "quadrature" or "user"
    es: float
    es_bound: float
    var: float
    var_bound: float | None  # None if the density test did not pass
    var_interval: tuple[float, float]  # always available, needs no density
    var_status: str
    inputs: dict = field(default_factory=dict)
    versions: dict = field(default_factory=dict)
    scope: str = SCOPE

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), **{"indent": 2, **kw})

    def __str__(self) -> str:
        v = f"+/- {self.var_bound:.2e}" if self.var_bound is not None else f"in [{self.var_interval[0]:.6g}, {self.var_interval[1]:.6g}]"
        text = (
            f"ES_{self.alpha:g}  = {self.es:.8g}  +/- {self.es_bound:.2e}\n"
            f"VaR_{self.alpha:g} = {self.var:.8g}  {v}\n"
            f"order N = {self.order}, E|X - X_N|^2 = {self.mean_square_tail:.3e} ({self.tail_source}), {self.side} tail"
        )
        if self.tail_source == "closed form" and self.var_bound is None:
            text += f"\nno local VaR bound: {self.var_status}"
        return text


def terminal_variance(H: float, t: float) -> float:
    """Variance t^(2H) of fractional Brownian motion, or of the Riemann-Liouville process of rough Bergomi, at time t."""
    if not 0 < H < 1:
        raise ValueError("the Hurst index must lie in (0, 1)")
    if not (math.isfinite(t) and t > 0):
        raise ValueError("the horizon must be positive")
    return t ** (2 * H)


def grid_variance(g, n: int, T: float, H: float, midpoint: bool = False) -> float:
    """Variance of sum_i g(s_i) (B^H_(i+1) - B^H_i) on n equal steps of [0, T], for fractional Brownian motion B^H.

    The covariance of the increments depends on the lag only, so the variance is the sum over lags of that covariance times
    the autocorrelation of the weights, which one FFT gives.  With ``midpoint=True`` the error against the Wiener integral of
    a smooth g is O(n^-(1+2H)) for H < 1/2 without endpoint conditions (Remark 4 of the paper).
    """
    step = T / n
    weights = np.broadcast_to(np.asarray(g((np.arange(n) + 0.5 * midpoint) * step), float), (n,))
    lags = np.arange(n + 1, dtype=float) ** (2 * H) * step ** (2 * H)
    covariance = np.concatenate([[lags[1]], (lags[2:] - 2 * lags[1:-1] + lags[:-2]) / 2])
    autocorrelation = np.fft.irfft(np.abs(np.fft.rfft(weights, 2 * n)) ** 2, 2 * n)[:n]
    return float(2 * covariance @ autocorrelation - covariance[0] * autocorrelation[0])


def certify(
    functional,
    *,
    variance: float | None = None,
    H: float | None = None,
    t: float | None = None,
    alpha: float = 0.975,
    eps: float = 1e-6,
    side: str = "lower",
    max_order: int = 120,
    extra_orders: int = 12,
) -> RiskCertificate:
    """Expected shortfall and value-at-risk of X = F(Z) from the shortest expansion whose ES bound is at most ``eps``.

    ``functional`` is a ``WickTilted`` object or any function that maps an array of values of Z to values of X.  The
    order is fixed before any risk computation (Algorithm 1 of the paper).

    * ``WickTilted``: the mean-square error is exact.  The local VaR bound is issued when the density test passes;
      otherwise up to ``extra_orders`` more orders are tried.
    * any other function: coefficients and mean-square error come from quadrature, and VaR gets the density-free interval.

    Give either ``variance`` or both ``H`` and ``t``.  ``eps`` is in the units of X.
    """
    if (variance is None) == (H is None or t is None):
        raise ValueError("give either variance, or both H and t")
    lam = terminal_variance(H, t) if variance is None else float(variance)
    if not (math.isfinite(lam) and lam > 0):
        raise ValueError("the variance must be positive")
    if not eps > 0:
        raise ValueError("eps must be positive")
    if not 1 <= max_order <= MAX_ORDER:
        raise ValueError(f"max_order must lie between 1 and {MAX_ORDER}")
    check(0.0, alpha)
    p = _level(alpha, side)
    inputs = {"functional": {}, "H": H, "t": t, "variance": variance, "eps": eps}
    if not isinstance(functional, WickTilted):
        if not callable(functional):
            raise TypeError("the functional must be a WickTilted object or a function of Z")
        expansion = Projection(functional, lam, max_order)
        N = _first_order(lambda n: expansion.tail(n, warn=False), alpha, eps, max_order)
        inputs["functional"] = {"type": "function", "name": getattr(functional, "__name__", type(functional).__name__)}
        law, R = HermiteSeriesLaw(expansion.coefficients(N), lam), expansion.tail(N)
        status = "density-free interval: no closed law for this functional"
        return _build(law, R, "quadrature", N, law.quantile(p), p, alpha, side, None, status, inputs)
    first = _first_order(lambda n: functional.tail(n, lam), alpha, eps, max_order)
    exact = functional.law(lam)
    chosen = None
    for N in range(first, min(first + extra_orders, max_order) + 1):
        R, law = functional.tail(N, lam), HermiteSeriesLaw(functional.coefficients(N), lam)
        x = law.quantile(p)
        bound, status = _local_bound(exact, x, R)
        if chosen is None or bound is not None:
            chosen = (N, R, law, x, bound, status)
        if bound is not None or status == "python-flint is not installed":
            break
    N, R, law, x, bound, status = chosen
    inputs["functional"] = {"type": "WickTilted", **asdict(functional)}
    return _build(law, R, "closed form", N, x, p, alpha, side, bound, status, inputs)


def certify_series(
    coefficients,
    variance: float = 1.0,
    tail: float | None = None,
    *,
    second_moment: float | None = None,
    basis: str = "wick",
    alpha: float = 0.975,
    side: str = "lower",
) -> RiskCertificate:
    """Bounds for a one-variable chaos expansion computed elsewhere.

    ``basis="wick"``: X_N = sum_k c_k lam^(k/2) He_k(Z / sqrt(lam)), with lam the variance of Z; with variance 1 these are
    plain Hermite coefficients.  ``basis="orthonormal"``: coefficients of He_k / sqrt(k!) in a standard normal variable,
    as returned by most polynomial chaos codes.

    Give ``tail``, which is E|X - X_N|^2 or an upper bound of it, or ``second_moment`` = E[X^2] if the coefficients are
    exact projections.  The result is only as good as this number.
    """
    if (tail is None) == (second_moment is None):
        raise ValueError("give either tail or second_moment")
    if basis not in ("wick", "orthonormal"):
        raise ValueError("basis must be 'wick' or 'orthonormal'")
    c = np.atleast_1d(np.asarray(coefficients, float))
    if basis == "orthonormal":
        c = wick_from_orthonormal(c, variance)
    law = HermiteSeriesLaw(c, variance)
    if tail is None:
        energy = sum(math.factorial(k) * float(v) ** 2 * variance**k for k, v in enumerate(c))
        if not second_moment >= energy * (1 - 1e-10):
            raise ValueError("the second moment is smaller than that of the series")
        tail = max(second_moment - energy, 1e-13 * second_moment)
    check(tail, alpha)
    p = _level(alpha, side)
    inputs = {"coefficients": [float(v) for v in np.atleast_1d(coefficients)], "basis": basis, "variance": float(variance), "tail": float(tail)}
    status = "density-free interval: the density of X is not known"
    return _build(law, float(tail), "user", len(c) - 1, law.quantile(p), p, alpha, side, None, status, inputs)


def _first_order(tail, alpha: float, eps: float, max_order: int) -> int:
    for n in range(1, max_order + 1):
        R = tail(n)
        if R == 0:
            raise ValueError("E|X - X_N|^2 is zero in double precision: X is constant, or its units are too large")
        if es_bound(R, alpha) <= eps:
            return n
    raise ValueError(f"the tolerance {eps:g} needs more than max_order = {max_order} terms")


def _level(alpha: float, side: str) -> float:
    if side not in ("lower", "upper"):
        raise ValueError("side must be 'lower' or 'upper'")
    return 1.0 - alpha if side == "lower" else alpha


def _local_bound(exact, x: float, R: float) -> tuple[float | None, str]:
    """The rule of Section 3.6: test the density within twice the bound that its value at x suggests."""
    density = exact.pdf(x)
    if not 0 < density < math.inf:
        return None, "the density of X vanishes at the truncated quantile"
    radius = 2 * var_bound(R, density)
    floor, reason = density_floor(exact, x, radius)
    if floor == 0:
        return None, reason
    bound = var_bound(R, floor)
    return (bound, "local bound issued") if bound < radius else (None, "the local bound exceeds the tested radius")


def _versions() -> dict:
    from . import __version__

    return {"chaoscert": __version__, "numpy": np.__version__, "scipy": scipy.__version__, "python": platform.python_version()}


def _build(law, R, source, N, x, p, alpha, side, bound, status, inputs) -> RiskCertificate:
    mean = law.lower_mean(p, x) if side == "lower" else law.upper_mean(1.0 - p, x)
    return RiskCertificate(
        alpha, side, law.lam, N, R, source, mean, es_bound(R, alpha), x, bound, var_interval(law, R, p), status, inputs, _versions()
    )
