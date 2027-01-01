"""Bounds on the change of ES and VaR when X is replaced by its truncation X_N.

Every function takes the mean-square truncation error R = E|X - X_N|^2 (or an upper bound of it).
The statements concern the exact risk values of X and X_N; rounding is not included.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

from scipy.optimize import minimize_scalar

from .laws import HermiteSeriesLaw, TiltedLaw


def check(R: float, alpha: float) -> None:
    if not (math.isfinite(R) and R >= 0):
        raise ValueError("the mean-square tail must be finite and nonnegative")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")


def es_bound(R: float, alpha: float) -> float:
    """sqrt(R / (1 - alpha)), Theorem 2 of the paper (Ernst, Pichler and Sprungk 2022, Thm. 4.13)."""
    check(R, alpha)
    return math.sqrt(R / (1 - alpha))


def var_bound(R: float, density_floor: float) -> float:
    """3 (R / (4 m))^(1/3), Proposition 2 of the paper.

    Valid if the density of X is at least m everywhere within this distance of the quantile of X_N.
    """
    if density_floor <= 0:
        raise ValueError("the density floor must be positive")
    return 3 * (R / (4 * density_floor)) ** (1 / 3)


def var_interval(law: HermiteSeriesLaw, R: float, p: float) -> tuple[float, float]:
    """Density-free interval for the p-quantile of X from the law of X_N and R alone (Section 3.6 of the paper).

    For every u in (0, min(p, 1 - p)) the quantile of X lies between those of X_N at p - u and p + u, moved outwards by
    sqrt(R / u).  The width is minimised over log u; any u gives a valid interval, so the search needs no care.
    """
    if R == 0:
        return (law.quantile(p),) * 2
    room = min(p, 1 - p)

    def ends(log_u: float) -> tuple[float, float]:
        u = math.exp(log_u)
        shift = math.sqrt(R / u)
        return law.quantile(p - u) - shift, law.quantile(p + u) + shift

    def width(log_u: float) -> float:
        low, high = ends(log_u)
        return high - low

    search = minimize_scalar(width, bounds=(math.log(1e-14 * room), math.log(0.999 * room)), method="bounded", options={"xatol": 0.02})
    return ends(float(search.x))


def density_floor(law: TiltedLaw, centre: float, radius: float, bits: int = 128) -> tuple[float, str]:
    """Lower bound of the density of a ``TiltedLaw`` on [centre - radius, centre + radius], in ball arithmetic.

    In the variable v of ``TiltedLaw`` the density contributed by one side of the turning point is exp(l(v)) with
    l(v) = -(v + s^2)^2/(2 s^2) - v - log|1 + r + r v| + constant.  Its stationary points solve a quadratic equation, so its
    minimum over the interval is taken at an end point or at one of them.  End points come from the Lambert function.
    All of this is evaluated with Arb through python-flint.  The side with the larger density at the centre is used, and
    the density of X is at least that of one side.

    Returns the bound, or 0 and the reason.  It holds for the represented parameters and the given interval.
    """
    try:
        import flint
    except ImportError:
        return 0.0, "python-flint is not installed"
    sides = law.roots(centre)
    if not sides:
        return 0.0, "the centre lies outside the range of X"
    share = lambda v: -(v + law.s**2) * (v + law.s**2) / (2 * law.s**2) - v - math.log(max(abs(1 + law.r + law.r * v), 1e-300))
    side = max(sides, key=lambda name: share(sides[name]))
    with _precision(flint, bits + max(0, -math.frexp(law.r)[1])):  # v = W - 1/r cancels log2(1/r) bits
        ball = flint.arb
        sigma, r = ball(law.sigma), ball(law.q) / ball(law.sigma)
        s2 = sigma * sigma * ball(law.lam)
        C = ball(law.A) * (s2 / 2).exp()
        ends = []
        for x in (ball(centre) - ball(radius), ball(centre) + ball(radius)):
            if law.q == 0:
                if not x > 0:
                    return 0.0, "the interval leaves the range of X"
                v = (x / C).log()
            else:
                t = x / (C * r) * (1 / r).exp()
                if not t + ball(-1).exp() > 0 or (side == "left" and not t < 0):
                    return 0.0, "the interval reaches the turning point or leaves the range of X"
                v = t.lambertw(0 if side == "right" else -1) - 1 / r
            if not v.is_finite():
                return 0.0, "an end point could not be enclosed"
            ends.append(v)
        first, last = (ends[0], ends[1]) if ends[0] < ends[1] else (ends[1], ends[0])
        points = [*ends]
        for v in _stationary(ball, r, s2, law.q == 0):
            if v is None:
                return 0.0, "the stationary points could not be separated"
            if not (v < first or v > last):
                points.append(v)
        lowest = math.inf
        for v in points:
            slope = abs(1 + r + r * v)
            if not slope > 0:
                return 0.0, "the turning point lies in the interval"
            value = (-(v + s2) * (v + s2) / (2 * s2) - v).exp() / (slope * C * (2 * ball.pi() * s2).sqrt())
            if not value.is_finite():
                return 0.0, "the density could not be enclosed"
            lowest = min(lowest, math.nextafter(float(value.lower()), 0.0))
        return max(lowest, 0.0), "ok"


def _stationary(ball, r, s2, lognormal: bool) -> list:
    """Solutions of l'(v) = 0, that is r v^2 + (1 + r + 2 r s^2) v + s^2 (2 + 3 r) = 0; [None] if undecided."""
    if lognormal:
        return [-2 * s2]
    b, c = 1 + r + 2 * r * s2, s2 * (2 + 3 * r)
    square = b * b - 4 * r * c
    if square < 0:
        return []
    if not square > 0 or not (b > 0 or b < 0):
        return [None]
    half = -(b + square.sqrt()) / 2 if b > 0 else -(b - square.sqrt()) / 2
    return [half / r, c / half]


@contextmanager
def _precision(flint, bits: int):
    before, flint.ctx.prec = flint.ctx.prec, bits
    try:
        yield
    finally:
        flint.ctx.prec = before
