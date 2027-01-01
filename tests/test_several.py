"""Several inputs: checks against laws that are known without the package."""

import json
import math

import numpy as np
import pytest
from scipy.special import ndtr, ndtri
from scipy.stats import chi2

from chaoscert import (
    HermiteExpansion,
    HermiteSeriesLaw,
    WickTilted,
    certify_series,
    certify_surrogate,
    tail_from_runs,
    terminal_variance,
    total_degree,
    validation_spread,
)

SIDES = ("lower", "upper")


def lognormal(loadings, order):
    """exp(a.xi - |a|^2/2) in several inputs: coefficients, E|X - X_N|^2 and the law are all known."""
    a = np.asarray(loadings, float)
    n = total_degree(len(a), order)
    c = [np.prod([v**k / math.sqrt(math.factorial(k)) for v, k in zip(a, row)]) for row in n]
    s2 = float(a @ a)
    tail = sum(s2**k / math.factorial(k) for k in range(order + 1, order + 60))
    return HermiteExpansion(n, c), tail, math.sqrt(s2)


def lognormal_risk(s, p, side):
    z = ndtri(p)
    return (math.exp(s * z - s * s / 2), ndtr(z - s) / p) if side == "lower" else (math.exp(-s * z - s * s / 2), ndtr(s + z) / p)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("order", [2, 4, 8])
def test_lognormal_in_four_inputs(side, order):
    x, tail, s = lognormal([0.5, -0.3, 0.4, 0.2], order)
    for alpha in (0.9, 0.975):
        c = certify_surrogate(x, tail=tail, alpha=alpha, side=side)
        var, es = lognormal_risk(s, 1 - alpha, side)
        assert abs(c.es - es) <= c.es_bound
        assert c.var_interval[0] <= var <= c.var_interval[1]
        assert c.es_bound == c.es_truncation + c.es_sampling and c.order == order and c.dimension == 4


@pytest.mark.parametrize("side", SIDES)
def test_sum_of_squares(side):
    """X = |xi|^2 in three inputs is an expansion of order two, so only the sampling error is left."""
    n = [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]]
    c = certify_surrogate(HermiteExpansion(n, [3.0] + [math.sqrt(2)] * 3), tail=0.0, alpha=0.95, side=side)
    q = chi2.ppf(0.05 if side == "lower" else 0.95, 3)
    es = 3 * (chi2.cdf(q, 5) if side == "lower" else chi2.sf(q, 5)) / 0.05
    assert c.es_truncation == 0 and abs(c.es - es) <= c.es_bound < 0.01 * es
    assert c.var_interval[0] <= q <= c.var_interval[1]


def test_sampling_error_is_in_the_var_interval():
    """With R = 0 the interval has to cover the quantile at the stated confidence by itself: 400 independent samples."""
    x, q, es = (lambda p: p.sum(axis=1)), math.sqrt(2) * ndtri(0.1), -math.sqrt(2) * math.exp(-(ndtri(0.1) ** 2) / 2) / math.sqrt(2 * math.pi) / 0.1
    hits = np.zeros(2)
    for seed in range(400):
        c = certify_surrogate(x, 2, tail=0.0, alpha=0.9, samples=20_000, seed=seed, confidence=0.95)
        hits += c.var_interval[0] <= q <= c.var_interval[1], abs(c.es - es) <= c.es_bound
        assert c.var_interval[0] < c.var < c.var_interval[1]
    assert hits[0] >= 0.95 * 400 - 13 and hits[1] >= 0.95 * 400 - 13  # three standard deviations


def test_sampling_widens_the_exact_interval_by_the_expected_amount():
    """One input: the interval from samples exceeds the one from the exact law of X_N by 2 z sqrt(p (1 - p) / n) / density."""
    f, lam = WickTilted(1.0, 0.8), 0.7
    order = 7
    c, tail = f.coefficients(order), f.tail(order, lam)
    exact = certify_series(c, lam, tail, alpha=0.95)
    a = [v * math.sqrt(math.factorial(k)) * lam ** (k / 2) for k, v in enumerate(c)]
    x = HermiteExpansion([[k] for k in range(order + 1)], a)
    full = exact.var_interval[1] - exact.var_interval[0]
    density = HermiteSeriesLaw(c, lam).pdf(exact.var)
    for samples in (30_000, 300_000, 3_000_000):
        s = certify_surrogate(x, tail=tail, alpha=0.95, samples=samples)
        assert abs(s.es - exact.es) <= s.es_sampling and math.isclose(s.es_truncation, exact.es_bound)
        excess = s.var_interval[1] - s.var_interval[0] - full
        assert math.isclose(excess, 2 * ndtri(0.995) * math.sqrt(0.05 * 0.95 / samples) / density, rel_tol=0.25)


def test_fit_and_validation_runs():
    rng = np.random.default_rng(3)
    L = np.linalg.cholesky([[1.0, 0.6, 0.2], [0.6, 1.0, -0.3], [0.2, -0.3, 1.0]])
    weights = np.array([0.5, 0.3, 0.2])
    model = lambda xi: np.exp(0.4 * xi @ L.T - 0.08) @ weights  # a basket of correlated lognormals
    spread = validation_spread(3, 3)
    train, many = (rng.standard_normal((m, 3)) for m in (120, 2_000_000))
    check = spread * rng.standard_normal((100, 3))
    x = HermiteExpansion.fit(train, model(train), 3)
    c = certify_surrogate(x, runs=(check, model(check), spread), alpha=0.95, side="upper")
    y = np.sort(model(many))[-100_000:]
    error = math.sqrt((y.var() + 0.95 * (y[0] - y.mean()) ** 2) / 100_000)
    assert abs(c.es - y.mean()) <= c.es_bound + 4 * error
    assert c.var_interval[0] <= y[0] <= c.var_interval[1]
    assert c.mean_square_tail == tail_from_runs(x, check, model(check), spread) and "100 validation runs" in c.tail_source
    assert c.mean_square_tail > np.mean((x(many) - model(many)) ** 2)


def test_limit_from_runs_holds_as_often_as_stated():
    """E|X - X_N|^2 is known for the lognormal, whose error lies along one direction: 1000 sets of 100 validation runs."""
    x, tail, s = lognormal([0.5, -0.3, 0.4, 0.2], 3)
    spread = validation_spread(4, 3)
    points = spread * np.random.default_rng(11).standard_normal((1000, 100, 4))
    limits = [tail_from_runs(x, p, np.exp(p @ [0.5, -0.3, 0.4, 0.2] - s * s / 2), spread) for p in points]
    assert np.mean(np.array(limits) >= tail) >= 0.98
    assert tail < np.median(limits) < 6 * tail


def test_spread_reaches_the_error():
    """Under the weight of a term of order n the mean of |xi|^2 is d + 2 n, the reason behind ``validation_spread``."""
    nodes, w = np.polynomial.hermite_e.hermegauss(12)
    grid = np.stack([g.ravel() for g in np.meshgrid(nodes, nodes)], axis=1)
    weight = np.outer(w, w).ravel() / (2 * math.pi)
    for n in range(6):
        rows = [[k, n - k] for k in range(n + 1)]
        square = HermiteExpansion(rows, np.arange(1.0, n + 2))(grid) ** 2
        assert math.isclose(np.sum(weight * square * np.sum(grid**2, axis=1)) / np.sum(weight * square), 2 + 2 * n, rel_tol=1e-10)
    assert math.isclose(validation_spread(5, 4), 2.0)


def test_spread_has_to_match_the_points():
    x, _, s = lognormal([0.5, 0.2], 3)
    p = np.random.default_rng(1).standard_normal((100, 2))
    with pytest.warns(RuntimeWarning, match="do not look like"):
        tail_from_runs(x, p, np.exp(p @ [0.5, 0.2] - s * s / 2), spread=2.0)


def test_rows_in_any_order_and_repeated():
    rng = np.random.default_rng(12)
    n = rng.integers(0, 4, (40, 3))
    a, p = rng.standard_normal(40), rng.standard_normal((20_000, 3))
    he = lambda k, z: [np.ones_like(z), z, (z * z - 1) / math.sqrt(2), (z**3 - 3 * z) / math.sqrt(6)][k]
    direct = sum(c * he(i, p[:, 0]) * he(j, p[:, 1]) * he(k, p[:, 2]) for c, (i, j, k) in zip(a, n))
    assert np.allclose(HermiteExpansion(n, a)(p), direct)


def test_fit_recovers_a_polynomial():
    rng = np.random.default_rng(8)
    n = total_degree(3, 4)
    x = HermiteExpansion(n, rng.standard_normal(len(n)))
    points = rng.standard_normal((90, 3))
    assert len(n) == math.comb(7, 3) and x.order == 4
    assert np.allclose(HermiteExpansion.fit(points, x(points), 4).coefficients, x.coefficients)


def test_normalisation():
    rng = np.random.default_rng(4)
    nodes, w = np.polynomial.hermite_e.hermegauss(12)
    grid = np.stack([g.ravel() for g in np.meshgrid(nodes, nodes)], axis=1)
    weight = np.outer(w, w).ravel() / (2 * math.pi)
    n = total_degree(2, 5)
    for a in rng.standard_normal((5, len(n))):
        assert math.isclose(np.sum(weight * HermiteExpansion(n, a)(grid) ** 2), a @ a, rel_tol=1e-10)


def test_expansion_from_chaospy():
    chaospy = pytest.importorskip("chaospy")
    lam = terminal_variance(H=0.10, t=0.25)
    model = lambda p: np.exp(0.5 * math.sqrt(lam) * p[:, 0] + 0.3 * p[:, 1])
    inputs = chaospy.J(chaospy.Normal(0, 1), chaospy.Normal(0, 1))
    nodes, weights = chaospy.generate_quadrature(12, inputs, rule="gaussian")
    polynomial = chaospy.fit_quadrature(chaospy.generate_expansion(5, inputs, normed=True), nodes, weights, model(nodes.T))
    spread = validation_spread(2, 5)
    check = spread * np.random.default_rng(2).standard_normal((100, 2))
    c = certify_surrogate(lambda p: polynomial(*p.T), 2, runs=(check, model(check), spread), alpha=0.975)
    s = math.sqrt(0.25 * lam + 0.09)
    var, es = (math.exp(s * s / 2) * v for v in lognormal_risk(s, 0.025, "lower"))
    assert abs(c.es - es) <= c.es_bound < 0.05 * es and c.var_interval[0] <= var <= c.var_interval[1]


def test_record_can_be_repeated():
    x, tail, _ = lognormal([0.5, 0.2], 3)
    a, b = (certify_surrogate(x, tail=tail, samples=50_000, seed=5) for _ in range(2))
    d = json.loads(a.to_json())
    assert a == b and d["seed"] == 5 and d["samples"] == 50_000 and d["inputs"]["indices"][0] == [0, 0]
    again = HermiteExpansion(d["inputs"]["indices"], d["inputs"]["coefficients"])
    assert certify_surrogate(again, tail=d["inputs"]["tail"], samples=d["samples"], seed=d["seed"]).es == a.es
    assert "sampling" in str(a) and "2 inputs" in str(a)


PLANE = HermiteExpansion([[1, 0], [0, 1]], [1.0, 2.0])
POINTS = np.random.default_rng(0).standard_normal((40, 2))


@pytest.mark.filterwarnings("ignore:the points do not look like:RuntimeWarning")
@pytest.mark.parametrize(
    "call",
    [
        lambda: certify_surrogate(PLANE),
        lambda: certify_surrogate(PLANE, tail=0.1, runs=(POINTS, PLANE(POINTS), 2.0)),
        lambda: certify_surrogate(PLANE, tail=-0.1),
        lambda: certify_surrogate(PLANE, tail=math.nan),
        lambda: certify_surrogate(PLANE, tail=0.1, alpha=1.0),
        lambda: certify_surrogate(PLANE, tail=0.1, side="left"),
        lambda: certify_surrogate(PLANE, tail=0.1, confidence=1.0),
        lambda: certify_surrogate(PLANE, tail=0.1, samples=10_000),
        lambda: certify_surrogate(PLANE, 3, tail=0.1),
        lambda: certify_surrogate(lambda x: x[:, 0], tail=0.1),
        lambda: certify_surrogate(lambda x: x, 2, tail=0.1),
        lambda: certify_surrogate(lambda x: 0 * x[:, 0], 2, tail=0.1),
        lambda: certify_surrogate("X", 2, tail=0.1),
        lambda: certify_surrogate(PLANE, runs=(POINTS[:20], PLANE(POINTS[:20]), 2.0)),
        lambda: certify_surrogate(PLANE, runs=(POINTS, PLANE(POINTS)[:-1], 2.0)),
        lambda: certify_surrogate(PLANE, runs=(POINTS, PLANE(POINTS))),
        lambda: certify_surrogate(PLANE, runs=(POINTS, PLANE(POINTS), 1.0)),
        lambda: tail_from_runs(PLANE, POINTS, np.full(40, math.nan), 2.0),
        lambda: validation_spread(0, 3),
        lambda: HermiteExpansion([[1, 0]], [1.0, 2.0]),
        lambda: HermiteExpansion([[1, -1]], [1.0]),
        lambda: HermiteExpansion([[0.5, 1]], [1.0]),
        lambda: HermiteExpansion([[1, 0]], [math.inf]),
        lambda: HermiteExpansion.fit(POINTS[:5], np.ones(5), 2),
        lambda: HermiteExpansion.fit(np.ones((40, 2)), np.ones(40), 2),
        lambda: total_degree(0, 2),
    ],
)
def test_bad_input_is_refused(call):
    with pytest.raises((ValueError, TypeError)):
        call()
