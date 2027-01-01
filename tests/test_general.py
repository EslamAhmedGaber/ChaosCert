"""Checks against references that do not use the truncated expansion."""

import json
import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr, ndtri

import chaoscert
from chaoscert import (
    HermiteSeriesLaw,
    Projection,
    WickTilted,
    certify,
    certify_series,
    density_floor,
    grid_variance,
    mean_square_error,
    project,
    terminal_variance,
)
from chaoscert.cli import main

XI0 = 0.235**2


def test_lognormal_reference_both_sides():
    pytest.importorskip("flint")
    A, s, lam = 2.0, 0.6, 0.8
    sd = math.sqrt(lam)
    for alpha in (0.9, 0.975, 0.99):
        z = ndtri(1 - alpha)
        low = certify(WickTilted(A, s), variance=lam, alpha=alpha, eps=1e-7)
        assert abs(low.var - A * math.exp(s * sd * z - s * s * lam / 2)) <= low.var_bound
        assert abs(low.es - A * ndtr(z - s * sd) / (1 - alpha)) <= low.es_bound <= 1e-7
        up = certify(WickTilted(A, s), variance=lam, alpha=alpha, eps=1e-7, side="upper")
        assert abs(up.var - A * math.exp(-s * sd * z - s * s * lam / 2)) <= up.var_bound
        assert abs(up.es - A * ndtr(s * sd + z) / (1 - alpha)) <= up.es_bound


def test_containment_for_random_parameters():
    pytest.importorskip("flint")
    rng = np.random.default_rng(20270101)
    issued = 0
    for _ in range(40):
        f = WickTilted(rng.uniform(0.02, 3), rng.uniform(0.2, 2.2), rng.choice([0.0, rng.uniform(-0.6, 0.6)]))
        lam, alpha, side = rng.uniform(0.3, 1.5), rng.uniform(0.9, 0.995), str(rng.choice(["lower", "upper"]))
        c = certify(f, variance=lam, alpha=alpha, eps=1e-5 * f.A, side=side)
        law, p = f.law(lam), 1 - alpha
        var = law.quantile(p if side == "lower" else alpha)
        es = law.lower_mean(p) if side == "lower" else law.upper_mean(p)
        assert abs(c.es - es) <= c.es_bound * (1 + 1e-6)
        assert c.var_interval[0] <= var <= c.var_interval[1]
        if c.var_bound is not None:
            issued += 1
            assert abs(c.var - var) <= c.var_bound
    assert issued >= 35


def test_projection_recovers_the_closed_form():
    f, lam = WickTilted(1.0, 0.7, -0.3), 0.9
    c, _ = project(f.law(lam), lam, order=9)
    assert np.allclose(c, f.coefficients(9), rtol=1e-9, atol=1e-13)
    p = Projection(f.law(lam), lam, 40)
    for n in (5, 10, 15):
        assert math.isclose(p.tail(n), f.tail(n, lam), rel_tol=1e-6)
    assert f.tail(40, lam) < 1e-40 and p.tail(40) >= 1e-27 * f.second_moment(lam) * 0.999  # rounding level


def test_function_and_closed_form_give_the_same_certificate():
    f = WickTilted(XI0, 1.9, 0.25)
    lam = terminal_variance(0.10, 0.5)
    a, b = certify(f, H=0.10, t=0.5), certify(f.law(lam), H=0.10, t=0.5)
    assert a.order == b.order and b.tail_source == "quadrature" and b.var_bound is None
    assert math.isclose(a.es, b.es, rel_tol=1e-8) and math.isclose(a.es_bound, b.es_bound, rel_tol=1e-6)
    assert np.allclose(a.var_interval, b.var_interval, rtol=1e-7)


LAM = terminal_variance(0.10, 0.25)


def mixture(z):
    """Two loadings on one driver; monotone in z, so quantiles and tail means have references."""
    wick = lambda s: np.exp(s * z - 0.5 * s * s * LAM)
    return 0.04 * (0.6 * wick(1.9) + 0.4 * wick(0.5))


def reference(F, lam, p):
    sd = math.sqrt(lam)
    density = lambda x: float(F(sd * x)) * math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    return float(F(sd * ndtri(p))), quad(density, -12, ndtri(p), epsabs=1e-16)[0] / p


@pytest.mark.parametrize("F,lam,eps", [(mixture, LAM, 1e-6), (lambda z: 1 / (1 + np.exp(-z)), 1.0, 1e-3), (np.tanh, 0.3, 1e-4)])
def test_functions_without_a_closed_law(F, lam, eps):
    c = certify(F, variance=lam, alpha=0.975, eps=eps)
    var, es = reference(F, lam, 0.025)
    assert abs(c.es - es) <= c.es_bound <= eps
    assert c.var_interval[0] <= var <= c.var_interval[1]


def test_against_monte_carlo():
    lam, n, p = LAM, 2_000_000, 0.025
    c = certify(mixture, variance=lam, alpha=1 - p, eps=1e-6)
    x = np.sort(mixture(math.sqrt(lam) * np.random.default_rng(7).standard_normal(n)))
    tail = x[: int(n * p)]
    error = math.sqrt((tail.var() + (1 - p) * (tail[-1] - tail.mean()) ** 2) / (n * p))
    assert abs(tail.mean() - c.es) < 5 * error
    k = 5 * math.sqrt(n * p * (1 - p))
    assert x[int(n * p - k)] < c.var < x[int(n * p + k)]


def test_kink_raises_a_warning():
    with pytest.warns(RuntimeWarning, match="do not rely"):
        certify(lambda z: np.maximum(z - 0.4, 0.0), variance=1.0, alpha=0.9, eps=0.05, side="upper")


def test_other_basis_and_second_moment():
    f, lam = WickTilted(1.0, 0.5, 0.2), 0.8
    c, tail = f.coefficients(8), f.tail(8, lam)
    a = [v * math.sqrt(math.factorial(k)) * lam ** (k / 2) for k, v in enumerate(c)]
    one = certify_series(c, lam, tail)
    two = certify_series(a, tail=tail, basis="orthonormal")
    three = certify_series(c, lam, second_moment=f.second_moment(lam))
    assert math.isclose(one.es, two.es, rel_tol=1e-12) and math.isclose(one.var, two.var, rel_tol=1e-12)
    assert math.isclose(three.mean_square_tail, tail, rel_tol=1e-4)
    assert math.isclose(mean_square_error(f.law(lam), c, lam), tail, rel_tol=1e-6)
    assert one.tail_source == "user" and one.var_bound is None


def test_expansion_from_chaospy():
    chaospy = pytest.importorskip("chaospy")
    lam = LAM
    model = lambda x: mixture(math.sqrt(lam) * x)
    normal = chaospy.Normal(0, 1)
    nodes, weights = chaospy.generate_quadrature(60, normal, rule="gaussian")
    basis = chaospy.generate_expansion(16, normal, normed=True)
    _, a = chaospy.fit_quadrature(basis, nodes, weights, model(nodes[0]), retall=1)
    c = certify_series(a, tail=mean_square_error(model, a, basis="orthonormal"), basis="orthonormal")
    var, es = reference(mixture, lam, 0.025)
    assert abs(c.es - es) <= c.es_bound < 1e-4 and c.var_interval[0] <= var <= c.var_interval[1]


def test_law_of_a_quadratic():
    """X = Z^2 - 1 (c_2 = 1): cdf(x) = P(|Z| <= sqrt(1 + x))."""
    law = HermiteSeriesLaw([0.0, 0.0, 1.0], 1.0)
    for x in (-0.9, 0.0, 2.5):
        assert math.isclose(law.cdf(x), 2 * ndtr(math.sqrt(1 + x)) - 1, rel_tol=1e-12)
    assert law.cdf(-1.1) == 0.0
    assert math.isclose(law.quantile(0.95), ndtri(0.975) ** 2 - 1, rel_tol=1e-10)
    assert math.isclose(0.3 * law.lower_mean(0.3) + 0.7 * law.upper_mean(0.7), 0.0, abs_tol=1e-12)


def test_grid_variance_orders():
    H = 0.10
    g = lambda s: np.sin(math.pi * s)
    fine = grid_variance(g, 2**18, 1.0, H, midpoint=True)
    assert math.isclose(fine, 0.27497, abs_tol=5e-6)  # Q_H(sin(pi s)) printed in Section 5, R7
    e = [abs(grid_variance(g, n, 1.0, H) - fine) for n in (128, 256)]
    assert 1.1 < math.log2(e[0] / e[1]) < 1.3
    assert math.isclose(grid_variance(lambda s: np.ones_like(s), 64, 0.5, H), 0.5 ** (2 * H), rel_tol=1e-12)


def test_without_interval_arithmetic(monkeypatch):
    import builtins

    real = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", lambda name, *a, **k: (_ for _ in ()).throw(ImportError) if name == "flint" else real(name, *a, **k))
    c = certify(WickTilted(1.0, 0.35, 0.25), H=0.1, t=0.5)
    assert c.var_bound is None and "python-flint" in c.var_status and "no local VaR bound" in str(c)
    assert c.var_interval[0] < c.var < c.var_interval[1]


@pytest.mark.parametrize(
    "call",
    [
        lambda: WickTilted(-1.0, 0.3),
        lambda: WickTilted(1.0, math.nan),
        lambda: certify(WickTilted(1.0, 0.3), H=1.2, t=1.0),
        lambda: certify(WickTilted(1.0, 0.3), H=0.1),
        lambda: certify(WickTilted(1.0, 0.3), variance=1.0, H=0.1, t=1.0),
        lambda: certify(WickTilted(1.0, 0.3), variance=1.0, alpha=1.0),
        lambda: certify(WickTilted(1.0, 0.3), variance=1.0, eps=0.0),
        lambda: certify(WickTilted(1.0, 0.3), variance=1.0, side="left"),
        lambda: certify(WickTilted(1.0, 3.0), variance=4.0, max_order=5),
        lambda: certify(WickTilted(1.0, 3.0), variance=4.0, max_order=300),
        lambda: certify(WickTilted(1e-200, 1.0), variance=0.5, eps=1e-206),
        lambda: certify(WickTilted(1e200, 1.0), variance=0.5, eps=1e194),
        lambda: certify(lambda z: 0.0 * z, variance=1.0),
        lambda: certify_series([1.0, 0.5], 1.0, tail=-1e-9),
        lambda: certify_series([1.0], 1.0, tail=1e-9),
        lambda: certify_series([1.0, math.inf], 1.0, tail=1e-9),
        lambda: certify_series([1e-9] * 180, 1.0, tail=1e-9),
        lambda: certify_series([1e-9] * 180, 1.0, tail=1e-9, basis="orthonormal"),
        lambda: certify_series([1.0, 0.5], 1.0),
        lambda: certify_series([1.0, 0.5], 1.0, tail=1e-9, second_moment=1.25),
        lambda: certify_series([1.0, 0.5], 1.0, second_moment=1.0),
        lambda: certify_series([1.0, 0.5], 1.0, tail=1e-9, basis="legendre"),
        lambda: certify(np.log, variance=1.0),
        lambda: certify(lambda z: 1.0, variance=1.0),
        lambda: certify("v", variance=1.0),
    ],
)
@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_bad_input_is_refused(call):
    with pytest.raises((ValueError, TypeError)):
        call()


def test_command_line(capsys):
    assert main(["--A", "0.055225", "--sigma", "1.9", "--q", "0.25", "--H", "0.1", "--t", "0.5", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["order"] == 24 and d["versions"]["chaoscert"] == chaoscert.__version__ and "rounding" in d["scope"]
    assert main(["--A", "1", "--sigma", "0.3"]) == 2


def test_citation(capsys):
    assert main(["--cite"]) == 0
    out = capsys.readouterr().out
    assert "10.1016/j.cnsns.2026.111045" in out and out.strip() == chaoscert.cite()


@pytest.mark.parametrize("q", [1e-2, -1e-2, 2e-3, -2e-3, 1e-6, -1e-6, 1e-12, -1e-12, 1e-300, -1e-300])
def test_small_q_joins_the_lognormal_case(q):
    """The Lambert argument contains e^(sigma/q), which overflows early; the limit q -> 0 is the lognormal law."""
    pytest.importorskip("flint")
    lam, limit = 0.5, WickTilted(1.0, 1.9).law(0.5)
    law, close = WickTilted(1.0, 1.9, q).law(lam), {"rel_tol": 8 * abs(q) + 1e-12}
    for p in (0.01, 0.3, 0.99):
        assert math.isclose(law.quantile(p), limit.quantile(p), **close)
        assert math.isclose(law.cdf(law.quantile(p)), p, rel_tol=1e-9)
        assert math.isclose(law.pdf(limit.quantile(p)), limit.pdf(limit.quantile(p)), **close)
        assert math.isclose(law.lower_mean(p), limit.lower_mean(p), **close)
        assert math.isclose(law.upper_mean(p), limit.upper_mean(p), **close)
    assert law.cdf(0.0) < 1e-6 and law.pdf(0.0) < 1e-6
    c = certify(WickTilted(1.0, 1.9, q), variance=lam)
    assert c.var_bound is not None and abs(c.var - law.quantile(0.025)) <= c.var_bound


def test_exact_law_against_direct_quadrature():
    """Distribution, density and both tail means of the built-in class, from the function itself on a fine grid."""
    xi = np.linspace(-9, 9, 1_800_001)
    weight = np.exp(-xi * xi / 2) / math.sqrt(2 * math.pi) * (xi[1] - xi[0])
    for A, sigma, q, lam in [(1.0, 0.8, 0.4, 0.9), (0.05, 1.9, -0.3, 0.8), (2.0, 0.5, -1.5, 1.2), (1.0, 1.2, 3.0, 0.4), (1.0, 0.6, 0.0, 1.0)]:
        law = WickTilted(A, sigma, q).law(lam)
        x = law(math.sqrt(lam) * xi)
        h = 1e-5 * (law.quantile(0.6) - law.quantile(0.4))
        for p in (0.02, 0.5, 0.97):
            v = law.quantile(p)
            assert abs(np.sum(weight[x <= v]) - p) < 2e-5
            assert math.isclose(law.pdf(v), (law.cdf(v + h) - law.cdf(v - h)) / (2 * h), rel_tol=1e-3)
            assert math.isclose(law.lower_mean(p), np.sum((weight * x)[x <= v]) / p, abs_tol=2e-4 * (1 + abs(v)) / p)
            assert math.isclose(p * law.lower_mean(p) + (1 - p) * law.upper_mean(1 - p), A, rel_tol=1e-9)


def test_density_floor_is_a_floor():
    """Against the density on 400 points of the interval, for random laws of both signs of q."""
    pytest.importorskip("flint")
    rng, tight = np.random.default_rng(5), 0
    for _ in range(150):
        law = WickTilted(1.0, rng.uniform(0.2, 2.0), rng.uniform(-1.5, 1.5)).law(rng.uniform(0.2, 1.2))
        x = law.quantile(rng.uniform(0.005, 0.995))
        radius = rng.uniform(0.001, 0.2) * abs(x)
        floor, reason = density_floor(law, x, radius)
        lowest = min(law.pdf(v) for v in np.linspace(x - radius, x + radius, 400))
        assert floor <= lowest * (1 + 1e-9), (law.q, x, radius)
        assert (floor > 0) == (reason == "ok")
        tight += floor > 0.5 * lowest
    assert tight > 100
