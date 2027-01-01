"""Values printed in Tables 3 and 6 of CNSNS 166 (2027) 111045, to the printed digits."""

import math

import pytest

from chaoscert import HermiteSeriesLaw, WickTilted, certify, es_bound, terminal_variance

pytest.importorskip("flint")
XI0, ETA = 0.235**2, 1.9


def printed(value, text):
    """True if value rounds to the printed number, e.g. '4.9e-2'."""
    digits = len(text.split("e")[0].replace(".", "")) - 1
    return f"{value:.{digits}e}" == f"{float(text):.{digits}e}"


# order, R_N, ES error, ES bound, VaR error, VaR bound (None: not issued)
TABLE_3 = [
    (2, "2.1e-3", "9.8e-2", "2.9e-1", "4.4e-2", None),
    (4, "2.5e-6", "1.4e-3", "9.9e-3", "2.3e-3", "4.9e-2"),
    (6, "1.1e-9", "1.1e-5", "2.1e-4", "3.7e-5", "3.0e-3"),
    (8, "2.7e-13", "4.6e-7", "3.3e-6", "1.6e-7", "1.8e-4"),
]


@pytest.mark.parametrize("N,R,es_err,es_b,var_err,var_b", TABLE_3)
def test_worked_example(N, R, es_err, es_b, var_err, var_b):
    from chaoscert.certify import _local_bound

    f, lam = WickTilted(1.0, 0.35, 0.25), terminal_variance(0.10, 0.5)
    exact, law = f.law(lam), HermiteSeriesLaw(f.coefficients(N), lam)
    tail, x = f.tail(N, lam), law.quantile(0.025)
    assert printed(tail, R)
    assert printed(es_bound(tail, 0.975), es_b)
    assert printed(abs(law.lower_mean(0.025) - exact.lower_mean(0.025)), es_err)
    assert printed(abs(x - exact.quantile(0.025)), var_err)
    bound, _ = _local_bound(exact, x, tail)
    assert bound is None if var_b is None else printed(bound, var_b)


# q, alpha, order, exact ES, ES bound, exact VaR, VaR bound
TABLE_6 = [
    (0.0, 0.95, 22, "3.49e-4", "8.6e-7", "6.21e-4", "1.4e-5"),
    (0.0, 0.975, 23, "2.09e-4", "4.4e-7", "3.55e-4", "7.1e-6"),
    (0.0, 0.99, 23, "1.15e-4", "7.0e-7", "1.86e-4", "7.5e-6"),
    (0.25, 0.975, 24, "1.54e-5", "6.7e-7", "4.60e-5", "6.1e-6"),
    (-0.30, 0.975, 24, "4.15e-4", "4.6e-7", "7.27e-4", "9.0e-6"),
]


@pytest.mark.parametrize("q,alpha,N,es,es_b,var,var_b", TABLE_6)
def test_rough_bergomi_cell(q, alpha, N, es, es_b, var, var_b):
    f = WickTilted(XI0, ETA, q)
    c = certify(f, H=0.10, t=0.5, alpha=alpha, eps=1e-6)
    exact = f.law(c.variance)
    x, m = exact.quantile(1 - alpha), exact.lower_mean(1 - alpha)
    assert c.order == N
    assert printed(m, es) and printed(c.es_bound, es_b) and abs(c.es - m) <= c.es_bound
    assert printed(x, var) and printed(c.var_bound, var_b) and abs(c.var - x) <= c.var_bound


def test_order_is_raised_when_the_density_test_fails():
    """The one parameter point of the 864-cell study that needs one more order (Section 5, R3)."""
    c = certify(WickTilted(XI0, 2.5, 0.10), H=0.25, t=1.0, alpha=0.99, eps=1e-6)
    assert c.order == 36 and c.var_bound is not None
    exact = WickTilted(XI0, 2.5, 0.10).law(1.0)
    assert abs(c.var - exact.quantile(0.01)) <= c.var_bound
    assert math.isclose(exact.quantile(0.01), 3.7e-6, rel_tol=0.02)
