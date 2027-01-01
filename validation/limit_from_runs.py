"""How often does the limit of ``tail_from_runs`` hold?  Checked on functions whose E|X - X_N|^2 is known.

    python validation/limit_from_runs.py                   three minutes on one core; --part K/M does the K-th of M parts
    python validation/limit_from_runs.py --runs 300        with more validation runs
    python validation/limit_from_runs.py --spread 1.0001   what (nearly) plain standard normal points would give

The functions are exp(a.xi - |a|^2/2), whose error lies along one direction, and the mean of d independent lognormals, whose
error lies along the axes, with exact coefficients up to order N and |a| = 0.8.  For each case 1000 sets of validation runs,
100 in each unless --runs says otherwise, give 1000 limits at 99 % confidence.
"""

import argparse
import math

import numpy as np

from chaoscert import HermiteExpansion, tail_from_runs, total_degree, validation_spread

SIZE, SETS = 0.8, 1000
CASES = [(d, N, kind) for d in (1, 2, 5, 10, 20) for N in (1, 2, 3, 4, 5) for kind in ("direction", "axes") if d * N <= 60]


def case(d, N, kind):
    """The expansion, the function and its exact mean-square truncation error."""
    tail = sum(SIZE ** (2 * k) / math.factorial(k) for k in range(N + 1, N + 60))
    if kind == "direction":
        a = np.full(d, SIZE / math.sqrt(d))
        n = total_degree(d, N)
        c = [math.prod(v**k / math.sqrt(math.factorial(k)) for v, k in zip(a, row)) for row in n]
        return HermiteExpansion(n, c), (lambda x: np.exp(x @ a - SIZE**2 / 2)), tail
    n = [[0] * d] + [[k * (i == j) for i in range(d)] for j in range(d) for k in range(1, N + 1)]
    c = [1.0] + [SIZE**k / math.sqrt(math.factorial(k)) / d for _ in range(d) for k in range(1, N + 1)]
    return HermiteExpansion(n, c), (lambda x: np.exp(SIZE * x - SIZE**2 / 2).mean(axis=1)), tail / d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", default="0/1")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--spread", type=float, help="instead of the value of validation_spread")
    options = parser.parse_args()
    k, m = map(int, options.part.split("/"))
    print("inputs  order  error along  spread  limit holds  median of sqrt(limit / true value)")
    for d, N, kind in CASES[k::m]:
        x, function, tail = case(d, N, kind)
        spread, rng = options.spread or validation_spread(d, N), np.random.default_rng([d, N])
        sets = (spread * rng.standard_normal((options.runs, d)) for _ in range(SETS))
        limits = np.array([tail_from_runs(x, points, function(points), spread) for points in sets])
        print(f"{d:6d}  {N:5d}  {kind:11s}  {spread:6.2f}  {np.mean(limits >= tail):11.1%}  {np.median(np.sqrt(limits / tail)):6.2f}")


if __name__ == "__main__":
    main()
