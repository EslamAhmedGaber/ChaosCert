"""The plate of examples/05_heat_in_a_plate.py against brute force.

    python validation/several_inputs.py --repeat 200          the whole procedure with new runs each time: how often do the
                                                              reported ranges hold?  About ten minutes on one core
    python validation/several_inputs.py --reference 1200000   ES and VaR from direct runs of the model, a quarter of an hour

``--part K/M`` does the K-th of M parts (K from 0), so that M processes can share the work; ``--save FILE`` keeps the values.
"""

import argparse
import importlib.util
import math
import pathlib

import numpy as np

from chaoscert import HermiteExpansion, certify_surrogate, validation_spread

ALPHA, ORDERS, FITTED, CHECKED = 0.975, (2, 3, 4), 300, 100
ES, VAR = 2.6553, 2.2505  # from 1.2 million direct runs in eight parts; standard errors 0.0033 and 0.0024

path = pathlib.Path(__file__).parents[1] / "examples" / "05_heat_in_a_plate.py"
spec = importlib.util.spec_from_file_location("plate", path)
plate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plate)


def direct(values):
    """ES and VaR of the upper tail from direct runs, each with its standard error."""
    y, p = np.sort(values)[::-1], 1 - ALPHA
    tail = y[: round(len(y) * p)]
    es, var = tail.mean(), tail[-1]
    k = round(math.sqrt(len(y) * p * (1 - p)))
    return es, math.sqrt((tail.var() + (1 - p) * (es - var) ** 2) / len(tail)), var, (y[len(tail) - k] - y[len(tail) + k]) / 2


def once(seed):
    """New runs of the model; for each order ES, its bound, the VaR interval, the limit of E|X - X_N|^2 and its true value."""
    rng = np.random.default_rng([2027, seed])
    spread = validation_spread(plate.INPUTS, max(ORDERS))
    points, check, other = (s * rng.standard_normal((m, plate.INPUTS)) for s, m in ((1, FITTED), (spread, CHECKED), (spread, 1000)))
    values, check_values, other_values = map(plate.model, (points, check, other))
    weight = spread**plate.INPUTS * np.exp(-np.sum(other**2, axis=1) * (1 - spread**-2) / 2)
    for order in ORDERS:
        x = HermiteExpansion.fit(points, values, order)
        c = certify_surrogate(x, runs=(check, check_values, spread), alpha=ALPHA, side="upper", seed=seed)
        yield order, c.es, c.es_bound, *c.var_interval, c.mean_square_tail, np.mean(weight * (x(other) - other_values) ** 2)


def summary(rows):
    """Counts for each order; True if ES and VaR lie in their ranges in at least 97 % of the repetitions."""
    print("order  repetitions  ES in range  VaR in range  limit holds  half-width of the ES range, median")
    good = True
    for order in ORDERS:
        _, es, bound, low, high, limit, true = rows[rows[:, 0] == order].T
        inside = np.mean(np.abs(es - ES) <= bound), np.mean((low <= VAR) & (VAR <= high))
        good = good and min(inside) >= 0.97
        print(f"{order:5d}  {len(es):11d}  {inside[0]:11.1%}  {inside[1]:12.1%}  {np.mean(limit >= true):11.1%}  {np.median(bound):.4f} ({np.median(bound) / ES:.1%} of ES)")
    return good


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=int, metavar="RUNS")
    parser.add_argument("--repeat", type=int, metavar="TIMES")
    parser.add_argument("--part", default="0/1")
    parser.add_argument("--save")
    options = parser.parse_args()
    k, m = map(int, options.part.split("/"))
    good = True
    if options.reference:
        out = plate.model(np.random.default_rng([1, k]).standard_normal((options.reference // m, plate.INPUTS)))
        print("ES {:.4f} (standard error {:.4f}), VaR {:.4f} ({:.4f})".format(*direct(out)))
        small = np.array([direct(part)[0] for part in out[: len(out) // 400 * 400].reshape(-1, 400)])
        print(f"ES from 400 direct runs: standard deviation {small.std():.3f} over {len(small)} sets")
    elif options.repeat:
        out = np.array([row for seed in range(k, options.repeat, m) for row in once(seed)])
        good = summary(out)
        print("PASS" if good else "FAIL")
    else:
        parser.error("choose --repeat or --reference")
    if options.save:
        np.save(options.save, out)
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
