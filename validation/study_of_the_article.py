"""The 909 parameter sets of the study in CNSNS 166 (2027) 111045, recomputed with this package.

    python validation/study_of_the_article.py               all sets, some minutes on one core
    python validation/study_of_the_article.py --every 20    a sample of 46 sets
    python validation/study_of_the_article.py --stored DIR  compares also with the article's own results; DIR is the folder
                                                            evidence/results of its supplementary material

Errors of ES and VaR are measured against the exact law and compared with the bounds.
"""

import argparse
import csv
import itertools
import pathlib

from chaoscert import WickTilted, certify

LEVELS, TIMES = (0.95, 0.975, 0.99), (0.25, 0.5, 1.0)


def parameter_sets():
    """Calibrated rough Bergomi sets (45), then the robustness grid (864): (H, t, eta, alpha, q)."""
    for H, t in itertools.product((0.07, 0.08, 0.10), TIMES):
        yield from ((H, t, 1.9, alpha, 0.0) for alpha in LEVELS)
        yield from ((H, t, 1.9, 0.975, q) for q in (-0.3, 0.25))
    yield from itertools.product((0.08, 0.10, 0.15, 0.25, 0.45, 0.50), TIMES, (1.0, 1.5, 1.9, 2.5), LEVELS, (-0.3, -0.1, 0.0, 0.1))


def compute(H, t, eta, alpha, q):
    functional = WickTilted(0.235**2, eta, q)
    c = certify(functional, H=H, t=t, alpha=alpha, eps=1e-6)
    law = functional.law(c.variance)
    es, var = law.lower_mean(1 - alpha), law.quantile(1 - alpha)
    inside = (abs(c.es - es) <= c.es_bound, c.var_bound is not None and abs(c.var - var) <= c.var_bound, c.var_interval[0] <= var <= c.var_interval[1])
    return c.order, es, var, inside


def stored_results(folder):
    out = {}
    for name in ("census_45.csv", "grid_864.csv"):
        with open(pathlib.Path(folder) / name, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (name[:6], *(float(r[k]) for k in ("H", "t", "eta", "alpha", "q")))
                out[key] = (int(r["N_W2"]), float(r["ES_exact"]), float(r["VaR_exact"]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--every", type=int, default=1, help="use every n-th parameter set")
    parser.add_argument("--stored", help="folder with census_45.csv and grid_864.csv")
    options = parser.parse_args()
    sets = [("census" if i < 45 else "grid_8", *s) for i, s in enumerate(parameter_sets())][:: options.every]
    results = {s: compute(*s[1:]) for s in sets}
    counts = [sum(r[3][k] for r in results.values()) for k in range(3)]
    print(f"parameter sets                       {len(results)}")
    for text, n in zip(("ES inside its bound                 ", "VaR inside its local bound          ", "VaR inside the density-free interval"), counts):
        print(f"{text} {n}")
    ok = counts == [len(results)] * 3
    if options.stored:
        stored = stored_results(options.stored)
        extra = [r[0] - stored[s][0] for s, r in results.items()]
        largest = max(abs(r[i] / stored[s][i] - 1) for s, r in results.items() for i in (1, 2))
        print(f"same order as in the article         {extra.count(0)}")
        print(f"one more term, VaR test passed then  {extra.count(1)}")
        print(f"largest difference of exact values   {largest:.1e}")
        ok = ok and extra.count(0) + extra.count(1) == len(results) and largest < 1e-9
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
