"""Command line: ``chaoscert --A 0.055225 --sigma 1.9 --q 0.25 --H 0.1 --t 0.5``."""

from __future__ import annotations

import argparse
import sys

from . import WickTilted, __version__, certify, cite


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--cite"]:
        print(cite())
        return 0
    p = argparse.ArgumentParser(prog="chaoscert", description="ES and VaR of A exp(sigma Z) <> (1 + q Z) with error bounds.", epilog="chaoscert --cite prints the article to cite.")
    p.add_argument("--A", type=float, required=True, help="level, e.g. the forward variance xi0")
    p.add_argument("--sigma", type=float, required=True, help="volatility parameter, e.g. eta")
    p.add_argument("--q", type=float, default=0.0, help="weight of the sensitivity to sigma (default 0)")
    p.add_argument("--H", type=float, help="Hurst index")
    p.add_argument("--t", type=float, help="horizon")
    p.add_argument("--variance", type=float, help="variance of Z, instead of --H and --t")
    p.add_argument("--alpha", type=float, default=0.975)
    p.add_argument("--eps", type=float, default=1e-6, help="tolerance of the ES bound, in units of X")
    p.add_argument("--side", choices=("lower", "upper"), default="lower")
    p.add_argument("--json", action="store_true", help="print the full record")
    p.add_argument("--version", action="version", version=__version__)
    a = p.parse_args(argv)
    try:
        c = certify(WickTilted(a.A, a.sigma, a.q), variance=a.variance, H=a.H, t=a.t, alpha=a.alpha, eps=a.eps, side=a.side)
    except ValueError as e:
        print(f"chaoscert: {e}", file=sys.stderr)
        return 2
    print(c.to_json() if a.json else c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
