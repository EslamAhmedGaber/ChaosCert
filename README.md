# ChaosCert

Expected shortfall (ES) and value-at-risk (VaR) of a quantity `X = F(Z)`, computed from its truncated Wiener-Hermite
chaos expansion, **with bounds on the error that the truncation causes**. `Z` is one Gaussian variable, for example
fractional Brownian motion or the Volterra process of rough Bergomi at one time, or a vector of Gaussian inputs of a
simulation that is too slow to run a million times.

```python
import numpy as np
from chaoscert import certify

print(certify(lambda z: 1 / (1 + np.exp(-z)), variance=1.0, alpha=0.95, eps=1e-4))
```

```
ES_0.95  = 0.11762558  +/- 9.22e-05
VaR_0.95 = 0.16182624  in [0.160269, 0.163382]
order N = 15, E|X - X_N|^2 = 4.251e-10 (quadrature), lower tail
```

## Install

Python 3.10 or later. From a clone: `pip install ".[interval]"`. The optional `python-flint` is needed only for the
local VaR bound of the built-in class; everything else works without it.

## Four ways in

| You have | Call |
|---|---|
| a function of `Z` and a tolerance | `certify(F, variance=..., alpha=..., eps=...)` |
| a rough volatility functional `A exp(sigma Z) <> (1 + q Z)` | `certify(WickTilted(A, sigma, q), H=..., t=..., alpha=..., eps=...)` |
| chaos coefficients from another program | `certify_series(coefficients, tail=..., basis="orthonormal", alpha=...)` |
| a model with several Gaussian inputs | `certify_surrogate(HermiteExpansion.fit(points, values, order), runs=(check, model(check), spread), alpha=...)` |

The same built-in class from the shell: `chaoscert --A 0.055225 --sigma 1.9 --q 0.25 --H 0.1 --t 0.5` (add `--json` for the
full record). `side="upper"` switches to the upper tail. `certify_surrogate` also takes any function of the inputs, such as a
chaospy polynomial or another surrogate.

| File | Shows |
|---|---|
| `examples/01_rough_bergomi.py` | spot variance and its sensitivity to the volatility of variance |
| `examples/02_any_function.py` | a volatility mixture without a closed law, at three tolerances |
| `examples/03_weighted_driver.py` | a Wiener integral as driver, and how fine its time grid must be |
| `examples/04_from_chaospy.py` | bounds for an expansion fitted by the library chaospy |
| `examples/05_heat_in_a_plate.py` | five inputs and a partial differential equation: ES within 1.5 % from 400 runs |

All calls are in `docs/calls.md`.

## What the bounds cover

They cover the truncation, not rounding, model error or calibration. With a function of your own, or your own tail, they are
as good as that tail. With several inputs the law of the expansion is sampled, and the sampling error is added to the ES
bound and to both ends of the VaR interval.
`docs/bounds.md` states each bound, what it needs, and when another tool is better.

## Tests

`pip install ".[test]" && pytest` runs 108 tests in about 35 s: values printed in Tables 3 and 6 of the article, references
that do not use the expansion, a Monte Carlo comparison, random parameter sets on both tails, and the refusal of bad input.
`python validation/study_of_the_article.py` recomputes all 909 parameter sets of the article; `validation/several_inputs.py` and
`validation/limit_from_runs.py` check the bounds for several inputs against brute force and against known errors.

## Cite

The method: E. Ahmed, M. A. El-Beltagy, S. M. Elnady, *Communications in Nonlinear Science and Numerical Simulation* 166
(March 2027) 111045, [doi:10.1016/j.cnsns.2026.111045](https://doi.org/10.1016/j.cnsns.2026.111045). `chaoscert --cite`
prints it. The software: see `CITATION.cff`.

## Licence

MIT for the code, see `LICENSE`. CC BY 4.0 for the documentation.
