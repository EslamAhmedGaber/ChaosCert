# What the bounds say, and when not to use them

Let `R = E|X - X_N|^2`, `p = 1 - alpha` for the lower tail, and let ES and VaR be the exact values of `X` and `X_N`.

| Result | Statement | Needs |
|---|---|---|
| ES bound | `|ES(X) - ES(X_N)| <= sqrt(R / (1 - alpha))` | `R` only |
| local VaR bound | `|VaR(X) - VaR(X_N)| <= 3 * 2**(-2/3) * (R / m)**(1/3)` | density of `X` at least `m` on the whole tested interval |
| VaR interval | quantiles of `X_N` at `p - u` and `p + u`, moved out by `sqrt(R / u)`; the shortest over `u` is reported | `R` only |

The first two are Theorem 2 and Proposition 2 of the article, the third is in its Section 3.6. The density condition is
checked with ball arithmetic (Arb through `python-flint`). If it fails, the local bound is not given. The ES bound and the
VaR interval hold for every pair of square-integrable variables, so also for several inputs.

## Where `R` comes from decides how strong the result is

| `tail_source` | `R` is | The bounds are |
|---|---|---|
| `closed form` | the exact remainder, a series of nonnegative terms summed in double precision | as stated |
| `quadrature` | the larger of two Gauss-Hermite values | as good as the quadrature; a warning means: do not rely on them |
| `user` | your number | as good as your number |
| `0.99 limit from ... validation runs` | an upper confidence limit, see below | statistical, at about that confidence |

## Several inputs

`X = F(xi)` with `d` independent standard normal inputs, and a surrogate `X_N`. Two things are estimated here.

**The law of `X_N`** is sampled: `samples` draws of the surrogate, not of the model. The ES bound is `sqrt(R / (1 - alpha))`
plus the half-width of a normal confidence interval for the tail mean. Before the interval for VaR is moved out by
`sqrt(R / u)`, its two quantiles are replaced by order statistics that lie outside them, with exact binomial limits. The free
parameter `u` is chosen on a separate sample, so that these limits stay exact.

**`R`** comes from validation runs, unless you give it. Two precautions make the limit reliable:

* The largest errors of an expansion sit far from the origin, where few standard normal points fall. The validation points
  are therefore drawn `spread` times further out, and each squared error is weighted by the ratio of the two densities.
  `validation_spread(d, N)` gives `sqrt(1 + 3 (N + 1) / d)`. The model has to run at these points; any spread above 1 is
  accepted, but a smaller one makes the limit less reliable.
* The limit is `m + s sqrt(c / (1 - c) / n)`, with `m` and `s` the mean and standard deviation of the `n` weighted squares and
  `c` the confidence. This is Cantelli's inequality with `s` in place of the true value. A Student limit would be too low,
  because squared errors are strongly skewed.

How often the limit holds, for functions whose `R` is known and a confidence of 99 % (`validation/limit_from_runs.py`, 1000
sets of 100 runs for each order; orders 1 to 5, for 20 inputs 1 to 3):

| Inputs | error along the axes | error along one direction | either, with plain standard normal points |
|---|---|---|---|
| 1 or 2 | 100 % | 100 % | 50 to 97 % |
| 5 | 100 % | 98 to 100 % | 48 to 99 % |
| 10 | 100 % | 92 to 98 % | 49 to 100 % |
| 20 | 100 % | 88 to 98 % | 48 to 100 % |

With 300 runs (`--runs 300`) the worst case is 96 % for ten inputs and 94 % for twenty. Take so many, or more, from about ten
inputs on.

The whole procedure on the plate of `examples/05_heat_in_a_plate.py`, repeated 200 times with new runs, 300 for the fit and 100
for validation (`validation/several_inputs.py`; the true values come from 1.2 million direct runs):

| Order | ES in its range | VaR in its interval | limit of `R` holds | half-width of the ES range, median |
|---|---|---|---|---|
| 2 | 200 of 200 | 200 of 200 | 100 % | 0.46 (17 % of ES) |
| 3 | 200 of 200 | 200 of 200 | 99.5 % | 0.13 (4.8 %) |
| 4 | 200 of 200 | 200 of 200 | 99.5 % | 0.040 (1.5 %) |

Without an expansion the same 400 runs give ES with an error of up to 0.48 (18 %) in 99 % of the cases.

## Not covered

* Rounding. Quantile searches and polynomial values use double precision.
* Model error and calibration error.
* Paths: the package works with the Gaussian inputs of one quantity, not with a process over time.

## When another tool is better

* For `WickTilted` alone the exact law is faster: `WickTilted(...).law(variance).quantile(p)`.
* If you can evaluate `F` and it is monotone, its quantile is `F` at the quantile of `Z`. No expansion is needed.
* Functions with kinks or jumps converge slowly and trigger the warning.
* The bounds hold for the worst case over all pairs with the same `R`. In `examples/02_any_function.py` and the tests they are 8 to 34
  times the actual ES error; the article reports 14 to 130 times in its 45 calibrated sets.

The package is for the case in between: the expansion is there, or comes out of another program, and you need to know what
its truncation does to ES and VaR.
