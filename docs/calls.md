# Calls

`Z` is Gaussian with mean zero and variance `lam`. Write `xi = Z / sqrt(lam)`, which is standard normal.

## certify(functional, *, variance, H, t, alpha=0.975, eps=1e-6, side="lower", max_order=120, extra_orders=12)

Expands `X = F(Z)`, picks the smallest order whose ES bound is at most `eps`, and returns a `RiskCertificate`.

| Argument | Meaning |
|---|---|
| `functional` | a `WickTilted` object, or any function that takes an array of values of `Z` and returns an array of values of `X` |
| `variance`, or `H` and `t` | variance of `Z`; `H` and `t` stand for `t**(2H)`, the variance of fractional Brownian motion at time `t` |
| `alpha` | confidence level, e.g. 0.975 |
| `eps` | largest ES bound accepted, in the units of `X` |
| `side` | `"lower"` if small values of `X` are the bad ones, `"upper"` if large ones are |
| `max_order` | a `ValueError` says so if `eps` needs more terms; 170 at most |
| `extra_orders` | more orders to try for `WickTilted` when the density test of the local VaR bound does not pass |

## certify_series(coefficients, variance=1.0, tail=None, *, second_moment=None, basis="wick", alpha=0.975, side="lower")

Bounds for an expansion that exists already.

* `basis="wick"`: `X_N = sum_k c_k lam**(k/2) He_k(xi)`. With `variance=1` these are plain Hermite coefficients.
* `basis="orthonormal"`: coefficients of `He_k / sqrt(k!)` in `xi`, as most polynomial chaos codes return them.
* `tail`: `E|X - X_N|^2` or an upper bound of it. `mean_square_error` computes it if you can evaluate `F`.
* `second_moment`: `E[X^2]`, instead of `tail`, if the coefficients are exact projections and not fitted.

## certify_surrogate(surrogate, dimension=None, *, tail=None, runs=None, alpha=0.975, side="lower", samples=1_000_000, seed=0, confidence=0.99)

Several inputs: `X = F(xi)` with `d` independent standard normal inputs `xi`, and a surrogate `X_N` of `F`. Returns a
`SampledCertificate`.

| Argument | Meaning |
|---|---|
| `surrogate` | a `HermiteExpansion`, or any function that maps an `(m, d)` array of points to `m` values |
| `dimension` | the number `d` of inputs; needed for a function only |
| `tail` | `E|X - X_N|^2` or an upper bound of it |
| `runs` | instead of `tail`: `(points, values, spread)`, runs of the model that were not used to build the surrogate, at points drawn as `spread` times standard normal; at least 30, better 100 or more |
| `samples`, `seed` | size and seed of the sample of `X_N`; the model itself is not run again |
| `confidence` | level of each statistical limit in the record |

Correlated inputs `Z` with covariance `C` are `Z = L xi`, where `L = numpy.linalg.cholesky(C)`: draw `xi` and run the model at
`xi @ L.T`. Other distributions enter through their quantile function at `scipy.special.ndtr(xi)`.

* `HermiteExpansion.fit(points, values, order)`: least-squares fit of all terms up to a total order.
* `HermiteExpansion(indices, coefficients)`: an expansion that exists already, in the basis `prod_i He_k(xi_i) / sqrt(k!)`;
  one row of `indices` holds the orders `k` of one term.
* `validation_spread(dimension, order)`: the spread for an expansion of this order, `sqrt(1 + 3 (order + 1) / dimension)`. Runs
  drawn for the highest order serve the lower ones as well. For another surrogate take the order of a fit of similar quality.
* `tail_from_runs(surrogate, points, values, spread, confidence=0.99)`: the limit that `runs` uses, by itself.
* `total_degree(dimension, order)`: the rows of `indices` up to a total order.

```python
rng = np.random.default_rng(1)
spread = validation_spread(5, order=4)
points, check = rng.standard_normal((300, 5)), spread * rng.standard_normal((100, 5))
surrogate = HermiteExpansion.fit(points, model(points), order=4)
print(certify_surrogate(surrogate, runs=(check, model(check), spread), alpha=0.975, side="upper"))
```

## RiskCertificate

| Field | Content |
|---|---|
| `es`, `es_bound` | expected shortfall of the truncated expansion, and the bound on its distance from that of `X` |
| `var`, `var_bound` | value-at-risk of the truncated expansion and its local bound; the bound is `None` if the density test did not pass or no closed law is known |
| `var_interval` | interval that contains the value-at-risk of `X`; needs no density |
| `var_status` | why the local bound was or was not given |
| `order`, `mean_square_tail`, `tail_source` | number of terms, `E|X - X_N|^2`, and whether it is exact, from quadrature or yours |
| `alpha`, `side`, `variance`, `inputs`, `versions`, `scope` | what is needed to repeat the calculation |

A `SampledCertificate` has the same fields and `es_truncation`, `es_sampling` (their sum is `es_bound`), `dimension`, `samples`,
`seed` and `confidence`. Its `var_bound` is always `None`, and its `order` is `None` for a surrogate that has none.

`print(c)` gives three or four lines; `c.to_json()` the full record, `c.to_dict()` a dictionary.

## Building blocks

| Name | Use |
|---|---|
| `WickTilted(A, sigma, q=0)` | the class `A exp(sigma Z) <> (1 + q Z)`; `.coefficients(N)`, `.tail(N, lam)`, `.law(lam)` |
| `TiltedLaw` | its exact distribution: `cdf`, `pdf`, `quantile`, `lower_mean`, `upper_mean` |
| `HermiteSeriesLaw(c, lam)` | exact distribution of a truncated expansion, same methods |
| `Projection(F, lam, max_order)`, `project(F, lam, order)` | coefficients and mean-square error of your function, by quadrature |
| `mean_square_error(F, c, lam=1, basis="wick")` | `E|F(Z) - X_N|^2` for a series with any coefficients |
| `wick_from_orthonormal(a, lam=1)` | change of basis |
| `terminal_variance(H, t)`, `grid_variance(g, n, T, H, midpoint=False)` | variance of the driver |
| `es_bound(R, alpha)`, `var_bound(R, m)`, `var_interval(law, R, p)`, `density_floor(law, x, r)` | the bounds one by one |
| `cite()` | BibTeX of the article |
