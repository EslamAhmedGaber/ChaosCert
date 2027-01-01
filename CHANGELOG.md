# Changes

## 1.0.0 (2027)

* First public release accompanying the Software Impacts article: four certification
  workflows (`certify`, `WickTilted`, `certify_series`, `certify_surrogate`), JSON audit
  certificates and CLI, 108 tests.

## 0.1.0.dev2 (1 January 2027, private draft)

* Several Gaussian inputs: `certify_surrogate` gives ES and VaR with bounds from a surrogate of the model and some validation
  runs. The law of the surrogate is sampled, and the sampling error enters the ES bound and both ends of the VaR interval.
* New names: `HermiteExpansion` with a least-squares fit, `SampledCertificate`, `tail_from_runs`, `validation_spread`,
  `total_degree`.
* `examples/05_heat_in_a_plate.py`: five inputs and a partial differential equation, 400 runs of the model.
* `validation/several_inputs.py` and `validation/limit_from_runs.py`: brute-force checks of the new part.
* The results for one variable are unchanged.
* Without python-flint the tests of the local VaR bound are skipped and do not fail.
* 108 tests.

## 0.1.0.dev1 (1 January 2027, private draft)

* The core (`laws.py`, `bounds.py`, parts of `functionals.py` and `certify.py`) is written anew from the formulas of the
  article. No code and no result table from its supplementary material remain in the package.
* Fixed: with `|q| / sigma` below about 1/700, but not zero, `certify` could stop with an overflow error or withhold the
  local VaR bound, and `TiltedLaw.upper_mean` could be wrong.
* Values outside double precision (`A` near 1e-200 or 1e200) and orders above 170 are refused with a message.
* The density-free VaR interval is slightly narrower, because its free parameter is now optimised and not taken from a grid.
* mpmath is no longer needed.
* `validation/study_of_the_article.py` builds the 909 parameter sets of the article itself and takes half the time.
* 63 tests.

## 0.1.0.dev0 (1 January 2027, private draft)

First draft: `certify` for the class of the article and for any function of one Gaussian variable, `certify_series` for
expansions from other programs, command line, documentation, four examples, 45 tests, comparison with the 909 parameter
sets of the article.
