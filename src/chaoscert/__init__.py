"""ChaosCert: expected shortfall and value-at-risk from Wiener-Hermite chaos expansions, with error bounds.

    from chaoscert import WickTilted, certify
    print(certify(WickTilted(A=0.235**2, sigma=1.9, q=0.25), H=0.10, t=0.5, alpha=0.975, eps=1e-6))

Method: E. Ahmed, M. A. El-Beltagy, S. M. Elnady, Communications in Nonlinear Science and Numerical Simulation 166
(2027) 111045, doi:10.1016/j.cnsns.2026.111045.
"""

from .bounds import density_floor, es_bound, var_bound, var_interval
from .certify import RiskCertificate, certify, certify_series, grid_variance, terminal_variance
from .functionals import Projection, WickTilted, mean_square_error, project, wick_from_orthonormal
from .laws import HermiteSeriesLaw, TiltedLaw
from .several import HermiteExpansion, SampledCertificate, certify_surrogate, tail_from_runs, total_degree, validation_spread

__version__ = "1.0.0"

ARTICLE = """@article{AhmedElBeltagyElnady2027,
  author  = {Ahmed, Eslam and El-Beltagy, Mohamed A. and Elnady, Sroor M.},
  title   = {Analytically continued fractional {W}iener--{H}ermite expansions for very-rough risk certificates},
  journal = {Communications in Nonlinear Science and Numerical Simulation},
  volume  = {166},
  pages   = {111045},
  year    = {2027},
  month   = {March},
  doi     = {10.1016/j.cnsns.2026.111045}
}"""


def cite() -> str:
    """BibTeX entry of the article behind the method.  See CITATION.cff for the software entry."""
    return ARTICLE


__all__ = [
    "HermiteExpansion",
    "HermiteSeriesLaw",
    "Projection",
    "RiskCertificate",
    "SampledCertificate",
    "TiltedLaw",
    "WickTilted",
    "certify",
    "certify_series",
    "certify_surrogate",
    "cite",
    "density_floor",
    "es_bound",
    "grid_variance",
    "mean_square_error",
    "project",
    "tail_from_runs",
    "terminal_variance",
    "total_degree",
    "validation_spread",
    "var_bound",
    "var_interval",
    "wick_from_orthonormal",
]
