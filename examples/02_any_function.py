"""Any function of one Gaussian variable: a volatility mixture with two loadings on the same driver.

v = xi0 (w E(a Z) + (1 - w) E(b Z)), where E is the exponential with mean one, has no closed-form quantile in general.
"""

import numpy as np

from chaoscert import certify, terminal_variance

xi0, w, a, b = 0.04, 0.6, 1.9, 0.5
H, t = 0.10, 0.25
variance = terminal_variance(H, t)


def v(z):
    return xi0 * (w * np.exp(a * z - 0.5 * a**2 * variance) + (1 - w) * np.exp(b * z - 0.5 * b**2 * variance))


for eps in (1e-3, 1e-4, 1e-5):
    print(certify(v, H=H, t=t, alpha=0.975, eps=eps), end="\n\n")
