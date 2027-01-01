"""An expansion computed by another program, here the open-source library chaospy (pip install chaospy).

Three lines are ours: the mean-square error, the call, and the print.
"""

import chaospy
import numpy as np

from chaoscert import certify_series, mean_square_error, terminal_variance

xi0, w, a, b = 0.04, 0.6, 1.9, 0.5
variance = terminal_variance(H=0.10, t=0.25)


def model(x):  # x is standard normal
    z = np.sqrt(variance) * x
    return xi0 * (w * np.exp(a * z - 0.5 * a**2 * variance) + (1 - w) * np.exp(b * z - 0.5 * b**2 * variance))


normal = chaospy.Normal(0, 1)
basis = chaospy.generate_expansion(16, normal, normed=True)
nodes, weights = chaospy.generate_quadrature(60, normal, rule="gaussian")
_, coefficients = chaospy.fit_quadrature(basis, nodes, weights, model(nodes[0]), retall=1)

error = mean_square_error(model, coefficients, basis="orthonormal")
print(certify_series(coefficients, tail=error, basis="orthonormal", alpha=0.975))
