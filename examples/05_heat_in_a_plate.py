"""Several inputs and a model without a formula: how hot does a chip get on a plate of uncertain conductivity?

A square plate is cooled on one edge, insulated on the others and heated by a chip in the middle.  The logarithm of its
conductivity is a Gaussian field with five modes.  X is the mean temperature of the chip, relative to a plate of uniform
conductivity, and its upper tail is the risk.  Every value of X needs the solution of a partial differential equation.

The model is small here so that the result can be checked by brute force (validation/several_inputs.py).
"""

import numpy as np
from scipy.linalg import eigh, solveh_banded

from chaoscert import HermiteExpansion, certify_surrogate, validation_spread

CELLS, INPUTS, DEVIATION, LENGTHS = 32, 5, 0.5, (0.5, 0.4)  # grid, modes, standard deviation of log k, correlation lengths
centre = (np.arange(CELLS) + 0.5) / CELLS
inside = np.abs(centre - 0.5) < 0.15
chip = np.outer(inside, inside).ravel()


def field_modes():
    """The five largest modes of the squared-exponential covariance, as products of modes in x and y."""
    values, vectors = [], []
    for length in LENGTHS:
        w, v = eigh(np.exp(-((centre[:, None] - centre) ** 2) / (2 * length**2)))
        values.append(w[::-1])
        vectors.append(v[:, ::-1] * np.sign(v[0, ::-1]))
    product = np.outer(*values)
    largest = np.argsort(product, axis=None)[::-1][:INPUTS]
    pairs = np.transpose(np.unravel_index(largest, product.shape))
    return np.array([DEVIATION * np.sqrt(product[i, j]) * np.outer(vectors[0][:, i], vectors[1][:, j]) for i, j in pairs])


MODES = field_modes()


def temperature(log_k):
    """Finite volumes for -div(k grad T) = heat of the chip, with T = 0 on the edge y = 0 and no flux elsewhere."""
    k = np.exp(log_k)
    in_x = 2 * k[1:] * k[:-1] / (k[1:] + k[:-1])
    in_y = 2 * k[:, 1:] * k[:, :-1] / (k[:, 1:] + k[:, :-1])
    diagonal, right, up = np.zeros((3, CELLS, CELLS))
    diagonal[1:] += in_x
    diagonal[:-1] += in_x
    diagonal[:, 1:] += in_y
    diagonal[:, :-1] += in_y
    diagonal[:, 0] += 2 * k[:, 0]
    up[:, :-1], right[:-1] = -in_y, -in_x
    bands = np.zeros((CELLS + 1, CELLS**2))
    bands[0], bands[1], bands[CELLS] = diagonal.ravel(), up.ravel(), right.ravel()
    return solveh_banded(bands, chip / CELLS**2, lower=True)


UNIFORM = temperature(np.zeros((CELLS, CELLS)))[chip].mean()


def model(xi):
    """One solution of the equation for each row of ``xi``."""
    return np.array([temperature(np.tensordot(row, MODES, 1))[chip].mean() for row in np.atleast_2d(xi)]) / UNIFORM


if __name__ == "__main__":
    rng = np.random.default_rng(2027)
    spread = validation_spread(INPUTS, order=4)
    points, check = rng.standard_normal((300, INPUTS)), spread * rng.standard_normal((100, INPUTS))
    values, check_values = model(points), model(check)
    for order in (2, 3, 4):
        expansion = HermiteExpansion.fit(points, values, order)
        print(certify_surrogate(expansion, runs=(check, check_values, spread), alpha=0.975, side="upper"), end="\n\n")
