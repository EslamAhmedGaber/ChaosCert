"""A driver int_0^1 g dB^H with H = 0.10: how fine must the time grid be?"""

import math

import numpy as np

from chaoscert import WickTilted, certify, grid_variance


def g(s):
    return np.sin(math.pi * s)


for n in (64, 256, 1024, 2**18):
    left = grid_variance(g, n, T=1.0, H=0.10)
    mid = grid_variance(g, n, T=1.0, H=0.10, midpoint=True)
    print(f"n = {n:6d}   left points {left:.6f}   midpoints {mid:.6f}")

print()
print(certify(WickTilted(A=1.0, sigma=1.0), variance=mid, alpha=0.95, eps=1e-6))
