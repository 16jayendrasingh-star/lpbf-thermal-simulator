"""Transverse ray bundles on the column-equivalent VOF surface."""

import numpy as np
from numba import njit

from .meltflow import trace


@njit(cache=True)
def bundles(deficit, beam, absorption):
    ny, nx = beam.shape
    incident = beam.copy()
    escape = trapped = 0.0
    height = np.zeros(ny + 1)
    for i in range(nx):
        height[0] = deficit[0, i]
        height[-1] = deficit[-1, i]
        for j in range(1, ny):
            height[j] = 0.5 * (deficit[j - 1, i] + deficit[j, i])
        row, out, rest = trace(height, beam[:, i], 1.0, absorption, 32)
        incident[:, i] = row
        escape += out
        trapped += rest
    return incident, escape, trapped
