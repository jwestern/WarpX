#!/usr/bin/env python3

# This file is part of WarpX.
#
# License: BSD-3-Clause-LBNL

# Curvature and grad-B drift of electrons in a toroidal field, at 58 radians of
# cyclotron motion per step, against v_z = m (u_par^2 + u_perp^2/2) / (gamma q B0 R0).
# The distance from the axis must not change. It increases if the fields at the initial
# position of each step are used for the drifts, instead of those at the midpoint.

import numpy as np
from scipy.constants import c, e, m_e

B0, R0 = 30.0, 0.1


def load(name):
    """time, distance from the axis, z and gamma of the single electron of a species, every step"""
    path = f"diags/reducedfiles/{name}.txt"
    with open(path) as f:
        cols = [c.split("]")[1].split("(")[0] for c in f.readline().split()]
    data = np.loadtxt(path)
    t, x, y, z, g = [
        data[:, cols.index(c)] for c in ("time", "xmax", "ymax", "zmax", "gmax")
    ]
    return t, np.hypot(x, y), z, g


for name in ("par100", "perp100", "par1000", "perp1000"):
    t, r, z, gamma = load(name)
    g = gamma[0]
    assert np.all(np.abs(gamma / g - 1) < 1e-10), "B does no work"
    parallel = name.startswith("par")
    theory = -m_e * c**2 * (g**2 - 1) * (1 if parallel else 0.5) / (g * e * B0 * R0)
    n = len(t) // 4  # averages out the gyration
    dt = t[-n:].mean() - t[:n].mean()
    drift = (z[-n:].mean() - z[:n].mean()) / dt
    drift_r = (r[-n:].mean() - r[:n].mean()) / dt
    print(
        f"{name}: drift {drift:.5g} m/s, expected {theory:.5g} m/s; "
        f"radial drift {drift_r:.5g} m/s, expected 0"
    )
    assert abs(drift / theory - 1) < 0.02
    assert abs(drift_r / theory) < 0.02
