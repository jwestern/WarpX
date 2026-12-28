#!/usr/bin/env python3

# This file is part of WarpX.
#
# License: BSD-3-Clause-LBNL

"""
Time step convergence of the blended particle pusher.

The guiding center of an electron in a magnetic mirror is compared at a fixed time
between runs that differ only in the time step, with errors split along and across B.

- omega_c*dt = 12.8 to 102.4: the reference is a numerical solution of the
  guiding-center equations. For an electron along the field, the error must decrease
  as dt^2. For an electron at 50 degrees to the field, the error has a floor that
  depends on the gyroradius and not on dt: only its size is checked.
- omega_c*dt = 0.1 to 0.4: the guiding-center equations are not accurate enough to
  be the reference. The order is obtained from the differences between the runs.
"""

import numpy as np
from scipy.constants import c, e, m_e
from scipy.integrate import solve_ivp
from scipy.special import iv

B0 = 3.17
k = 2 * np.pi / 0.6
a = 0.6 * B0 / 0.4
b0 = B0 / 0.4
q = -e
small = {0.1: 1, 0.2: 2, 0.4: 3}  # omega_c*dt: number of the run
large = {12.8: 4, 25.6: 5, 51.2: 6, 102.4: 7}

failures = []


def check(label, ok, text):
    print(f"{'pass' if ok else 'FAIL'}  {label}: {text}")
    if not ok:
        failures.append(label)


def field(x):
    """Return |B|, b, grad(|B|) and the curvature of the field lines"""
    r = np.hypot(x[0], x[1])
    er = np.array([x[0] / r, x[1] / r, 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    i0, i1 = iv(0, k * r), iv(1, k * r)
    co, si = np.cos(k * x[2]), np.sin(k * x[2])
    Br, Bz = -a * si * i1, b0 - a * co * i0
    B = np.hypot(Br, Bz)
    dBr_dr, dBr_dz = -a * si * (k * i0 - i1 / r), -a * k * co * i1
    dBz_dr, dBz_dz = -a * k * co * i1, a * k * si * i0
    grad = (Br * dBr_dr + Bz * dBz_dr) / B * er + (Br * dBr_dz + Bz * dBz_dz) / B * ez
    b = (Br * er + Bz * ez) / B
    return B, b, grad, (grad - b * np.dot(b, grad)) / B  # vacuum field


def rotate(u, b, angle):
    par = np.dot(u, b) * b
    return par + np.cos(angle) * (u - par) + np.sin(angle) * np.cross(b, u)


def guiding_center(x, u, B, b):
    return x + m_e / (q * B) * np.cross(u, b)


def run(number, species, dt):
    """Return the guiding center and momentum at the start and at the end of a run"""
    path = f"../test_3d_blended_pusher_convergence_{number}/diags/reducedfiles/"
    with open(f"{path}{species}.txt") as f:
        names = [n.split("]")[1].split("(")[0] for n in f.readline().split()]
    data = np.loadtxt(f"{path}{species}.txt")
    x = data[:, [names.index(n) for n in ("xmin", "ymin", "zmin")]]
    p = data[:, [names.index(n) for n in ("pxmin", "pymin", "pzmin")]]
    T, u = data[-1, names.index("time")], p / m_e
    gamma = np.sqrt(1 + np.dot(u[0], u[0]) / c**2)

    # In the leapfrog scheme, the momentum at the time of the position is half a Boris
    # rotation after that of the last half step. WarpX starts with a Boris push over
    # -dt/2, which is a different angle when omega_c*dt is large.
    B, b = field(x[0])[:2]
    t = q * B * dt / (2 * gamma * m_e)
    u0 = rotate(u[0], b, 2 * np.arctan(t / 2) - np.arctan(t))
    start = guiding_center(x[0], u0, B, b)
    B, b = field(x[-1])[:2]
    u1 = rotate(u[-1], b, -np.arctan(q * B * dt / (2 * gamma * m_e)))
    return start, u0, T, guiding_center(x[-1], u1, B, b)


def drift_equations(start, u, T):
    B, b = field(start)[:2]
    gamma = np.sqrt(1 + np.dot(u, u) / c**2)
    upar = np.dot(u, b)
    mu = (np.dot(u, u) - upar**2) / (2 * B)

    def rhs(t, s):
        B, b, grad, kappa = field(s[:3])
        drift = np.cross(b, mu * grad + s[3] ** 2 * kappa) * m_e / (gamma * q * B)
        return np.append(s[3] * b / gamma + drift, -mu / gamma * np.dot(b, grad))

    return solve_ivp(
        rhs, (0, T), np.append(start, upar), method="DOP853", rtol=1e-12, atol=1e-13
    ).y[:3, -1]


def split(d, x):
    """Size of the vector d along and across B at x"""
    b = field(x)[1]
    along = np.dot(d, b)
    return np.array([abs(along), np.linalg.norm(d - along * b)])


def compare(species, series):
    errors = []
    for wdt, number in series.items():
        start, u, T, end = run(number, species, wdt * m_e / (e * B0))
        ref = drift_equations(start, u, T)
        errors.append(split(end - ref, ref))
        print(
            f"      {species}, omega_c*dt = {wdt}: error (m) along, across B",
            errors[-1],
        )
    return np.array(errors)


# Large time steps, electron along B
errors = compare("aligned", large)
for i, name in enumerate(("along", "across")):
    order = np.log2(errors[1:, i] / errors[:-1, i])
    check(
        f"large steps, order {name} B", np.all(order >= 1.8), f"{order} (minimum 1.8)"
    )

# Small time steps, electron along B
ends = [run(n, "aligned", wdt * m_e / (e * B0))[3] for wdt, n in small.items()]
order = np.log2(split(ends[2] - ends[1], ends[0]) / split(ends[1] - ends[0], ends[0]))
for i, name in enumerate(("along", "across")):
    check(f"small steps, order {name} B", order[i] >= 1.8, f"{order[i]} (minimum 1.8)")

# Electron at 50 degrees to B
errors = compare("oblique", {**small, **large})
for i, (name, bound) in enumerate((("along", 2e-3), ("across", 5e-5))):
    worst = np.max(errors[:, i])
    check(f"oblique, error {name} B", worst <= bound, f"{worst} m (maximum {bound})")

assert not failures, f"failed: {failures}"
