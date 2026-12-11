"""Toy illustration on synthetic data: root angles of sparse real polynomials.

Inspired by Michel et al., Spectral-Angle Realizability in Topology-Constrained
Matrix Families (arXiv:2612.12926).

The toy family is p(z) = z^N + sum_j a_j z^(q_j) + b with real a_j and b.
Only the Python standard library (math, functools) is used, so the math runs
on a bare Python 3. Complex numbers use the built-in complex type.
All numbers, families and tolerances here are choices of this toy.
"""

import math
from functools import reduce


def unit(theta):
    """exp(i*theta) as a built-in complex number."""
    return complex(math.cos(theta), math.sin(theta))


def gcd_of(qs):
    """Greatest common divisor of the inner exponents q_1..q_m."""
    return reduce(math.gcd, qs)


def predicted_excluded(N, qs):
    """Angles k*pi/d with 1 <= k < d and d not dividing N*k, where d = gcd(qs).

    This is the rule as stated in the abstract of the paper. Returned as
    (k, d) pairs so they can be printed exactly.
    """
    d = gcd_of(qs)
    return [(k, d) for k in range(1, d) if (N * k) % d != 0]


def direct_check(N, qs, theta, tol=1e-9):
    """Toy check: can real a_j and b place a root at exp(i*theta)?

    Replacing z by r*z and dividing by r^N keeps the family shape, so the
    unit circle is enough. The real part of p(exp(i*theta)) = 0 is always met
    by choosing b. The imaginary part reads
        sin(N*theta) + sum_j a_j sin(q_j*theta) = 0,
    which has a solution unless every sin(q_j*theta) vanishes while
    sin(N*theta) does not.
    """
    if max(abs(math.sin(q * theta)) for q in qs) > tol:
        return True
    return abs(math.sin(N * theta)) <= tol


def min_cost(N, qs, theta):
    """Smallest Euclidean norm of (a_1..a_m) that puts a root at exp(i*theta).

    It is |sin(N theta)| / ||(sin(q_j theta))_j||. It is infinite at excluded
    angles and zero where sin(N theta) = 0. The constant b is not counted.
    """
    s2 = sum(math.sin(q * theta) ** 2 for q in qs)
    sn = abs(math.sin(N * theta))
    if s2 == 0.0:
        return 0.0 if sn == 0.0 else float("inf")
    return sn / math.sqrt(s2)


def min_norm_coeffs(N, qs, theta):
    """Minimum norm a_j and the matching b so that p(exp(i*theta)) = 0."""
    s = [math.sin(q * theta) for q in qs]
    s2 = sum(v * v for v in s)
    a = [-math.sin(N * theta) * v / s2 for v in s]
    b = -(math.cos(N * theta) + sum(aj * math.cos(q * theta) for aj, q in zip(a, qs)))
    return a, b


def build_coeffs(N, qs, a, b):
    """Coefficient list, highest degree first, of z^N + sum a_j z^q_j + b."""
    c = [0.0] * (N + 1)
    c[0] = 1.0
    for q, aj in zip(qs, a):
        c[N - q] += aj
    c[N] += b
    return c


def poly_eval(c, z):
    """Horner evaluation of a polynomial given highest degree first."""
    v = 0j
    for ck in c:
        v = v * z + ck
    return v


def roots_dk(c, max_iter=400, tol=1e-12):
    """All roots of a monic polynomial by the Durand-Kerner iteration.

    Returns (roots, converged). Start points lie on a circle sized by a
    Fujiwara style bound on the root moduli.
    """
    n = len(c) - 1
    rad = 2.0 * max(abs(c[k]) ** (1.0 / k) for k in range(1, n + 1))
    rad = max(rad, 1e-6)
    z = [0.5 * rad * unit(2.0 * math.pi * k / n + 0.4) for k in range(n)]
    for _ in range(max_iter):
        delta = 0.0
        for i in range(n):
            zi = z[i]
            den = 1.0 + 0j
            for j in range(n):
                if j != i:
                    den *= zi - z[j]
            if den == 0:
                den = 1e-30
            step = poly_eval(c, zi) / den
            z[i] = zi - step
            rel = abs(step) / (1.0 + abs(zi))
            if rel > delta:
                delta = rel
        if delta < tol:
            return z, True
    return z, False


def sample_root_angles(N, qs, n_samples, rng):
    """Draw a_j, b from a standard normal and collect upper half plane angles.

    Returns (angles, unconverged_count). Synthetic data, fixed seed via rng.
    """
    angles = []
    bad = 0
    for _ in range(n_samples):
        a = [rng.gauss(0.0, 1.0) for _ in qs]
        b = rng.gauss(0.0, 1.0)
        z, ok = roots_dk(build_coeffs(N, qs, a, b))
        if not ok:
            bad += 1
            continue
        for zz in z:
            if zz.imag > 1e-9 * (1.0 + abs(zz)):
                angles.append(math.atan2(zz.imag, zz.real))
    return angles, bad
