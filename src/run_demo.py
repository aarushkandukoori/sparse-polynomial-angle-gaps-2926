"""Entry point. A toy illustration on synthetic data.

Inspired by Michel et al., Spectral-Angle Realizability in Topology-Constrained
Matrix Families (arXiv:2612.12926).

For four toy families p(z) = z^N + sum_j a_j z^(q_j) + b this script
  1. compares the excluded-angle rule stated in the abstract with a direct check,
  2. computes the smallest coefficient norm that puts a root at exp(i theta),
  3. verifies those minimum norm polynomials with a root finder,
  4. samples random coefficients (fixed seed) and measures root angle density
     near the special angles k*pi/d.
Run from the repo root: python3 src/run_demo.py (standard library is enough).
"""

import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sparse_angles import (build_coeffs, direct_check, gcd_of, min_cost,  # noqa: E402
                           min_norm_coeffs, predicted_excluded, roots_dk,
                           sample_root_angles, unit)
from plotting import save_figure  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

# Toy families (N, q exponents). A and C have excluded angles under the rule,
# B and D share the same d but have d dividing N, so they act as controls.
FAMILIES = {
    "A": (5, (2, 4)),
    "B": (6, (2, 4)),
    "C": (7, (3,)),
    "D": (6, (3,)),
}
STYLES = {
    "A": {"color": "black", "linestyle": "-", "lw": 1.2},
    "B": {"color": "black", "linestyle": "--", "lw": 1.0},
    "C": {"color": "0.45", "linestyle": "-", "lw": 1.2},
    "D": {"color": "0.45", "linestyle": "--", "lw": 1.0},
}
SEED = 12926
N_SAMPLES = 3000      # random polynomials per family
WINDOW = 0.05         # half width (radians) of the window around k*pi/d
N_BINS = 90           # histogram bins over (0, pi)
OFFSET = 0.01         # offset from the first special angle for the cost probe


def fmt_angle(k, d):
    """Print k*pi/d as a reduced fraction like 2pi/3."""
    g = math.gcd(k, d)
    k, d = k // g, d // g
    num = "pi" if k == 1 else str(k) + "pi"
    return num if d == 1 else num + "/" + str(d)


def density(angles):
    """Histogram over (0, pi), scaled so a uniform spread gives 1."""
    counts = [0] * N_BINS
    for t in angles:
        counts[min(int(t / math.pi * N_BINS), N_BINS - 1)] += 1
    total = max(len(angles), 1)
    centers = [(i + 0.5) * math.pi / N_BINS for i in range(N_BINS)]
    return centers, [c / total * N_BINS for c in counts]


def window_ratio(angles, targets):
    """Share of angles within WINDOW of a target, over the uniform share."""
    if not angles or not targets:
        return float("nan")
    hits = sum(1 for t in angles if min(abs(t - s) for s in targets) < WINDOW)
    expected = len(targets) * 2 * WINDOW / math.pi
    return (hits / len(angles)) / expected


def main():
    t0 = time.time()
    os.makedirs(RESULTS, exist_ok=True)
    fine = [(i + 0.5) * math.pi / 1200 for i in range(1200)]
    check_grid = [(i + 0.5) * math.pi / 180 for i in range(180)]
    results, cost_curves, dens = {}, [], {}
    total_bad, max_err = 0, 0.0
    marks = set()

    print("Toy illustration on synthetic data: p(z) = z^N + sum a_j z^q_j + b")
    for idx, (name, (N, qs)) in enumerate(FAMILIES.items()):
        d = gcd_of(qs)
        special = [k * math.pi / d for k in range(1, d)]
        marks.update(round(s, 12) for s in special)

        # 1. stated rule versus direct imaginary part check
        excl = predicted_excluded(N, qs)
        direct = [(k, d) for k in range(1, d) if not direct_check(N, qs, k * math.pi / d)]
        grid_fail = sum(1 for t in fine if not direct_check(N, qs, t))
        agree = (direct == excl) and grid_fail == 0
        excl_txt = ", ".join(fmt_angle(k, dd) for k, dd in excl) or "none"

        # 2. minimum coefficient norm curve, clipped for plotting
        costs = [min(max(min_cost(N, qs, t), 1e-3), 1e4) for t in fine]
        cost_curves.append((name + ": N=" + str(N) + ", q=" + str(qs), fine, costs, STYLES[name]))
        probe = min_cost(N, qs, special[0] + OFFSET)

        # 3. build minimum norm polynomials and confirm exp(i theta) is a root
        fam_err = 0.0
        for t in check_grid:
            a, b = min_norm_coeffs(N, qs, t)
            z, ok = roots_dk(build_coeffs(N, qs, a, b))
            total_bad += 0 if ok else 1
            target = unit(t)
            fam_err = max(fam_err, min(abs(zz - target) for zz in z))
        max_err = max(max_err, fam_err)

        # 4. random coefficients with a fixed seed
        rng = random.Random(SEED + idx)
        angles, bad = sample_root_angles(N, qs, N_SAMPLES, rng)
        total_bad += bad
        ratio = window_ratio(angles, special)
        dens[name] = density(angles)

        results[name + "_excl"] = excl_txt
        results[name + "_ratio"] = round(ratio, 3)
        if name in ("A", "B"):
            results[name + "_cost01"] = round(probe, 3)
        print("family %s  N=%d q=%s d=%d  excluded: %-12s direct check agrees: %s"
              % (name, N, qs, d, excl_txt, "yes" if agree else "no"))
        print("   min ||a|| at k*pi/d + %.2f: %.3f   density ratio within %.2f of k*pi/d: %.3f"
              % (OFFSET, probe, WINDOW, ratio))
        print("   root check max error: %.2e   sampled upper half plane roots: %d"
              % (fam_err, len(angles)))

    results["max_root_err"] = float("%.3e" % max_err)
    results["unconverged_solves"] = total_bad

    panels = [
        ("A (hole rule) vs B (control), d=2",
         [("A", dens["A"][0], dens["A"][1], STYLES["A"]),
          ("B", dens["B"][0], dens["B"][1], STYLES["B"])]),
        ("C (hole rule) vs D (control), d=3",
         [("C", dens["C"][0], dens["C"][1], {"color": "black", "linestyle": "-", "lw": 1.2}),
          ("D", dens["D"][0], dens["D"][1], {"color": "black", "linestyle": "--", "lw": 1.0})]),
    ]
    title = "Synthetic toy data: root angles of z^N + sum a_j z^q_j + b"
    fig_path = os.path.join(RESULTS, "figure.png")
    backend = save_figure(fig_path, cost_curves, panels, sorted(marks), title)

    with open(os.path.join(RESULTS, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("unconverged root solves: %d   overall root check max error: %.2e" % (total_bad, max_err))
    print("wrote results/results.json and results/figure.png (%s) in %.1f s"
          % (backend, time.time() - t0))


if __name__ == "__main__":
    main()
