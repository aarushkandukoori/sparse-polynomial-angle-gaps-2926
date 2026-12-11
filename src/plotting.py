"""Figure for the toy illustration on synthetic data.

Inspired by Michel et al., Spectral-Angle Realizability in Topology-Constrained
Matrix Families (arXiv:2612.12926).

Uses matplotlib (Agg backend) when it is installed. If it is missing, a plain
fallback PNG of the cost curves is written with the standard library only, so
the demo still finishes cleanly.
"""

import math
import struct
import zlib

TICKS = [0.0, math.pi / 3, math.pi / 2, 2 * math.pi / 3, math.pi]
TICK_LABELS = ["0", "pi/3", "pi/2", "2pi/3", "pi"]


def save_figure(path, cost_curves, density_panels, marks, title):
    """Write the figure. Returns 'matplotlib' or 'fallback'."""
    try:
        _matplotlib_figure(path, cost_curves, density_panels, marks, title)
        return "matplotlib"
    except Exception as exc:  # missing or broken matplotlib
        print("note: matplotlib unavailable (" + type(exc).__name__ + "), writing plain fallback PNG")
        _fallback_png(path, cost_curves, marks)
        return "fallback"


def _matplotlib_figure(path, cost_curves, density_panels, marks, title):
    """Top: coefficient cost curves. Bottom: sampled root angle densities."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7.5, 5.0), dpi=120)
    gs = fig.add_gridspec(2, 2)
    ax0 = fig.add_subplot(gs[0, :])
    for label, xs, ys, style in cost_curves:
        ax0.plot(xs, ys, label=label, **style)
    for m in marks:
        ax0.axvline(m, color="0.5", linestyle=":", lw=0.8)
    ax0.set_yscale("log")
    ax0.set_ylim(1e-2, 1e3)
    ax0.set_xlim(0, math.pi)
    ax0.set_xticks(TICKS)
    ax0.set_xticklabels(TICK_LABELS)
    ax0.set_xlabel("target root angle theta", fontsize=8)
    ax0.set_ylabel("min ||a|| for root at exp(i theta)", fontsize=7)
    ax0.legend(fontsize=6, ncol=4, loc="upper center")
    ax0.tick_params(labelsize=7)

    for col, (ptitle, series) in enumerate(density_panels):
        ax = fig.add_subplot(gs[1, col])
        for label, xs, ys, style in series:
            ax.step(xs, [min(y, 3.0) for y in ys], where="mid", label=label, **style)
        for m in marks:
            ax.axvline(m, color="0.5", linestyle=":", lw=0.8)
        ax.axhline(1.0, color="0.7", lw=0.6)
        ax.set_ylim(0, 3.05)
        ax.set_xlim(0, math.pi)
        ax.set_xticks(TICKS)
        ax.set_xticklabels(TICK_LABELS)
        ax.set_title(ptitle + " (bars clipped at 3)", fontsize=8)
        ax.set_xlabel("sampled root angle", fontsize=8)
        ax.set_ylabel("density (uniform = 1)", fontsize=7)
        ax.legend(fontsize=6, loc="upper right")
        ax.tick_params(labelsize=7)

    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _png_bytes(w, h, pix):
    """Encode an 8 bit grayscale image as PNG bytes."""
    raw = b"".join(b"\x00" + bytes(pix[y * w:(y + 1) * w]) for y in range(h))

    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def _fallback_png(path, cost_curves, marks):
    """Plain 900x600 grayscale plot of log cost versus angle, no text."""
    w, h = 900, 600
    pix = bytearray([255]) * (w * h)
    left, right, top, bottom = 60, 880, 30, 560

    def put(x, y, v):
        if 0 <= x < w and 0 <= y < h:
            pix[y * w + x] = v

    def line(x0, y0, x1, y1, v):
        n = max(abs(x1 - x0), abs(y1 - y0), 1)
        for s in range(n + 1):
            put(round(x0 + (x1 - x0) * s / n), round(y0 + (y1 - y0) * s / n), v)

    def px(t):
        return int(left + (right - left) * t / math.pi)

    def py(c):
        lc = min(max(math.log10(max(c, 1e-12)), -2.0), 3.0)
        return int(bottom - (bottom - top) * (lc + 2.0) / 5.0)

    line(left, top, right, top, 0)
    line(left, bottom, right, bottom, 0)
    line(left, top, left, bottom, 0)
    line(right, top, right, bottom, 0)
    for m in marks:
        for y in range(top, bottom, 6):
            put(px(m), y, 128)
    for _, xs, ys, style in cost_curves:
        gray = 0 if style.get("color") == "black" else 120
        dashed = style.get("linestyle") == "--"
        pts = [(px(x), py(y)) for x, y in zip(xs, ys)]
        for j in range(len(pts) - 1):
            if dashed and (j // 8) % 2:
                continue
            line(pts[j][0], pts[j][1], pts[j + 1][0], pts[j + 1][1], gray)
    with open(path, "wb") as f:
        f.write(_png_bytes(w, h, pix))
