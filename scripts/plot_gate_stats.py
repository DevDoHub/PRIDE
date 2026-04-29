#!/usr/bin/env python3
"""
Publication-quality g_mean / g_std line chart plotter.

Usage:
    python scripts/plot_gate_stats.py --log logs/market/log.txt --title "Market-1501"
    python scripts/plot_gate_stats.py --log logs/market/log.txt logs/cuhk03/log.txt \
                                      --labels "Market-1501" "CUHK03" --title "Gate Statistics"
    python scripts/plot_gate_stats.py --log logs/market/log.txt --smooth 50 --out figures/market_gate.pdf
"""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
import numpy as np
from scipy.ndimage import gaussian_filter1d

# ── Publication style (NeurIPS / CVPR tier) ────────────────────────────────────
plt.rcParams.update({
    # Font – use serif + STIX for a LaTeX-native look
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIX", "DejaVu Serif"],
    "font.size": 10.5,
    "mathtext.fontset": "stix",
    # Axes
    "axes.linewidth": 0.7,
    "axes.labelsize": 9.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.titlepad": 10,
    "axes.grid": False,          # we draw custom grid
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#222222",
    # Ticks
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    # Legend
    "legend.fontsize": 9,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#cccccc",
    "legend.fancybox": True,
    "legend.handlelength": 1.8,
    # Figure
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

# Color palette – visually distinct & colour-blind friendly (Tol Bright)
COLORS = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB"]
# Corresponding lighter fill colours (for confidence band)
FILLS  = ["#a8c4e0", "#f5b3bb", "#8fcc8f", "#e6dda0", "#afe6f5", "#d49abb", "#dddddd"]


# ── Parsing ────────────────────────────────────────────────────────────────────
_RE_ITER = re.compile(r"iter=(\d+)")
_RE_GMEAN = re.compile(r"g_mean=([\d.]+)")
_RE_GSTD = re.compile(r"g_std=([\d.]+)")


def parse_log(path: str, half_iter: bool = False):
    """Return (iters, g_means, g_stds) arrays from a single log file."""
    iters, g_means, g_stds = [], [], []
    last_iter = None

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m_iter = _RE_ITER.search(line)
            if m_iter:
                last_iter = int(m_iter.group(1))
                continue

            m_mean = _RE_GMEAN.search(line)
            m_std = _RE_GSTD.search(line)
            if m_mean and m_std and last_iter is not None:
                iters.append(last_iter // 2 if half_iter else last_iter)
                g_means.append(float(m_mean.group(1)))
                g_stds.append(float(m_std.group(1)))

    return np.array(iters), np.array(g_means), np.array(g_stds)


def smooth(y, sigma: float):
    """Gaussian smoothing (sigma in samples). Preserves length, no edge artefacts."""
    if sigma <= 0:
        return y
    return gaussian_filter1d(y, sigma=sigma, mode="nearest")


def _rolling_std(y, window: int):
    """Efficient rolling standard-deviation for confidence band."""
    c = np.cumsum(np.concatenate([[0], y]))
    c2 = np.cumsum(np.concatenate([[0], y ** 2]))
    n = np.minimum(np.arange(1, len(y) + 1), window)
    lo = np.maximum(np.arange(len(y)) - window + 1, 0)
    hi = np.arange(len(y)) + 1
    s = c[hi] - c[lo]
    s2 = c2[hi] - c2[lo]
    var = s2 / n - (s / n) ** 2
    return np.sqrt(np.clip(var, 0, None))


def _style_ax(ax):
    """Apply subtle horizontal gridlines & clean look."""
    ax.grid(axis="y", color="#e0e0e0", linewidth=0.45, linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_capstyle("round")


# ── Plotting ───────────────────────────────────────────────────────────────────
def _plot_one(metric, ylabel, logs, labels, smooth_sigma, x_as_epoch,
              iters_per_epoch, title, out_path,
              color_override=None, fill_override=None, hline=None, half_iter=False):
    """Draw a single-panel figure for one metric (g_mean or g_std)."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    _style_ax(ax)

    for idx, (log_path, label) in enumerate(zip(logs, labels)):
        iters, gm, gs = parse_log(log_path, half_iter=half_iter)
        if len(iters) == 0:
            print(f"[WARN] No g_mean/g_std found in {log_path}, skipped.")
            continue

        x = iters / iters_per_epoch if x_as_epoch else iters
        y = gm if metric == "mean" else gs
        ys = smooth(y, smooth_sigma)

        c = color_override if color_override else COLORS[idx % len(COLORS)]

        # Raw values as thin translucent line
        ax.plot(x, y, color=c, alpha=0.25, linewidth=0.6, zorder=2)
        # Smoothed curve on top
        ax.plot(x, ys, color=c, linewidth=1.8, zorder=3,
                path_effects=[pe.withStroke(linewidth=2.8, foreground="white")])

    xlabel = "Epoch" if x_as_epoch else "Iteration"
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False))
    ax.ticklabel_format(axis="x", style="plain")
    if not x_as_epoch:
        ax.set_xticks([20000, 40000, 60000, 80000, 100000, 120000, 140000])

    if hline is not None:
        ax.axhline(hline["y"], color=hline.get("color", "#888888"),
                   linewidth=1.1, linestyle="--", zorder=1)
        if hline.get("label"):
            ax.text(0.02, hline["y"] - 0.012, hline["label"],
                    transform=ax.get_yaxis_transform(),
                    color=hline.get("color", "#888888"),
                    fontsize=8.5, va="top", ha="left", style="italic")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path))
    print(f"Saved → {out_path.resolve()}")
    plt.close(fig)


def plot(logs, labels, title, smooth_sigma, x_as_epoch, iters_per_epoch, out, half_iter=False):
    """Generate two separate figures: one for g_mean, one for g_std."""
    out_p = Path(out)
    stem = out_p.stem
    suffix = out_p.suffix

    out_mean = str(out_p.with_name(f"{stem}_mean{suffix}"))
    out_std  = str(out_p.with_name(f"{stem}_std{suffix}"))

    _plot_one("mean",
              ylabel=r"$\mathbf{g}_{\mu}$",
              logs=logs, labels=labels, smooth_sigma=smooth_sigma,
              x_as_epoch=x_as_epoch, iters_per_epoch=iters_per_epoch,
              title=title, out_path=out_mean, half_iter=half_iter,
              hline={"y": 0.5, "color": "#EF0B0B", "label": "balanced ($g=0.5$)"})

    _plot_one("std",
              ylabel=r"$\mathbf{g}_{\sigma}$",
              logs=logs, labels=labels, smooth_sigma=smooth_sigma,
              x_as_epoch=x_as_epoch, iters_per_epoch=iters_per_epoch,
              title=title, out_path=out_std, half_iter=half_iter,
              color_override="#D4620A", fill_override="#f5c9a0")


# ── CLI ────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="Plot gate g_mean / g_std from training logs (publication quality)."
    )
    ap.add_argument("--log", nargs="+", required=True, help="Path(s) to log file(s)")
    ap.add_argument("--labels", nargs="+", default=None,
                    help="Legend labels (one per log). Defaults to file parent dir name.")
    ap.add_argument("--title", type=str, default=None, help="Figure title")
    ap.add_argument("--smooth", type=float, default=8.0,
                    help="Gaussian smoothing sigma (default 8, set 0 to disable)")
    ap.add_argument("--epoch", action="store_true",
                    help="Convert x-axis from iterations to epochs")
    ap.add_argument("--iters-per-epoch", type=int, default=1116,
                    help="Iterations per epoch (for --epoch conversion, default 1116)")
    ap.add_argument("--out", type=str, default=None,
                    help="Output file path (default: figures/<title>_gate.pdf)")
    ap.add_argument("--half-iter", action="store_true",
                    help="Divide iter values by 2 (for logs that record doubled iters)")
    args = ap.parse_args()

    labels = args.labels or [Path(p).resolve().parent.name for p in args.log]
    if len(labels) < len(args.log):
        labels += [f"log_{i}" for i in range(len(labels), len(args.log))]

    out = args.out
    if out is None:
        tag = (args.title or labels[0]).replace(" ", "_").lower()
        out = f"figures/{tag}_gate.pdf"

    plot(args.log, labels, args.title, args.smooth, args.epoch, args.iters_per_epoch, out,
         half_iter=args.half_iter)


if __name__ == "__main__":
    main()
