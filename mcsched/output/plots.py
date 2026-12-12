# created by Dr. Lalatendu Behera
"""Optional PNG previews with matplotlib (skipped if matplotlib is missing)."""

from __future__ import annotations

import os
from typing import Dict, List, Sequence, Tuple

COLORS = {"EVD": "tab:blue", "MC-Flex": "tab:red", "EDF-AD": "tab:orange",
          "EDF-VD": "tab:green", "EDF-AD-E": "tab:purple", "Ekberg-Yi": "tab:purple"}


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:
        return None


def line_png(path: str, series: Dict[str, List[Tuple[float, float]]], xlabel: str,
             ylabel: str, title: str = "") -> str | None:
    plt = _plt()
    if plt is None:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for name, pts in series.items():
        xs, ys = zip(*pts) if pts else ([], [])
        ax.plot(xs, ys, marker="o", ms=3, label=name, color=COLORS.get(name))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def panels_png(path: str, panels: Sequence[Tuple[str, Dict]], xlabel: str, ylabel: str,
               per_row: int = 3) -> str | None:
    plt = _plt()
    if plt is None:
        return None
    rows = (len(panels) + per_row - 1) // per_row
    fig, axes = plt.subplots(rows, per_row, figsize=(4 * per_row, 3.1 * rows), squeeze=False)
    for ax, (title, series) in zip(axes.flat, panels):
        for name, pts in series.items():
            xs, ys = zip(*pts) if pts else ([], [])
            ax.plot(xs, ys, marker="o", ms=2.5, label=name, color=COLORS.get(name))
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
