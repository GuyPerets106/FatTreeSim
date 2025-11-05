"""Visualization utilities for experiment outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np


def plot_line_with_errorbars(
    x: Sequence[float],
    mean: Sequence[float],
    ci: Sequence[tuple[float, float]],
    xlabel: str,
    ylabel: str,
    title: str,
    out_path: str,
) -> None:
    """Plot a line chart with symmetric error bars and save to ``out_path``."""

    if len(x) != len(mean) or len(x) != len(ci):
        raise ValueError("x, mean, and ci sequences must share length")

    x_arr = np.asarray(x, dtype=float)
    mean_arr = np.asarray(mean, dtype=float)
    ci_arr = np.asarray(ci, dtype=float)
    lower = mean_arr - ci_arr[:, 0]
    upper = ci_arr[:, 1] - mean_arr
    yerr = np.vstack([lower, upper])

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    ax.errorbar(x_arr, mean_arr, yerr=yerr, fmt="-o", ecolor="tab:blue", capsize=4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)

    fig.savefig(out_file)
    plt.close(fig)


__all__ = ["plot_line_with_errorbars"]
