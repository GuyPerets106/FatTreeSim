"""Visualization utilities for ECMP analysis results.

This module provides plotting functions to visualize link utilization
distributions and compare success vs failure scenarios.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from .analysis import ScenarioMetrics


def plot_utilization_sorted(
    utils_a: np.ndarray,
    utils_b: np.ndarray,
    label_a: str = "Scenario A (Success)",
    label_b: str = "Scenario B (Failure)",
    title: str = "Link Utilization Distribution (Sorted)",
    out_path: str | Path | None = None,
    figsize: tuple[float, float] = (10, 6),
) -> plt.Figure:
    """Plot sorted utilization curves for two scenarios.
    
    Args:
        utils_a: Utilization array for scenario A.
        utils_b: Utilization array for scenario B.
        label_a: Label for scenario A.
        label_b: Label for scenario B.
        title: Plot title.
        out_path: If provided, save figure to this path.
        figsize: Figure size in inches.
        
    Returns:
        Matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Sort utilizations in descending order
    sorted_a = np.sort(utils_a)[::-1]
    sorted_b = np.sort(utils_b)[::-1]
    
    x_a = np.arange(len(sorted_a)) / len(sorted_a) * 100
    x_b = np.arange(len(sorted_b)) / len(sorted_b) * 100
    
    ax.plot(x_a, sorted_a, label=label_a, linewidth=2, color="#2ecc71")
    ax.plot(x_b, sorted_b, label=label_b, linewidth=2, color="#e74c3c")
    
    # Add overload threshold line
    ax.axhline(y=1.0, color="#95a5a6", linestyle="--", linewidth=1.5, 
               label="Capacity (util=1.0)")
    
    ax.set_xlabel("Link Rank (percentile)", fontsize=12)
    ax.set_ylabel("Utilization", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, max(sorted_a.max(), sorted_b.max()) * 1.1)
    
    plt.tight_layout()
    
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    
    return fig


def plot_utilization_histogram(
    utils_a: np.ndarray,
    utils_b: np.ndarray,
    label_a: str = "Scenario A (Success)",
    label_b: str = "Scenario B (Failure)",
    title: str = "Link Utilization Histogram",
    out_path: str | Path | None = None,
    figsize: tuple[float, float] = (10, 6),
    bins: int = 30,
) -> plt.Figure:
    """Plot histograms comparing utilization distributions.
    
    Args:
        utils_a: Utilization array for scenario A.
        utils_b: Utilization array for scenario B.
        label_a: Label for scenario A.
        label_b: Label for scenario B.
        title: Plot title.
        out_path: If provided, save figure to this path.
        figsize: Figure size in inches.
        bins: Number of histogram bins.
        
    Returns:
        Matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    max_val = max(utils_a.max(), utils_b.max())
    bin_edges = np.linspace(0, max_val * 1.1, bins + 1)
    
    ax.hist(utils_a, bins=bin_edges, alpha=0.6, label=label_a, 
            color="#2ecc71", edgecolor="white")
    ax.hist(utils_b, bins=bin_edges, alpha=0.6, label=label_b, 
            color="#e74c3c", edgecolor="white")
    
    # Add overload threshold line
    ax.axvline(x=1.0, color="#34495e", linestyle="--", linewidth=2, 
               label="Capacity (util=1.0)")
    
    ax.set_xlabel("Utilization", fontsize=12)
    ax.set_ylabel("Number of Links", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    
    return fig


def plot_utilization_by_layer(
    by_layer_a: dict[str, np.ndarray],
    by_layer_b: dict[str, np.ndarray],
    title: str = "Utilization by Network Layer",
    out_path: str | Path | None = None,
    figsize: tuple[float, float] = (12, 8),
) -> plt.Figure:
    """Plot utilization statistics grouped by network layer.
    
    Args:
        by_layer_a: Layer utilizations for scenario A.
        by_layer_b: Layer utilizations for scenario B.
        title: Plot title.
        out_path: If provided, save figure to this path.
        figsize: Figure size in inches.
        
    Returns:
        Matplotlib Figure object.
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    
    layers = ["host_edge", "edge_agg", "agg_core"]
    layer_names = ["Host-Edge", "Edge-Agg", "Agg-Core"]
    colors = {"a": "#2ecc71", "b": "#e74c3c"}
    
    for idx, (layer, name) in enumerate(zip(layers, layer_names)):
        ax_a = axes[0, idx]
        ax_b = axes[1, idx]
        
        utils_a = by_layer_a.get(layer, np.array([]))
        utils_b = by_layer_b.get(layer, np.array([]))
        
        if len(utils_a) > 0:
            sorted_a = np.sort(utils_a)[::-1]
            x_a = np.arange(len(sorted_a))
            ax_a.bar(x_a, sorted_a, color=colors["a"], alpha=0.7)
            ax_a.axhline(y=1.0, color="#95a5a6", linestyle="--", linewidth=1)
            ax_a.set_title(f"{name} (Success)", fontsize=10)
            ax_a.set_ylabel("Utilization")
        
        if len(utils_b) > 0:
            sorted_b = np.sort(utils_b)[::-1]
            x_b = np.arange(len(sorted_b))
            ax_b.bar(x_b, sorted_b, color=colors["b"], alpha=0.7)
            ax_b.axhline(y=1.0, color="#95a5a6", linestyle="--", linewidth=1)
            ax_b.set_title(f"{name} (Failure)", fontsize=10)
            ax_b.set_xlabel("Link Index")
            ax_b.set_ylabel("Utilization")
    
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    
    return fig


def plot_single_scenario(
    utils: np.ndarray,
    metrics: ScenarioMetrics,
    title: str = "Link Utilization",
    out_path: str | Path | None = None,
    figsize: tuple[float, float] = (10, 6),
    color: str = "#3498db",
) -> plt.Figure:
    """Plot utilization for a single scenario with statistics.
    
    Args:
        utils: Utilization array.
        metrics: Scenario metrics for annotation.
        title: Plot title.
        out_path: If provided, save figure to this path.
        figsize: Figure size in inches.
        color: Bar/line color.
        
    Returns:
        Matplotlib Figure object.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Left: Sorted utilization curve
    sorted_utils = np.sort(utils)[::-1]
    x = np.arange(len(sorted_utils))
    ax1.fill_between(x, sorted_utils, alpha=0.3, color=color)
    ax1.plot(x, sorted_utils, color=color, linewidth=2)
    ax1.axhline(y=1.0, color="#e74c3c", linestyle="--", linewidth=1.5, 
                label="Capacity")
    ax1.set_xlabel("Link Rank", fontsize=11)
    ax1.set_ylabel("Utilization", fontsize=11)
    ax1.set_title("Sorted Utilization", fontsize=12)
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)
    
    # Right: Histogram
    ax2.hist(utils, bins=25, color=color, alpha=0.7, edgecolor="white")
    ax2.axvline(x=1.0, color="#e74c3c", linestyle="--", linewidth=2, 
                label="Capacity")
    ax2.set_xlabel("Utilization", fontsize=11)
    ax2.set_ylabel("Count", fontsize=11)
    ax2.set_title("Utilization Distribution", fontsize=12)
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3, axis="y")
    
    # Add stats annotation
    stats_text = (
        f"Max: {metrics.max_utilization:.2f}\n"
        f"Mean: {metrics.mean_utilization:.2f}\n"
        f"Std: {metrics.std_utilization:.2f}\n"
        f"CV: {metrics.cv_utilization:.2f}\n"
        f"Overloaded: {metrics.fraction_overloaded*100:.1f}%"
    )
    ax2.text(0.98, 0.98, stats_text, transform=ax2.transAxes, 
             verticalalignment="top", horizontalalignment="right",
             fontsize=9, family="monospace",
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    
    return fig


def plot_comparison_dashboard(
    utils_a: np.ndarray,
    utils_b: np.ndarray,
    metrics_a: ScenarioMetrics,
    metrics_b: ScenarioMetrics,
    title: str = "ECMP Performance Comparison",
    out_path: str | Path | None = None,
    figsize: tuple[float, float] = (14, 10),
) -> plt.Figure:
    """Create a comprehensive dashboard comparing two scenarios.
    
    Args:
        utils_a: Utilization array for scenario A (success).
        utils_b: Utilization array for scenario B (failure).
        metrics_a: Metrics for scenario A.
        metrics_b: Metrics for scenario B.
        title: Dashboard title.
        out_path: If provided, save figure to this path.
        figsize: Figure size in inches.
        
    Returns:
        Matplotlib Figure object.
    """
    fig = plt.figure(figsize=figsize)
    
    # Create grid
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 1, 0.8], hspace=0.3, wspace=0.3)
    
    ax_sorted = fig.add_subplot(gs[0, :])
    ax_hist_a = fig.add_subplot(gs[1, 0])
    ax_hist_b = fig.add_subplot(gs[1, 1])
    ax_metrics = fig.add_subplot(gs[2, :])
    
    # Top: Sorted comparison
    sorted_a = np.sort(utils_a)[::-1]
    sorted_b = np.sort(utils_b)[::-1]
    x_a = np.arange(len(sorted_a)) / len(sorted_a) * 100
    x_b = np.arange(len(sorted_b)) / len(sorted_b) * 100
    
    ax_sorted.plot(x_a, sorted_a, label=f"{metrics_a.name}", 
                   linewidth=2.5, color="#2ecc71")
    ax_sorted.plot(x_b, sorted_b, label=f"{metrics_b.name}", 
                   linewidth=2.5, color="#e74c3c")
    ax_sorted.axhline(y=1.0, color="#7f8c8d", linestyle="--", linewidth=1.5,
                      label="Capacity Limit")
    ax_sorted.fill_between(x_b, sorted_b, 1.0, where=(sorted_b > 1.0),
                           alpha=0.3, color="#e74c3c", label="Overloaded")
    ax_sorted.set_xlabel("Link Rank (percentile)", fontsize=11)
    ax_sorted.set_ylabel("Utilization", fontsize=11)
    ax_sorted.set_title("Sorted Link Utilization Comparison", fontsize=12, fontweight="bold")
    ax_sorted.legend(loc="upper right", fontsize=9)
    ax_sorted.grid(True, alpha=0.3)
    ax_sorted.set_xlim(0, 100)
    
    # Middle: Histograms
    max_util = max(utils_a.max(), utils_b.max())
    bins = np.linspace(0, max_util * 1.1, 25)
    
    ax_hist_a.hist(utils_a, bins=bins, color="#2ecc71", alpha=0.7, edgecolor="white")
    ax_hist_a.axvline(x=1.0, color="#e74c3c", linestyle="--", linewidth=2)
    ax_hist_a.set_xlabel("Utilization", fontsize=10)
    ax_hist_a.set_ylabel("Link Count", fontsize=10)
    ax_hist_a.set_title(f"Scenario A: {metrics_a.name}", fontsize=11)
    ax_hist_a.grid(True, alpha=0.3, axis="y")
    
    ax_hist_b.hist(utils_b, bins=bins, color="#e74c3c", alpha=0.7, edgecolor="white")
    ax_hist_b.axvline(x=1.0, color="#e74c3c", linestyle="--", linewidth=2)
    ax_hist_b.set_xlabel("Utilization", fontsize=10)
    ax_hist_b.set_ylabel("Link Count", fontsize=10)
    ax_hist_b.set_title(f"Scenario B: {metrics_b.name}", fontsize=11)
    ax_hist_b.grid(True, alpha=0.3, axis="y")
    
    # Bottom: Metrics comparison table
    ax_metrics.axis("off")
    
    metrics_data = [
        ["Metric", "Scenario A (Success)", "Scenario B (Failure)"],
        ["Flows", f"{metrics_a.num_flows}", f"{metrics_b.num_flows}"],
        ["Total Demand", f"{metrics_a.total_demand:.1f} Gbps", f"{metrics_b.total_demand:.1f} Gbps"],
        ["Max Utilization", f"{metrics_a.max_utilization:.3f}", f"{metrics_b.max_utilization:.3f}"],
        ["Mean Utilization", f"{metrics_a.mean_utilization:.3f}", f"{metrics_b.mean_utilization:.3f}"],
        ["Std Deviation", f"{metrics_a.std_utilization:.3f}", f"{metrics_b.std_utilization:.3f}"],
        ["CV (std/mean)", f"{metrics_a.cv_utilization:.3f}", f"{metrics_b.cv_utilization:.3f}"],
        ["% Overloaded", f"{metrics_a.fraction_overloaded*100:.1f}%", f"{metrics_b.fraction_overloaded*100:.1f}%"],
        ["% Underutilized", f"{metrics_a.fraction_underutilized*100:.1f}%", f"{metrics_b.fraction_underutilized*100:.1f}%"],
    ]
    
    table = ax_metrics.table(
        cellText=metrics_data,
        loc="center",
        cellLoc="center",
        colWidths=[0.35, 0.325, 0.325],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    
    # Style header row
    for j in range(3):
        table[(0, j)].set_facecolor("#34495e")
        table[(0, j)].set_text_props(color="white", fontweight="bold")
    
    # Highlight problematic values in failure scenario
    for i in range(1, len(metrics_data)):
        table[(i, 2)].set_facecolor("#fadbd8" if i in [3, 7] else "white")
    
    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.98)
    
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    
    return fig


__all__ = [
    "plot_utilization_sorted",
    "plot_utilization_histogram",
    "plot_utilization_by_layer",
    "plot_single_scenario",
    "plot_comparison_dashboard",
]
