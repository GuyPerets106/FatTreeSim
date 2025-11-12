"""Visualization utilities for experiment outputs."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.colors import to_hex
import numpy as np

try:  # pandas is optional outside the CLI entry point.
    import pandas as pd
except ImportError:  # pragma: no cover - handled at runtime
    pd = None  # type: ignore[assignment]

try:  # seaborn is optional for the CLI entry point as well.
    import seaborn as sns
except ImportError:  # pragma: no cover - handled at runtime
    sns = None  # type: ignore[assignment]


if TYPE_CHECKING:
    import pandas as _pd


logger = logging.getLogger(__name__)

_PNG_NAME = "overview.png"
_COLORBLIND_FALLBACK = ("#0072B2", "#E69F00", "#009E73")


def _require_pandas() -> Any:
    if pd is None:
        raise RuntimeError(
            "CSV plotting requires pandas. Install it with `pip install pandas`."
        )
    return pd


def _require_seaborn() -> Any:
    if sns is None:
        raise RuntimeError(
            "Seaborn backend unavailable. Install seaborn first via `pip install seaborn`."
        )
    return sns


def _colorblind_hex_triplet() -> tuple[str, str, str]:
    if sns is not None:
        palette = sns.color_palette("colorblind", 3)
        return tuple(to_hex(color) for color in palette)  # type: ignore[arg-type]
    return _COLORBLIND_FALLBACK


def _apply_seaborn_theme() -> dict[str, Any]:
    seaborn = _require_seaborn()
    seaborn.set_theme(context="talk", style="whitegrid", palette="colorblind")
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "axes.titlepad": 10})
    palette = seaborn.color_palette("colorblind", 3)
    return {"mean": palette[0], "reach": palette[1], "std": palette[2]}


def _annotate_pair_counts(
    ax: "Axes",
    x_vals: Sequence[float],
    y_vals: Sequence[float],
    labels: Sequence[str],
) -> None:
    for x, y, label in zip(x_vals, y_vals, labels):
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        ax.annotate(
            label,
            (x, y),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            va="bottom",
            fontsize=8,
            color="#555555",
        )


def _mark_insufficient_points(
    ax: "Axes",
    x_vals: Sequence[float],
    y_vals: Sequence[float],
    color: Any,
) -> None:
    x_arr = np.asarray(x_vals, dtype=float)
    y_arr = np.asarray(y_vals, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if not np.any(mask):
        return
    xs = x_arr[mask]
    ys = y_arr[mask]
    ax.scatter(xs, ys, marker="*", s=110, color=color, alpha=0.55, zorder=5)
    ymin, ymax = ax.get_ylim()
    span = max(ymax - ymin, 1e-6)
    note_y = ymin + 0.05 * span
    for x_val in xs:
        ax.annotate(
            "insufficient pairs",
            (x_val, note_y),
            textcoords="offset points",
            xytext=(0, -12),
            ha="center",
            va="top",
            fontsize=7,
            color="#666666",
        )


def _despine_axes(*axes: "Axes") -> None:
    for axis in axes:
        for spine_name in ("top", "right"):
            spine = axis.spines.get(spine_name)
            if spine is not None:
                spine.set_visible(False)


def _offset_right_axis(axis: "Axes", points: float = 45.0) -> None:
    spine = axis.spines.get("right")
    if spine is not None:
        spine.set_position(("outward", points))


def _load_sweep_frame(csv_path: Path) -> "_pd.DataFrame":
    pandas = _require_pandas()
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pandas.read_csv(csv_path)
    required_cols = [
        "p",
        "mean",
        "ci_low",
        "ci_high",
        "std",
        "pair_reach_rate",
        "connected_pairs",
        "total_pairs",
    ]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {', '.join(missing)}")

    subset = df[required_cols].copy()
    numeric_cols = ["p", "mean", "ci_low", "ci_high", "std", "pair_reach_rate"]
    for col in numeric_cols:
        subset[col] = pandas.to_numeric(subset[col], errors="coerce")
    for col in ("connected_pairs", "total_pairs"):
        subset[col] = (
            pandas.to_numeric(subset[col], errors="coerce").fillna(0).clip(lower=0).astype(int)
        )

    subset = subset.dropna(subset=["p", "mean", "ci_low", "ci_high"])
    if subset.empty:
        raise ValueError("No finite data points available in CSV.")

    invalid_mask = (subset["p"] < 0) | (subset["p"] > 1)
    if invalid_mask.any():
        raise ValueError("Column 'p' must contain probabilities inside [0, 1].")

    subset = subset.sort_values("p").reset_index(drop=True)
    subset["p_pct"] = subset["p"] * 100.0
    subset["err_low"] = (subset["mean"] - subset["ci_low"]).clip(lower=0.0)
    subset["err_high"] = (subset["ci_high"] - subset["mean"]).clip(lower=0.0)
    subset["std"] = subset["std"].clip(lower=0.0)
    subset["pair_reach_rate"] = subset["pair_reach_rate"].clip(lower=0.0, upper=1.0)
    subset["insufficient_pairs"] = subset["connected_pairs"] < 2
    subset["pair_ratio_label"] = subset.apply(
        lambda row: f"{int(row['connected_pairs'])}/{int(row['total_pairs'])}", axis=1
    )
    return subset


def _render_seaborn_overview(
    df: "_pd.DataFrame",
    outdir: Path,
    title: str,
) -> list[Path]:
    colors = _apply_seaborn_theme()
    outdir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(12.5, 7.5))
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[2, 1.3], hspace=0.1)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
    ax0r = ax0.twinx()
    ax1r = ax1.twinx()
    _offset_right_axis(ax0r, 45.0)
    _offset_right_axis(ax1r, 45.0)

    p_pct = df["p"].to_numpy(dtype=float) * 100.0
    mean_vals = df["mean"].to_numpy(dtype=float)
    ci_low = df["ci_low"].to_numpy(dtype=float)
    ci_high = df["ci_high"].to_numpy(dtype=float)
    reach_series = np.clip(df["pair_reach_rate"].to_numpy(dtype=float), 0.0, 1.0)
    std_series = df["std"].to_numpy(dtype=float)
    insufficient = df["insufficient_pairs"].to_numpy(dtype=bool)
    pair_labels = df["pair_ratio_label"].to_numpy()

    mean_mask = (
        ~insufficient
        & np.isfinite(mean_vals)
        & np.isfinite(ci_low)
        & np.isfinite(ci_high)
    )
    if mean_mask.any():
        ax0.plot(
            p_pct[mean_mask],
            mean_vals[mean_mask],
            marker="o",
            linewidth=2,
            color=colors["mean"],
            label="Average path length",
        )
        ax0.fill_between(
            p_pct[mean_mask],
            ci_low[mean_mask],
            ci_high[mean_mask],
            color=colors["mean"],
            alpha=0.2,
            linewidth=0,
        )
        _annotate_pair_counts(
            ax0,
            p_pct[mean_mask],
            mean_vals[mean_mask],
            pair_labels[mean_mask],
        )

    reach_mask = np.isfinite(reach_series)
    if reach_mask.any():
        ax0r.plot(
            p_pct[reach_mask],
            reach_series[reach_mask],
            marker="s",
            linewidth=2,
            linestyle="-",
            color=colors["reach"],
            label="Pair reachability",
        )

    ax0.set_ylabel("Average path length", labelpad=18)
    ax0.set_ylim(bottom=0)
    ax0.yaxis.set_major_locator(mtick.MaxNLocator(6))
    ax0r.set_ylabel("Pair reachability", labelpad=18)
    ax0r.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax0r.yaxis.set_major_locator(mtick.MaxNLocator(6))
    ax0r.set_ylim(0, 1.05)
    ax0.set_title(title)
    left_handles, left_labels = ax0.get_legend_handles_labels()
    right_handles, right_labels = ax0r.get_legend_handles_labels()
    handles_combined = left_handles + right_handles
    labels_combined = left_labels + right_labels
    if handles_combined:
        legend_top = ax0.legend(
            handles_combined,
            labels_combined,
            loc="upper left",
            frameon=True,
        )
        if legend_top:
            legend_top.get_frame().set_facecolor("white")
    plt.setp(ax0.get_xticklabels(), visible=False)

    insuff_mask = insufficient & np.isfinite(mean_vals)
    if insuff_mask.any():
        fig.canvas.draw_idle()
        _mark_insufficient_points(
            ax0,
            p_pct[insuff_mask],
            mean_vals[insuff_mask],
            colors["mean"],
        )

    if reach_mask.any():
        ax1.plot(
            p_pct[reach_mask],
            reach_series[reach_mask],
            marker="o",
            linewidth=2,
            color=colors["reach"],
            label="Pair reachability",
        )

    std_mask = np.isfinite(std_series)
    if std_mask.any():
        ax1r.plot(
            p_pct[std_mask],
            std_series[std_mask],
            marker="s",
            linewidth=2,
            linestyle="--",
            color=colors["std"],
            label="Standard deviation",
        )
    ax1.set_xlabel("Failure probability (%)")
    ax1.set_ylabel("Pair reachability", labelpad=18)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax1.yaxis.set_major_locator(mtick.MaxNLocator(6))
    ax1r.set_ylabel("Standard deviation", labelpad=18)
    ax1r.yaxis.set_major_locator(mtick.MaxNLocator(6))

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax1r.get_legend_handles_labels()
    legend = ax1.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper right",
        frameon=True,
        framealpha=0.9,
    )
    if legend:
        legend.get_frame().set_facecolor("white")

    _despine_axes(ax0, ax1)
    fig.tight_layout(pad=0.8, rect=[0.04, 0.02, 0.96, 0.98])

    png_path = outdir / _PNG_NAME
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    return [png_path]


def _import_altair() -> Any:
    try:
        import altair as alt  # type: ignore import-not-found
    except ImportError as exc:  # pragma: no cover - import guard
        raise ImportError(
            "Altair backend requires the `altair` package. Install it via `pip install altair`."
        ) from exc
    return alt


def _render_altair_overview(
    df: "_pd.DataFrame",
    outdir: Path,
    title: str,
) -> list[Path]:
    alt = _import_altair()
    alt.data_transformers.disable_max_rows()
    outdir.mkdir(parents=True, exist_ok=True)

    mean_color, reach_color, std_color = _colorblind_hex_triplet()
    tooltips = [
        alt.Tooltip("p_pct:Q", title="Failure probability (%)", format=".1f"),
        alt.Tooltip("mean:Q", title="Average path length", format=".3f"),
        alt.Tooltip("ci_low:Q", title="CI low", format=".3f"),
        alt.Tooltip("ci_high:Q", title="CI high", format=".3f"),
        alt.Tooltip("pair_reach_rate:Q", title="Pair reachability", format=".1%"),
        alt.Tooltip("std:Q", title="Std dev", format=".3f"),
        alt.Tooltip("pair_ratio_label:N", title="Connected pairs"),
    ]

    base = alt.Chart(df).properties(width=900).encode(
        x=alt.X("p_pct:Q", title="Failure probability (%)", scale=alt.Scale(zero=False))
    )

    mean_base = base.transform_filter(~alt.datum.insufficient_pairs)
    reach_base = base.transform_filter(alt.datum.pair_reach_rate != None)
    std_base = base.transform_filter(alt.datum.std != None)

    top_scale = alt.Scale(
        domain=["Average path length", "Pair reachability"],
        range=[mean_color, reach_color],
    )
    bottom_scale = alt.Scale(
        domain=["Pair reachability", "Standard deviation"],
        range=[reach_color, std_color],
    )

    mean_band = (
        mean_base.transform_calculate(lower="datum.ci_low", upper="datum.ci_high")
        .mark_area(color=mean_color, opacity=0.18)
        .encode(y=alt.Y("lower:Q", axis=None), y2="upper:Q")
    )
    mean_line = mean_base.transform_calculate(metric="'Average path length'").mark_line(
        strokeWidth=2
    ).encode(
        y=alt.Y(
            "mean:Q",
            title="Average path length",
            axis=alt.Axis(
                title="Average path length",
                orient="left",
                titlePadding=30,
                labelPadding=10,
                offset=10,
            ),
        ),
        color=alt.Color("metric:N", scale=top_scale, legend=alt.Legend(title="Top panel metrics")),
    )
    mean_points = (
        mean_base.transform_calculate(metric="'Average path length'")
        .mark_point(filled=True, size=85)
        .encode(
            y=alt.Y("mean:Q", axis=None),
            color=alt.Color("metric:N", scale=top_scale, legend=None),
            tooltip=tooltips,
        )
    )
    insuff_points = (
        base.transform_filter(alt.datum.insufficient_pairs)
        .mark_point(shape="cross", size=90, color="#666666")
        .encode(y=alt.Y("mean:Q", axis=None), tooltip=tooltips)
    )
    reach_line_top = (
        reach_base.transform_calculate(metric="'Pair reachability'")
        .mark_line(strokeWidth=2)
        .encode(
            y=alt.Y(
                "pair_reach_rate:Q",
                title="Pair reachability",
                axis=alt.Axis(
                    format="%", orient="right", titlePadding=30, labelPadding=10, offset=18
                ),
                scale=alt.Scale(domain=[0, 1]),
            ),
            color=alt.Color("metric:N", scale=top_scale, legend=None),
        )
    )
    reach_points_top = (
        reach_base.transform_calculate(metric="'Pair reachability'")
        .mark_point(size=70, shape="square")
        .encode(
            y=alt.Y("pair_reach_rate:Q", axis=None),
            color=alt.Color("metric:N", scale=top_scale, legend=None),
            tooltip=tooltips,
        )
    )

    chart_top = (
        alt.layer(
            mean_band,
            mean_line,
            mean_points,
            insuff_points,
            reach_line_top,
            reach_points_top,
        )
        .resolve_scale(y="independent", color="independent")
        .properties(height=320, title=title)
    )

    reach_bottom = (
        reach_base.transform_calculate(metric="'Pair reachability'")
        .mark_line(strokeWidth=2)
        .encode(
            y=alt.Y(
                "pair_reach_rate:Q",
                title="Pair reachability",
                axis=alt.Axis(format="%", titlePadding=24, labelPadding=10, offset=10),
                scale=alt.Scale(domain=[0, 1]),
            ),
            color=alt.Color("metric:N", scale=bottom_scale, legend=alt.Legend(title="Bottom panel metrics")),
        )
    )
    reach_points_bottom = (
        reach_base.transform_calculate(metric="'Pair reachability'")
        .mark_point(size=70)
        .encode(
            y=alt.Y("pair_reach_rate:Q", axis=None),
            color=alt.Color("metric:N", scale=bottom_scale, legend=None),
            tooltip=tooltips,
        )
    )

    std_line = std_base.transform_calculate(metric="'Standard deviation'").mark_line(
        strokeDash=[6, 4], strokeWidth=2
    ).encode(
        y=alt.Y(
            "std:Q",
            title="Standard deviation",
            axis=alt.Axis(orient="right", titlePadding=30, labelPadding=10, offset=18),
        ),
        color=alt.Color("metric:N", scale=bottom_scale, legend=None),
    )
    std_points = (
        std_base.transform_calculate(metric="'Standard deviation'")
        .mark_point(size=70, shape="square")
        .encode(
            y=alt.Y("std:Q", axis=None),
            color=alt.Color("metric:N", scale=bottom_scale, legend=None),
            tooltip=tooltips,
        )
    )

    chart_bottom = (
        alt.layer(reach_bottom, reach_points_bottom, std_line, std_points)
        .resolve_scale(y="independent", color="independent")
        .properties(height=240)
    )

    chart = alt.vconcat(chart_top, chart_bottom, spacing=16).resolve_scale(y="independent")

    outputs: list[Path] = []
    png_path = outdir / _PNG_NAME
    try:
        chart.save(
            str(png_path),
            format="png",
            engine="vl-convert",
            scale_factor=2,
        )
        outputs.append(png_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Altair PNG export failed via vl-convert (%s); falling back to seaborn.", exc
        )
        try:
            outputs.extend(_render_seaborn_overview(df, outdir, title))
        except RuntimeError as seaborn_exc:
            logger.warning("Unable to render fallback Seaborn outputs: %s", seaborn_exc)

    # Only keep PNG output when Altair succeeds.
    return outputs


def _parse_viz_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m .viz",
        description="Generate publication-ready Fat-tree sweep plots.",
    )
    parser.add_argument("--csv", required=True, help="Sweep CSV generated by `python -m .cli sweep`.")
    parser.add_argument("--outdir", required=True, help="Directory for rendered figures.")
    parser.add_argument("--title", default="k-ary Fat-tree under link failures", help="Figure title.")
    parser.add_argument(
        "--style-backend",
        choices=["seaborn", "altair"],
        default="seaborn",
        help="Visualization style backend.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_viz_arguments(argv)
    try:
        df = _load_sweep_frame(Path(args.csv))
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 1

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.style_backend == "altair":
        try:
            outputs = _render_altair_overview(df, outdir, args.title)
        except ImportError as exc:
            logger.warning("Altair backend unavailable (%s); falling back to seaborn.", exc)
        except Exception as exc:  # noqa: BLE001
            print(f"error: Altair backend failed: {exc}", file=sys.stderr)
            return 1
        else:
            for path in outputs:
                print(f"Wrote {path}")
            return 0

    try:
        outputs = _render_seaborn_overview(df, outdir, args.title)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"error: Seaborn backend failed: {exc}", file=sys.stderr)
        return 1

    for path in outputs:
        print(f"Wrote {path}")
    return 0


def plot_line_with_errorbars(
    x: Sequence[float],
    mean: Sequence[float],
    ci: Sequence[Tuple[float, float]] | np.ndarray,
    xlabel: str,
    ylabel: str,
    title: str,
    out_path: str,
    *,
    reachability: Sequence[float] | None = None,
    reach_ylabel: str = "Pair reachability",
    reach_color: str = "tab:green",
    reach_ylim: tuple[float, float] | None = (0.0, 1.05),
    connected_pairs: Sequence[float] | None = None,
    total_pairs: Sequence[float] | None = None,
) -> None:
    """Plot mean trend with confidence interval and optional reachability overlay."""

    if len(x) != len(mean) or len(x) != len(ci):
        raise ValueError("x, mean, and ci sequences must share length")

    x_raw = np.asarray(x, dtype=float)
    mean_arr = np.asarray(mean, dtype=float)
    ci_arr = np.asarray(ci, dtype=float)

    if ci_arr.ndim != 2 or ci_arr.shape[1] != 2:
        raise ValueError("ci must be an array with shape (n, 2)")

    valid_mask = ~(
        np.isnan(x_raw)
        | np.isnan(mean_arr)
        | np.isnan(ci_arr[:, 0])
        | np.isnan(ci_arr[:, 1])
    )
    if not np.any(valid_mask):
        raise ValueError("No finite data points available for plotting.")

    x_arr = x_raw[valid_mask]
    mean_arr = mean_arr[valid_mask]
    ci_arr = ci_arr[valid_mask]

    lower_all = np.clip(mean_arr - ci_arr[:, 0], a_min=0.0, a_max=None)
    upper_all = np.clip(ci_arr[:, 1] - mean_arr, a_min=0.0, a_max=None)

    reach_data: tuple[np.ndarray, np.ndarray] | None = None
    if reachability is not None:
        reach_arr = np.asarray(reachability, dtype=float)
        if reach_arr.shape != x_raw.shape:
            raise ValueError("reachability must match x length")
        reach_mask = valid_mask & ~(np.isnan(reach_arr))
        if np.any(reach_mask):
            reach_data = (x_raw[reach_mask], reach_arr[reach_mask])

    conn_data: np.ndarray | None = None
    total_data: np.ndarray | None = None
    cov_data: np.ndarray | None = None
    insuff_mask = np.zeros_like(x_arr, dtype=bool)
    if connected_pairs is not None and total_pairs is not None:
        conn_arr = np.asarray(connected_pairs, dtype=float)
        total_arr = np.asarray(total_pairs, dtype=float)
        if conn_arr.shape != x_raw.shape or total_arr.shape != x_raw.shape:
            raise ValueError("pair count sequences must match x length")
        conn_arr = conn_arr[valid_mask]
        total_arr = total_arr[valid_mask]
        conn_data = conn_arr
        total_data = total_arr
        with np.errstate(divide="ignore", invalid="ignore"):
            coverage = np.where(total_arr > 0, conn_arr / total_arr, 0.0)
        coverage = np.clip(coverage, 0.0, 1.0)
        cov_data = coverage
        insuff_mask = conn_arr < 2

    plot_mask = np.ones_like(x_arr, dtype=bool)
    if conn_data is not None:
        plot_mask &= ~insuff_mask
    if not np.any(plot_mask):
        raise ValueError("No data points with at least two connected host pairs.")

    x_plot = x_arr[plot_mask]
    mean_plot = mean_arr[plot_mask]
    ci_plot = ci_arr[plot_mask]
    lower = lower_all[plot_mask]
    upper = upper_all[plot_mask]
    yerr = np.vstack([lower, upper])

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    mean_container = ax.errorbar(
        x_plot,
        mean_plot,
        yerr=yerr,
        fmt="-o",
        ecolor="tab:blue",
        capsize=4,
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)

    legend_handles = []
    legend_labels: list[str] = []
    if hasattr(mean_container, "lines") and mean_container.lines:
        legend_handles.append(mean_container.lines[0])
        legend_labels.append(ylabel)

    if reach_data is not None:
        ax_reach = ax.twinx()
        (reach_line,) = ax_reach.plot(
            reach_data[0],
            reach_data[1],
            "-s",
            color=reach_color,
            label=reach_ylabel,
        )
        ax_reach.set_ylabel(reach_ylabel)
        if reach_ylim is not None:
            ax_reach.set_ylim(*reach_ylim)
        ax_reach.grid(False)
        legend_handles.append(reach_line)
        legend_labels.append(reach_ylabel)

    if cov_data is not None and cov_data.size:
        cov_plot = cov_data[plot_mask]
        conn_plot = conn_data[plot_mask] if conn_data is not None else None
        total_plot = total_data[plot_mask] if total_data is not None else None
        alphas = 0.2 + 0.8 * cov_plot
        ax.scatter(
            x_plot,
            mean_plot,
            s=55,
            color="tab:blue",
            alpha=alphas,
            edgecolors="black",
            linewidths=0.4,
            zorder=3,
        )
        if conn_plot is not None and total_plot is not None:
            for x_val, y_val, conn_val, total_val in zip(x_plot, mean_plot, conn_plot, total_plot):
                ax.annotate(
                    f"{int(conn_val)}/{int(total_val)}",
                    (x_val, y_val),
                    textcoords="offset points",
                    xytext=(0, 6),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#444444",
                )

    if conn_data is not None and np.any(insuff_mask):
        y_min, y_max = ax.get_ylim()
        y_text = y_min + 0.05 * (y_max - y_min)
        for x_val in x_arr[insuff_mask]:
            ax.annotate(
                "insufficient pairs",
                (x_val, y_text),
                textcoords="offset points",
                xytext=(0, -12),
                ha="center",
                va="top",
                fontsize=7,
                color="#777777",
            )

    if legend_handles:
        ax.legend(legend_handles, legend_labels, loc="best")

    fig.savefig(out_file)
    plt.close(fig)


def _prepare_line_data(
    x: Sequence[float],
    y: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    valid_mask = ~(np.isnan(x_arr) | np.isnan(y_arr))
    if not np.any(valid_mask):
        raise ValueError("No finite data points available for plotting.")
    return x_arr[valid_mask], y_arr[valid_mask]


def plot_line(
    x: Sequence[float],
    y: Sequence[float],
    xlabel: str,
    ylabel: str,
    title: str,
    out_path: str,
    *,
    marker: str = "-o",
    color: str | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    """Plot a simple line chart."""

    x_arr, y_arr = _prepare_line_data(x, y)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    ax.plot(x_arr, y_arr, marker, color=color or "tab:blue")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)

    fig.savefig(out_file)
    plt.close(fig)


def plot_summary_dashboard(
    x: Sequence[float],
    mean: Sequence[float],
    ci: Sequence[Tuple[float, float]] | np.ndarray,
    std: Sequence[float],
    reach_rate: Sequence[float],
    *,
    xlabel: str,
    mean_ylabel: str,
    reach_ylabel: str,
    std_ylabel: str,
    title: str,
    out_path: str,
) -> None:
    """Render a two-panel dashboard combining path-length statistics and reachability."""

    x_arr = np.asarray(x, dtype=float)
    mean_arr = np.asarray(mean, dtype=float)
    ci_arr = np.asarray(ci, dtype=float)
    std_arr = np.asarray(std, dtype=float)
    reach_arr = np.asarray(reach_rate, dtype=float)

    if reach_arr.shape != x_arr.shape:
        raise ValueError("reach_rate must match the length of x")

    if ci_arr.ndim != 2 or ci_arr.shape[1] != 2:
        raise ValueError("ci must be an array with shape (n, 2)")

    mean_mask = ~(
        np.isnan(x_arr)
        | np.isnan(mean_arr)
        | np.isnan(ci_arr[:, 0])
        | np.isnan(ci_arr[:, 1])
    )
    std_mask = ~(np.isnan(x_arr) | np.isnan(std_arr))
    reach_mask = ~(np.isnan(x_arr) | np.isnan(reach_arr))

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.0), sharex=True, constrained_layout=True)

    ax_mean = axes[0]
    legend_handles_top: list = []
    legend_labels_top: list[str] = []
    if np.any(mean_mask):
        lower = np.clip(mean_arr[mean_mask] - ci_arr[mean_mask, 0], a_min=0.0, a_max=None)
        upper = np.clip(ci_arr[mean_mask, 1] - mean_arr[mean_mask], a_min=0.0, a_max=None)
        yerr = np.vstack([lower, upper])
        mean_container = ax_mean.errorbar(
            x_arr[mean_mask],
            mean_arr[mean_mask],
            yerr=yerr,
            fmt="-o",
            color="tab:blue",
            ecolor="tab:blue",
            capsize=4,
        )
        if hasattr(mean_container, "lines") and mean_container.lines:
            legend_handles_top.append(mean_container.lines[0])
            legend_labels_top.append(mean_ylabel)
    else:
        ax_mean.text(
            0.5,
            0.5,
            "No finite mean data",
            transform=ax_mean.transAxes,
            ha="center",
            va="center",
        )

    reach_overlay_mask = mean_mask & reach_mask
    if np.any(reach_overlay_mask):
        ax_mean_reach = ax_mean.twinx()
        (reach_line_top,) = ax_mean_reach.plot(
            x_arr[reach_overlay_mask],
            reach_arr[reach_overlay_mask],
            "-s",
            color="tab:green",
        )
        ax_mean_reach.set_ylabel(reach_ylabel)
        ax_mean_reach.set_ylim(0.0, 1.05)
        ax_mean_reach.grid(False)
        legend_handles_top.append(reach_line_top)
        legend_labels_top.append(reach_ylabel)
    elif not np.any(mean_mask):
        # No mean data implies we already issued a placeholder message.
        pass

    if legend_handles_top:
        ax_mean.legend(legend_handles_top, legend_labels_top, loc="best")

    ax_mean.set_ylabel(mean_ylabel)
    ax_mean.set_title(title)
    ax_mean.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)

    ax_bottom = axes[1]
    handles: list = []
    labels: list[str] = []

    if np.any(reach_mask):
        (line_reach,) = ax_bottom.plot(
            x_arr[reach_mask],
            reach_arr[reach_mask],
            "-o",
            color="tab:green",
        )
        handles.append(line_reach)
        labels.append(reach_ylabel)
        ax_bottom.set_ylabel(reach_ylabel)
        ax_bottom.set_ylim(0.0, 1.05)
    else:
        ax_bottom.text(
            0.5,
            0.5,
            "No finite reachability data",
            transform=ax_bottom.transAxes,
            ha="center",
            va="center",
        )

    if np.any(std_mask):
        ax_std = ax_bottom.twinx()
        (line_std,) = ax_std.plot(
            x_arr[std_mask],
            std_arr[std_mask],
            "-s",
            color="tab:orange",
        )
        ax_std.set_ylabel(std_ylabel)
        handles.append(line_std)
        labels.append(std_ylabel)
    else:
        ax_std = None

    if handles:
        ax_bottom.legend(handles, labels, loc="best")

    ax_bottom.set_xlabel(xlabel)
    ax_bottom.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)

    fig.savefig(out_file)
    plt.close(fig)


__all__ = [
    "plot_line_with_errorbars",
    "plot_line",
    "plot_summary_dashboard",
    "main",
]


if __name__ == "__main__":
    sys.exit(main())
