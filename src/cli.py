"""Command-line interface for Fat-tree topology generation and experiments."""

from __future__ import annotations

import argparse
import csv
import math
import pickle
import sys
import textwrap
from pathlib import Path
from typing import Sequence

import networkx as nx
import numpy as np

from .failures import inject_link_failures
from .metrics import (
    PairwisePathSample,
    avg_shortest_path_length_among_hosts,
    sample_hosts,
    summarize_path_length_trials,
)
from .topology import FatTree
from .viz import plot_line, plot_line_with_errorbars, plot_summary_dashboard


def _parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="fat-tree", description="Fat-tree experimentation toolkit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser(
        "build",
        help="Build and serialize a k-ary Fat-tree topology",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Construct a Fat-tree and optionally apply random link failures before serialization.",
        epilog=textwrap.dedent(
            """\
            Example:
              python -m .cli build --k 8 --seed 42 --fail_pct 5 --out out/tree.pkl
            """
        ),
    )
    build.add_argument("--k", type=int, required=True, help="Fat-tree parameter k (even integer)")
    build.add_argument("--seed", type=int, default=None, help="Optional seed for reproducibility")
    build.add_argument(
        "--fail_pct",
        type=float,
        default=None,
        help="Optional link failure rate; accepts 0–1 probability or 0–100 percentage.",
    )
    build.add_argument("--out", required=True, help="Output path for the pickled NetworkX graph")

    sweep = subparsers.add_parser(
        "sweep",
        help="Run failure probability sweep for a metric",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Evaluate metrics over a grid of failure probabilities or percentages.",
        epilog=textwrap.dedent(
            """\
            Example:
              python -m .cli sweep --k 8 --fail_grid 0,1,5,10,20 --trials 5 --pairs 500 --out out/sweep.csv --metric avg_path_len
            """
        ),
    )
    sweep.add_argument("--k", type=int, required=True, help="Fat-tree parameter k (even integer)")
    sweep.add_argument("--metric", choices=["avg_path_len"], required=True, help="Metric to evaluate")
    sweep.add_argument(
        "--fail_grid",
        type=str,
        nargs="+",
        required=True,
        help="Failure probabilities or percentages; accepts 0–1 or 0–100 values.",
    )
    sweep.add_argument("--trials", type=int, required=True, help="Number of trials per grid point")
    sweep.add_argument(
        "--pairs_per_trial",
        "--pairs",
        dest="pairs_per_trial",
        type=int,
        required=True,
        help="Number of host pairs sampled per trial.",
    )
    sweep.add_argument("--seed", type=int, default=None, help="Base random seed")
    sweep.add_argument("--out", required=True, help="Output CSV path for aggregated results")

    plot = subparsers.add_parser("plot", help="Plot a CSV sweep result")
    plot.add_argument("--csv", required=True, help="Input CSV with sweep results")
    plot.add_argument("--out", required=True, help="Output image path (PNG or SVG)")
    plot.add_argument("--title", default="Fat-tree metric sweep", help="Plot title")

    return parser.parse_args(argv)


def _hosts_needed_for_pairs(pair_target: int) -> int:
    if pair_target <= 1:
        return 2
    return max(2, math.ceil((1.0 + math.sqrt(1.0 + 8.0 * pair_target)) / 2.0))


def _normalize_single_fail(value: float | None) -> float | None:
    """Normalize a failure probability/percentage into [0, 1]."""

    if value is None:
        return None
    if 0.0 <= value <= 1.0:
        return value
    if 1.0 < value <= 100.0:
        return value / 100.0
    raise ValueError("Failure rate must lie in [0, 1] or [0, 100]")


def _normalize_fail_grid(values: Sequence[float | str]) -> list[float]:
    normalized: list[float] = []
    for raw in values:
        if isinstance(raw, str):
            parts = [part.strip() for part in raw.split(",") if part.strip()]
            if not parts:
                raise ValueError("Empty failure grid token encountered")
            for part in parts:
                normalized_value = _normalize_single_fail(float(part))
                assert normalized_value is not None
                normalized.append(normalized_value)
        else:
            normalized_value = _normalize_single_fail(float(raw))
            assert normalized_value is not None
            normalized.append(normalized_value)
    if not normalized:
        raise ValueError("Failure grid cannot be empty")
    return normalized


def _handle_build(args: argparse.Namespace) -> None:
    tree = FatTree(args.k, seed=args.seed)
    graph = tree.build()
    fail_prob = _normalize_single_fail(getattr(args, "fail_pct", None))
    failure_note = ""
    if fail_prob is not None and fail_prob > 0.0:
        fail_rng = np.random.default_rng(args.seed)
        inject_link_failures(graph, fail_prob, fail_rng)
        failure_note = f" (≈{fail_prob * 100:.1f}% failures applied)"
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("wb") as fh:
        pickle.dump(graph, fh)
    print(
        f"Built k={args.k} Fat-tree with {tree.host_count} hosts and {tree.link_count} links{failure_note} -> {out_file}"
    )


def _run_metric(
    graph: nx.Graph,
    metric_name: str,
    pairs_per_trial: int,
    rng: np.random.Generator,
) -> PairwisePathSample:
    total_hosts = [node for node, attrs in graph.nodes(data=True) if attrs.get("type") == "host"]
    if len(total_hosts) < 2:
        return PairwisePathSample(mean=math.nan, connected_pairs=0, total_pairs=0)

    needed = _hosts_needed_for_pairs(pairs_per_trial)
    sample_size = min(len(total_hosts), max(needed, min(len(total_hosts), pairs_per_trial * 2)))
    sampled_hosts = sample_hosts(graph, sample_size, rng)

    if metric_name == "avg_path_len":
        return avg_shortest_path_length_among_hosts(graph, sampled_hosts, rng, max_pairs=pairs_per_trial)
    raise ValueError(f"Unsupported metric '{metric_name}'")


def _handle_sweep(args: argparse.Namespace) -> None:
    if args.trials <= 0:
        raise ValueError("--trials must be positive")
    if args.pairs_per_trial <= 0:
        raise ValueError("--pairs_per_trial must be positive")

    fail_probs = _normalize_fail_grid(args.fail_grid)
    base_rng = np.random.default_rng(args.seed)

    rows = []
    for p in fail_probs:
        trial_results: list[PairwisePathSample] = []
        for _ in range(args.trials):
            tree = FatTree(args.k, seed=args.seed)
            graph = tree.build()
            trial_seed = int(base_rng.integers(0, 2**63 - 1))
            trial_rng = np.random.default_rng(trial_seed)
            inject_link_failures(graph, p, trial_rng)
            result = _run_metric(graph, args.metric, args.pairs_per_trial, trial_rng)
            trial_results.append(result)

        summary = summarize_path_length_trials(
            [res.mean for res in trial_results],
            connected_pairs=sum(res.connected_pairs for res in trial_results),
            total_pairs=sum(res.total_pairs for res in trial_results),
        )
        successful_trials = sum(math.isfinite(res.mean) for res in trial_results)

        rows.append(
            {
                "p": p,
                "mean": summary.mean,
                "ci_low": summary.ci_low,
                "ci_high": summary.ci_high,
                "std": summary.std,
                "pair_reach_rate": summary.pair_reach_rate,
                "connected_pairs": summary.connected_pairs,
                "total_pairs": summary.total_pairs,
                "trials": args.trials,
                "pairs": args.pairs_per_trial,
                "seed": "" if args.seed is None else args.seed,
                "successful_trials": successful_trials,
                "k": args.k,
            }
        )

        reach_repr = (
            f"{summary.pair_reach_rate:.3f}" if math.isfinite(summary.pair_reach_rate) else "nan"
        )
        mean_repr = f"{summary.mean:.3f}" if math.isfinite(summary.mean) else "nan"
        std_repr = f"{summary.std:.3f}" if math.isfinite(summary.std) else "nan"
        print(
            f"p={p:.3f} ({p * 100:.1f}%) -> mean={mean_repr} std={std_repr} "
            f"reach={reach_repr} ({successful_trials}/{args.trials} trials)"
        )

    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "p",
        "mean",
        "ci_low",
        "ci_high",
        "std",
        "pair_reach_rate",
        "connected_pairs",
        "total_pairs",
        "trials",
        "pairs",
        "seed",
        "successful_trials",
        "k",
    ]
    with out_file.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Results saved to {out_file}")


def _handle_plot(args: argparse.Namespace) -> None:
    csv_path = Path(args.csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    def _parse_float(value: str | None) -> float:
        if value is None:
            return float("nan")
        text = value.strip()
        if not text:
            return float("nan")
        return float(text)

    def _parse_int(value: str | None) -> int:
        if value is None:
            return 0
        text = value.strip()
        if not text:
            return 0
        try:
            return int(text)
        except ValueError:
            return 0

    records: list[dict[str, float]] = []

    with csv_path.open("r", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            failure_prob = _parse_float(row.get("p") or row.get("failure_prob"))
            mean = _parse_float(row.get("mean"))
            std = _parse_float(row.get("std"))
            ci_low = _parse_float(row.get("ci_low"))
            ci_high = _parse_float(row.get("ci_high"))
            reach_rate = _parse_float(row.get("pair_reach_rate"))
            connected_pairs = _parse_int(row.get("connected_pairs"))
            total_pairs = _parse_int(row.get("total_pairs"))
            records.append(
                {
                    "p": failure_prob,
                    "mean": mean,
                    "std": std,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "reach_rate": reach_rate,
                    "connected_pairs": connected_pairs,
                    "total_pairs": total_pairs,
                }
            )

    if not records:
        raise ValueError("CSV file is empty or missing required columns")

    x_vals = np.array([row["p"] for row in records], dtype=float)
    mean_vals = np.array([row["mean"] for row in records], dtype=float)
    std_vals = np.array([row["std"] for row in records], dtype=float)
    ci_bounds = np.column_stack(
        ([row["ci_low"] for row in records], [row["ci_high"] for row in records])
    )
    reach_rates = np.array(
        [row["reach_rate"] for row in records],
        dtype=float,
    )
    connected_counts = np.array([row["connected_pairs"] for row in records], dtype=float)
    total_counts = np.array([row["total_pairs"] for row in records], dtype=float)

    main_out = Path(args.out)
    main_out.parent.mkdir(parents=True, exist_ok=True)

    try:
        plot_line_with_errorbars(
            x_vals,
            mean_vals,
            ci_bounds,
            xlabel="Failure probability",
            ylabel="Average host-to-host path length",
            title=args.title,
            out_path=str(main_out),
            reachability=reach_rates,
            reach_ylabel="Pair reachability",
            connected_pairs=connected_counts,
            total_pairs=total_counts,
        )
        print(f"Mean plot written to {main_out}")
    except ValueError as exc:
        print(f"warning: {exc}; skipping mean plot", file=sys.stderr)

    std_out = main_out.with_stem(main_out.stem + "_std")
    try:
        plot_line(
            x_vals,
            std_vals,
            xlabel="Failure probability",
            ylabel="Standard deviation",
            title=f"{args.title} – std dev",
            out_path=str(std_out),
            color="tab:orange",
        )
        print(f"Std-dev plot written to {std_out}")
    except ValueError as exc:
        print(f"warning: {exc}; skipping std-dev plot", file=sys.stderr)

    reach_out = main_out.with_stem(main_out.stem + "_reach")
    try:
        plot_line(
            x_vals,
            reach_rates,
            xlabel="Failure probability",
            ylabel="Pair reachability",
            title=f"{args.title} – pair reachability",
            out_path=str(reach_out),
            color="tab:green",
            ylim=(0.0, 1.05),
        )
        print(f"Reachability plot written to {reach_out}")
    except ValueError as exc:
        print(f"warning: {exc}; skipping reachability plot", file=sys.stderr)

    summary_out = main_out.with_stem(main_out.stem + "_summary")
    try:
        plot_summary_dashboard(
            x_vals,
            mean_vals,
            ci_bounds,
            std_vals,
            reach_rates,
            xlabel="Failure probability",
            mean_ylabel="Average host-to-host path length",
            reach_ylabel="Pair reachability",
            std_ylabel="Standard deviation",
            title=f"{args.title} overview",
            out_path=str(summary_out),
        )
        print(f"Dashboard plot written to {summary_out}")
    except ValueError as exc:
        print(f"warning: {exc}; skipping dashboard plot", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_arguments(argv)
    try:
        if args.command == "build":
            _handle_build(args)
        elif args.command == "sweep":
            _handle_sweep(args)
        elif args.command == "plot":
            _handle_plot(args)
        else:
            raise ValueError(f"Unknown command '{args.command}'")
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
