"""Command-line interface for Fat-tree topology generation and experiments."""

from __future__ import annotations

import argparse
import csv
import math
import pickle
import sys
from pathlib import Path
from typing import Sequence

import networkx as nx
import numpy as np

from .failures import inject_link_failures
from .metrics import (
    avg_shortest_path_length_among_hosts,
    mean_confidence_interval,
    sample_hosts,
)
from .topology import FatTree
from .viz import plot_line_with_errorbars


def _parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="fat-tree", description="Fat-tree experimentation toolkit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="Build and serialize a k-ary Fat-tree topology")
    build.add_argument("--k", type=int, required=True, help="Fat-tree parameter k (even integer)")
    build.add_argument("--seed", type=int, default=None, help="Optional seed for reproducibility")
    build.add_argument("--out", required=True, help="Output path for the pickled NetworkX graph")

    sweep = subparsers.add_parser("sweep", help="Run failure probability sweep for a metric")
    sweep.add_argument("--k", type=int, required=True, help="Fat-tree parameter k (even integer)")
    sweep.add_argument("--metric", choices=["avg_path_len"], required=True, help="Metric to evaluate")
    sweep.add_argument("--fail_grid", type=float, nargs="+", required=True, help="Failure probabilities or percentages")
    sweep.add_argument("--trials", type=int, required=True, help="Number of trials per grid point")
    sweep.add_argument("--pairs_per_trial", type=int, required=True, help="Number of host pairs sampled per trial")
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


def _normalize_fail_grid(values: Sequence[float]) -> list[float]:
    probs = list(values)
    if all(0.0 <= v <= 1.0 for v in probs):
        return probs
    if all(0.0 <= v <= 100.0 for v in probs):
        return [v / 100.0 for v in probs]
    raise ValueError("Failure grid values must be in [0, 1] or percentage form [0, 100]")


def _handle_build(args: argparse.Namespace) -> None:
    tree = FatTree(args.k, seed=args.seed)
    graph = tree.build()
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("wb") as fh:
        pickle.dump(graph, fh)
    print(f"Built k={args.k} Fat-tree with {tree.host_count} hosts and {tree.link_count} links -> {out_file}")


def _run_metric(
    graph: nx.Graph,
    metric_name: str,
    pairs_per_trial: int,
    rng: np.random.Generator,
) -> float:
    total_hosts = [node for node, attrs in graph.nodes(data=True) if attrs.get("type") == "host"]
    if len(total_hosts) < 2:
        return math.nan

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
        measurements: list[float] = []
        for _ in range(args.trials):
            tree = FatTree(args.k, seed=args.seed)
            graph = tree.build()
            trial_seed = int(base_rng.integers(0, 2**63 - 1))
            trial_rng = np.random.default_rng(trial_seed)
            inject_link_failures(graph, p, trial_rng)
            value = _run_metric(graph, args.metric, args.pairs_per_trial, trial_rng)
            measurements.append(value)

        clean = [v for v in measurements if not math.isnan(v)]
        if clean:
            mean, ci_low, ci_high = mean_confidence_interval(clean)
            std = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
        else:
            mean = ci_low = ci_high = float("nan")
            std = float("nan")

        rows.append(
            {
                "failure_prob": p,
                "mean": mean,
                "std": std,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "num_trials": args.trials,
                "num_successful_trials": len(clean),
            }
        )

        print(
            f"p={p:.3f} -> mean={mean:.3f} std={std:.3f} "
            f"({len(clean)}/{args.trials} successful)"
        )

    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "failure_prob",
        "mean",
        "std",
        "ci_low",
        "ci_high",
        "num_trials",
        "num_successful_trials",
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

    x_vals: list[float] = []
    means: list[float] = []
    cis: list[tuple[float, float]] = []

    with csv_path.open("r", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            x_vals.append(float(row["failure_prob"]))
            mean = float(row["mean"])
            ci_low = float(row["ci_low"])
            ci_high = float(row["ci_high"])
            means.append(mean)
            cis.append((ci_low, ci_high))

    if not x_vals:
        raise ValueError("CSV file is empty or missing required columns")

    plot_line_with_errorbars(
        x_vals,
        means,
        cis,
        xlabel="Failure probability",
        ylabel="Average host-to-host path length",
        title=args.title,
        out_path=args.out,
    )
    print(f"Plot written to {args.out}")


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
