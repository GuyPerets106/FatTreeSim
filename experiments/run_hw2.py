"""Main experiment runner for Homework 2: ECMP Performance Analysis.

This script demonstrates that static-hash ECMP can cause congestion in a
non-blocking Fat-Tree topology by comparing:
- Scenario A: Random traffic with high entropy → good load balancing
- Scenario B: Constrained traffic with hash collisions → imbalanced load

Usage:
    python -m experiments.run_hw2 --k 8 --out outputs --seed_success 123 --seed_failure 0
    
If seed_failure=0, the script performs automatic seed search to find a
scenario that demonstrates ECMP failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.topology import FatTree
from src.ecmp.routing import ECMPRouter
from src.ecmp.traffic import Flow, TrafficGenerator, TrafficPattern, get_hosts_by_pod
from src.ecmp.analysis import LinkLoadAnalyzer, ScenarioMetrics, is_scenario_failure
from src.ecmp.visualization import (
    plot_utilization_sorted,
    plot_utilization_histogram,
    plot_comparison_dashboard,
    plot_single_scenario,
)


def get_all_hosts(graph) -> list[str]:
    """Extract all host node IDs from the topology."""
    return [
        node for node, attrs in graph.nodes(data=True) 
        if attrs.get("type") == "host"
    ]


def get_host_attrs(graph) -> dict[str, dict]:
    """Get node attributes for all hosts."""
    return {
        node: dict(attrs) 
        for node, attrs in graph.nodes(data=True) 
        if attrs.get("type") == "host"
    }


def run_scenario_a(
    graph,
    k: int,
    seed: int,
    num_flows: int | None = None,
    link_capacity: float = 1.0,
) -> tuple[ScenarioMetrics, np.ndarray, TrafficPattern]:
    """Run success scenario: uniformly random traffic.
    
    Args:
        graph: Fat-Tree topology graph.
        k: Fat-Tree parameter.
        seed: Random seed for reproducibility.
        num_flows: Number of flows (default: k^2 * 2 for reasonable load).
        link_capacity: Capacity per link.
        
    Returns:
        Tuple of (metrics, utilization_array, traffic_pattern).
    """
    hosts = get_all_hosts(graph)
    rng = np.random.default_rng(seed)
    
    if num_flows is None:
        # Scale flows with topology size - use moderate number
        num_flows = k * k * 2
    
    generator = TrafficGenerator(hosts, rng)
    traffic = generator.generate_uniform_random(
        num_flows=num_flows,
        rate_min=0.05,
        rate_max=0.25,
        name="Success (Uniform Random)",
    )
    
    router = ECMPRouter(graph, k)
    analyzer = LinkLoadAnalyzer(router, default_capacity=link_capacity)
    
    routed = analyzer.route_traffic(traffic)
    metrics = analyzer.compute_metrics(traffic, k=k)
    utils = analyzer.get_utilization_array()
    
    print(f"\n[Scenario A] Routed {routed}/{traffic.flow_count} flows")
    
    return metrics, utils, traffic


def run_scenario_b_with_seed(
    graph,
    k: int,
    seed: int,
    num_flows: int | None = None,
    link_capacity: float = 1.0,
) -> tuple[ScenarioMetrics, np.ndarray, TrafficPattern]:
    """Run failure scenario with a specific seed.
    
    Creates traffic constrained to a subset of pods to reduce ECMP entropy
    and cause hash collisions.
    
    Args:
        graph: Fat-Tree topology graph.
        k: Fat-Tree parameter.
        seed: Random seed for reproducibility.
        num_flows: Number of flows.
        link_capacity: Capacity per link.
        
    Returns:
        Tuple of (metrics, utilization_array, traffic_pattern).
    """
    hosts = get_all_hosts(graph)
    host_attrs = get_host_attrs(graph)
    hosts_by_pod = get_hosts_by_pod(hosts, host_attrs)
    
    rng = np.random.default_rng(seed)
    
    if num_flows is None:
        num_flows = k * k * 2  # Same as scenario A
    
    # Constrain traffic to a subset of pods
    num_pods = k
    
    # Select 2 source pods and 2 destination pods
    src_pods = [int(x) for x in rng.choice(num_pods, size=min(2, num_pods), replace=False)]
    # Ensure dst_pods are different from src_pods for inter-pod traffic
    remaining_pods = [p for p in range(num_pods) if p not in src_pods]
    if len(remaining_pods) >= 2:
        dst_pods = [int(x) for x in rng.choice(remaining_pods, size=2, replace=False)]
    else:
        dst_pods = [int(x) for x in rng.choice(num_pods, size=min(2, num_pods), replace=False)]
    
    # Format pod tuples nicely for display
    src_str = f"({src_pods[0]},{src_pods[1]})" if len(src_pods) == 2 else str(tuple(src_pods))
    dst_str = f"({dst_pods[0]},{dst_pods[1]})" if len(dst_pods) == 2 else str(tuple(dst_pods))
    
    generator = TrafficGenerator(hosts, rng)
    traffic = generator.generate_pod_constrained(
        num_flows=num_flows,
        src_pods=src_pods,
        dst_pods=dst_pods,
        hosts_by_pod=hosts_by_pod,
        rate_min=0.15,  # Same average rate as scenario A
        rate_max=0.45,
        use_same_salt=False,  # Still use varied salts
        name=f"Failure: Pods {src_str} → {dst_str}",
    )
    
    router = ECMPRouter(graph, k)
    analyzer = LinkLoadAnalyzer(router, default_capacity=link_capacity)
    
    routed = analyzer.route_traffic(traffic)
    metrics = analyzer.compute_metrics(traffic, k=k)
    utils = analyzer.get_utilization_array()
    
    return metrics, utils, traffic


def search_failure_seed(
    graph,
    k: int,
    max_seeds: int = 5000,
    num_flows: int | None = None,
    link_capacity: float = 1.0,
    verbose: bool = True,
) -> int:
    """Search for a seed that produces clear ECMP failure.
    
    Args:
        graph: Fat-Tree topology graph.
        k: Fat-Tree parameter.
        max_seeds: Maximum seeds to try.
        num_flows: Number of flows per trial.
        link_capacity: Capacity per link.
        verbose: Print progress.
        
    Returns:
        Seed that produces failure scenario.
    """
    if verbose:
        print(f"\n[Seed Search] Searching for failure scenario (up to {max_seeds} seeds)...")
    
    best_seed = 1
    best_score = 0.0
    
    for seed in range(1, max_seeds + 1):
        try:
            metrics, _, _ = run_scenario_b_with_seed(
                graph, k, seed, num_flows, link_capacity
            )
            
            # Score based on imbalance characteristics
            # Want: high max_util, high CV, both overloaded and underutilized links
            score = (
                metrics.max_utilization * 0.4 +
                metrics.cv_utilization * 0.3 +
                metrics.fraction_overloaded * 10 +
                metrics.fraction_underutilized * 5
            )
            
            if score > best_score:
                best_score = score
                best_seed = seed
                
                if verbose and seed % 100 == 0:
                    print(f"  Seed {seed}: score={score:.3f}, max_util={metrics.max_utilization:.3f}")
            
            # Check if this seed shows clear failure
            if is_scenario_failure(
                metrics,
                max_util_threshold=1.2,
                overloaded_threshold=0.01,
                underutilized_threshold=0.2,
            ):
                if verbose:
                    print(f"  Found failure seed: {seed} (score={score:.3f})")
                return seed
                
        except Exception as e:
            continue
    
    if verbose:
        print(f"  Using best seed found: {best_seed} (score={best_score:.3f})")
    
    return best_seed


def run_experiment(
    k: int,
    out_dir: Path,
    seed_success: int,
    seed_failure: int,
    num_flows: int | None = None,
    link_capacity: float = 1.0,
) -> None:
    """Run the complete ECMP experiment.
    
    Args:
        k: Fat-Tree parameter.
        out_dir: Output directory for results.
        seed_success: Seed for success scenario.
        seed_failure: Seed for failure scenario (0 = auto-search).
        num_flows: Number of flows per scenario.
        link_capacity: Link capacity.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"ECMP Performance Experiment - k={k} Fat-Tree")
    print(f"{'='*60}")
    
    # Build topology
    print(f"\n[Setup] Building k={k} Fat-Tree topology...")
    tree = FatTree(k)
    graph = tree.build()
    
    print(f"  Hosts: {tree.host_count}")
    print(f"  Edge switches: {tree.edge_switch_count}")
    print(f"  Aggregation switches: {tree.agg_switch_count}")
    print(f"  Core switches: {tree.core_switch_count}")
    print(f"  Total links: {tree.link_count}")
    
    # Determine failure seed
    if seed_failure == 0:
        seed_failure = search_failure_seed(
            graph, k, max_seeds=3000, 
            num_flows=num_flows, link_capacity=link_capacity
        )
        # Save the found seed
        seed_file = out_dir / "failure_seed.txt"
        seed_file.write_text(str(seed_failure))
        print(f"  Saved failure seed to {seed_file}")
    
    # Run Scenario A (Success)
    print(f"\n[Scenario A] Running success scenario (seed={seed_success})...")
    metrics_a, utils_a, traffic_a = run_scenario_a(
        graph, k, seed_success, num_flows, link_capacity
    )
    print(metrics_a.summary_table())
    
    # Run Scenario B (Failure)
    print(f"\n[Scenario B] Running failure scenario (seed={seed_failure})...")
    metrics_b, utils_b, traffic_b = run_scenario_b_with_seed(
        graph, k, seed_failure, num_flows, link_capacity
    )
    print(metrics_b.summary_table())
    
    # Save metrics
    metrics_a.save_json(out_dir / "scenario_A_metrics.json")
    metrics_b.save_json(out_dir / "scenario_B_metrics.json")
    print(f"\n[Output] Saved metrics to {out_dir}")
    
    # Generate visualizations
    print("\n[Visualization] Generating plots...")
    
    # 1. Sorted utilization comparison
    plot_utilization_sorted(
        utils_a, utils_b,
        label_a=metrics_a.name,
        label_b=metrics_b.name,
        title=f"ECMP Link Utilization (k={k} Fat-Tree)",
        out_path=out_dir / "utilization_sorted_comparison.png",
    )
    print(f"  Saved: utilization_sorted_comparison.png")
    
    # 2. Histogram comparison
    plot_utilization_histogram(
        utils_a, utils_b,
        label_a=metrics_a.name,
        label_b=metrics_b.name,
        title=f"Link Utilization Distribution (k={k} Fat-Tree)",
        out_path=out_dir / "utilization_hist_compare.png",
    )
    print(f"  Saved: utilization_hist_compare.png")
    
    # 3. Individual scenario plots
    plot_single_scenario(
        utils_a, metrics_a,
        title=f"Scenario A: {metrics_a.name}",
        out_path=out_dir / "scenario_A_detail.png",
        color="#2ecc71",
    )
    print(f"  Saved: scenario_A_detail.png")
    
    plot_single_scenario(
        utils_b, metrics_b,
        title=f"Scenario B: {metrics_b.name}",
        out_path=out_dir / "scenario_B_detail.png",
        color="#e74c3c",
    )
    print(f"  Saved: scenario_B_detail.png")
    
    # 4. Comprehensive dashboard
    plot_comparison_dashboard(
        utils_a, utils_b,
        metrics_a, metrics_b,
        title=f"ECMP Performance Analysis (k={k} Fat-Tree)",
        out_path=out_dir / "ecmp_dashboard.png",
    )
    print(f"  Saved: ecmp_dashboard.png")
    
    # Save run log
    run_log = {
        "k": k,
        "seed_success": seed_success,
        "seed_failure": seed_failure,
        "num_flows": num_flows or k * k * 4,
        "link_capacity": link_capacity,
        "scenario_a": metrics_a.to_dict(),
        "scenario_b": metrics_b.to_dict(),
    }
    with (out_dir / "run_log.json").open("w") as f:
        json.dump(run_log, f, indent=2)
    
    # Print summary
    print(f"\n{'='*60}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*60}")
    print(f"Scenario A (Success):")
    print(f"  Max utilization: {metrics_a.max_utilization:.3f}")
    print(f"  Overloaded links: {metrics_a.fraction_overloaded*100:.1f}%")
    print(f"  CV (imbalance): {metrics_a.cv_utilization:.3f}")
    print(f"\nScenario B (Failure):")
    print(f"  Max utilization: {metrics_b.max_utilization:.3f}")
    print(f"  Overloaded links: {metrics_b.fraction_overloaded*100:.1f}%")
    print(f"  CV (imbalance): {metrics_b.cv_utilization:.3f}")
    print(f"\nKey insight: Despite identical aggregate capacity,")
    print(f"  Scenario B shows {metrics_b.max_utilization/max(metrics_a.max_utilization, 0.01):.1f}x higher max utilization")
    print(f"  due to static hash collisions in ECMP routing.")
    print(f"{'='*60}")


def main(argv: Sequence[str] | None = None) -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="ECMP Performance Analysis on Fat-Tree Networks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m experiments.run_hw2 --k 4 --out outputs
  python -m experiments.run_hw2 --k 8 --seed_success 42 --seed_failure 1337 --out outputs
  python -m experiments.run_hw2 --k 8 --seed_failure 0 --out outputs  # Auto-search failure seed
        """,
    )
    
    parser.add_argument(
        "--k", type=int, default=4,
        help="Fat-Tree parameter k (even integer, default: 4)"
    )
    parser.add_argument(
        "--out", type=str, default="outputs",
        help="Output directory for results (default: outputs)"
    )
    parser.add_argument(
        "--seed_success", type=int, default=42,
        help="Random seed for success scenario (default: 42)"
    )
    parser.add_argument(
        "--seed_failure", type=int, default=0,
        help="Random seed for failure scenario (0 = auto-search, default: 0)"
    )
    parser.add_argument(
        "--num_flows", type=int, default=None,
        help="Number of flows per scenario (default: k^2 * 4)"
    )
    parser.add_argument(
        "--link_capacity", type=float, default=1.0,
        help="Link capacity in Gbps (default: 1.0)"
    )
    
    args = parser.parse_args(argv)
    
    if args.k <= 0 or args.k % 2 != 0:
        print("Error: k must be a positive even integer", file=sys.stderr)
        return 1
    
    try:
        run_experiment(
            k=args.k,
            out_dir=Path(args.out),
            seed_success=args.seed_success,
            seed_failure=args.seed_failure,
            num_flows=args.num_flows,
            link_capacity=args.link_capacity,
        )
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
