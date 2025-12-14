"""Analysis utilities for ECMP load distribution.

This module computes per-link utilization and summary metrics to evaluate
ECMP performance under different traffic scenarios.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .routing import ECMPRouter
from .traffic import Flow, TrafficPattern


@dataclass
class LinkLoad:
    """Load information for a single link."""
    
    link: tuple[str, str]
    load: float  # Total offered load in Gbps
    capacity: float  # Link capacity in Gbps
    
    @property
    def utilization(self) -> float:
        """Utilization ratio (load / capacity)."""
        if self.capacity <= 0:
            return float("inf") if self.load > 0 else 0.0
        return self.load / self.capacity


@dataclass
class ScenarioMetrics:
    """Summary metrics for a traffic scenario.
    
    Attributes:
        name: Scenario name.
        num_flows: Number of flows.
        total_demand: Sum of all flow rates.
        num_links: Number of links in topology.
        num_links_used: Number of links carrying traffic.
        max_utilization: Highest link utilization.
        min_utilization: Lowest link utilization (among used links).
        mean_utilization: Average utilization across all links.
        std_utilization: Standard deviation of utilization.
        cv_utilization: Coefficient of variation (std / mean).
        fraction_overloaded: Fraction of links with utilization > 1.0.
        fraction_underutilized: Fraction of links with utilization < 0.2.
        p90_utilization: 90th percentile utilization.
        p99_utilization: 99th percentile utilization.
        total_capacity: Sum of all link capacities.
        aggregate_load: Sum of all link loads.
        bisection_bandwidth: Theoretical bisection bandwidth.
    """
    
    name: str
    num_flows: int
    total_demand: float
    num_links: int
    num_links_used: int
    max_utilization: float
    min_utilization: float
    mean_utilization: float
    std_utilization: float
    cv_utilization: float
    fraction_overloaded: float
    fraction_underutilized: float
    p90_utilization: float
    p99_utilization: float
    total_capacity: float
    aggregate_load: float
    bisection_bandwidth: float = 0.0
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)
    
    def save_json(self, path: Path | str) -> None:
        """Save metrics to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def summary_table(self) -> str:
        """Generate a formatted summary table."""
        lines = [
            f"{'='*60}",
            f"Scenario: {self.name}",
            f"{'='*60}",
            f"{'Flows':<30} {self.num_flows:>10}",
            f"{'Total Demand (Gbps)':<30} {self.total_demand:>10.2f}",
            f"{'Links (total/used)':<30} {self.num_links:>5}/{self.num_links_used:<4}",
            f"{'-'*60}",
            f"{'Max Utilization':<30} {self.max_utilization:>10.3f}",
            f"{'Mean Utilization':<30} {self.mean_utilization:>10.3f}",
            f"{'Std Utilization':<30} {self.std_utilization:>10.3f}",
            f"{'CV (std/mean)':<30} {self.cv_utilization:>10.3f}",
            f"{'-'*60}",
            f"{'P90 Utilization':<30} {self.p90_utilization:>10.3f}",
            f"{'P99 Utilization':<30} {self.p99_utilization:>10.3f}",
            f"{'Fraction Overloaded (>1.0)':<30} {self.fraction_overloaded:>10.3f}",
            f"{'Fraction Underutilized (<0.2)':<30} {self.fraction_underutilized:>10.3f}",
            f"{'='*60}",
        ]
        return "\n".join(lines)


class LinkLoadAnalyzer:
    """Analyzer for computing link loads under ECMP routing.
    
    Given a traffic pattern and ECMP router, computes the load on each link
    and derives summary metrics.
    """
    
    def __init__(
        self, 
        router: ECMPRouter, 
        default_capacity: float = 1.0
    ) -> None:
        """Initialize analyzer.
        
        Args:
            router: ECMP router instance.
            default_capacity: Default link capacity in Gbps (or units).
        """
        self.router = router
        self.default_capacity = default_capacity
        
        # Initialize link loads to zero
        self._link_loads: dict[tuple[str, str], float] = {}
        self._link_capacities: dict[tuple[str, str], float] = {}
        
        # Pre-populate all links from topology
        for u, v, data in router.graph.edges(data=True):
            link = (min(u, v), max(u, v))  # Normalize
            self._link_loads[link] = 0.0
            self._link_capacities[link] = data.get("capacity", default_capacity)
    
    def reset(self) -> None:
        """Reset all link loads to zero."""
        for link in self._link_loads:
            self._link_loads[link] = 0.0
    
    def route_flow(self, flow: Flow) -> list[tuple[str, str]] | None:
        """Route a single flow and add its load to links.
        
        Args:
            flow: Flow to route.
            
        Returns:
            List of links traversed, or None if routing failed.
        """
        result = self.router.compute_path(
            flow.src_host, 
            flow.dst_host, 
            flow.salt
        )
        
        if not result.valid:
            return None
        
        links = self.router.get_path_links(result.path)
        for link in links:
            self._link_loads[link] = self._link_loads.get(link, 0.0) + flow.rate
        
        return links
    
    def route_traffic(self, traffic: TrafficPattern) -> int:
        """Route all flows in a traffic pattern.
        
        Args:
            traffic: Traffic pattern to route.
            
        Returns:
            Number of successfully routed flows.
        """
        self.reset()
        successful = 0
        
        for flow in traffic:
            if self.route_flow(flow) is not None:
                successful += 1
        
        return successful
    
    def get_link_loads(self) -> list[LinkLoad]:
        """Get load information for all links.
        
        Returns:
            List of LinkLoad objects sorted by link ID.
        """
        loads = []
        for link in sorted(self._link_loads.keys()):
            loads.append(LinkLoad(
                link=link,
                load=self._link_loads[link],
                capacity=self._link_capacities.get(link, self.default_capacity),
            ))
        return loads
    
    def get_utilization_array(self) -> np.ndarray:
        """Get array of link utilizations.
        
        Returns:
            NumPy array of utilization values for all links.
        """
        utils = []
        for link in sorted(self._link_loads.keys()):
            load = self._link_loads[link]
            cap = self._link_capacities.get(link, self.default_capacity)
            util = load / cap if cap > 0 else (float("inf") if load > 0 else 0.0)
            utils.append(util)
        return np.array(utils)
    
    def compute_metrics(
        self, 
        traffic: TrafficPattern,
        k: int | None = None,
    ) -> ScenarioMetrics:
        """Compute summary metrics for the current load distribution.
        
        Args:
            traffic: Traffic pattern that was routed.
            k: Fat-tree parameter (for bisection bandwidth calculation).
            
        Returns:
            ScenarioMetrics with all computed statistics.
        """
        utils = self.get_utilization_array()
        loads = np.array([self._link_loads[link] for link in sorted(self._link_loads.keys())])
        caps = np.array([
            self._link_capacities.get(link, self.default_capacity) 
            for link in sorted(self._link_loads.keys())
        ])
        
        num_links = len(utils)
        num_used = int(np.sum(loads > 0))
        
        # Handle edge cases
        if num_links == 0:
            return ScenarioMetrics(
                name=traffic.name,
                num_flows=traffic.flow_count,
                total_demand=traffic.total_demand,
                num_links=0,
                num_links_used=0,
                max_utilization=0.0,
                min_utilization=0.0,
                mean_utilization=0.0,
                std_utilization=0.0,
                cv_utilization=0.0,
                fraction_overloaded=0.0,
                fraction_underutilized=1.0,
                p90_utilization=0.0,
                p99_utilization=0.0,
                total_capacity=0.0,
                aggregate_load=0.0,
            )
        
        max_util = float(np.max(utils))
        min_util = float(np.min(utils[loads > 0])) if num_used > 0 else 0.0
        mean_util = float(np.mean(utils))
        std_util = float(np.std(utils))
        cv_util = std_util / mean_util if mean_util > 0 else 0.0
        
        fraction_over = float(np.mean(utils > 1.0))
        fraction_under = float(np.mean(utils < 0.2))
        
        p90 = float(np.percentile(utils, 90))
        p99 = float(np.percentile(utils, 99))
        
        total_cap = float(np.sum(caps))
        total_load = float(np.sum(loads))
        
        # Bisection bandwidth for k-ary fat-tree: (k^3 / 4) * link_bw / 2
        # But we express as: (k/2)^2 * k * default_capacity (core-agg links)
        bisection = 0.0
        if k is not None:
            # Number of core switches * ports each = (k/2)^2 * k
            # Each core switch has k downlinks, total bisection = (k/2)^2 * k * cap
            # Actually, bisection bandwidth = (k^3/4) * link_bandwidth / 2 for full duplex
            bisection = ((k ** 3) / 4) * self.default_capacity
        
        return ScenarioMetrics(
            name=traffic.name,
            num_flows=traffic.flow_count,
            total_demand=traffic.total_demand,
            num_links=num_links,
            num_links_used=num_used,
            max_utilization=max_util,
            min_utilization=min_util,
            mean_utilization=mean_util,
            std_utilization=std_util,
            cv_utilization=cv_util,
            fraction_overloaded=fraction_over,
            fraction_underutilized=fraction_under,
            p90_utilization=p90,
            p99_utilization=p99,
            total_capacity=total_cap,
            aggregate_load=total_load,
            bisection_bandwidth=bisection,
        )
    
    def get_utilization_by_layer(self) -> dict[str, np.ndarray]:
        """Get utilization arrays grouped by link layer.
        
        Returns:
            Dictionary with keys 'host_edge', 'edge_agg', 'agg_core' mapping
            to utilization arrays.
        """
        host_edge = []
        edge_agg = []
        agg_core = []
        
        for link in sorted(self._link_loads.keys()):
            u, v = link
            load = self._link_loads[link]
            cap = self._link_capacities.get(link, self.default_capacity)
            util = load / cap if cap > 0 else 0.0
            
            # Classify link by node types
            u_type = self.router.graph.nodes[u].get("type", "")
            v_type = self.router.graph.nodes[v].get("type", "")
            u_tier = self.router.graph.nodes[u].get("tier", "")
            v_tier = self.router.graph.nodes[v].get("tier", "")
            
            if "host" in (u_type, v_type):
                host_edge.append(util)
            elif "edge" in (u_tier, v_tier) and "agg" in (u_tier, v_tier):
                edge_agg.append(util)
            elif "agg" in (u_tier, v_tier) and "core" in (u_tier, v_tier):
                agg_core.append(util)
        
        return {
            "host_edge": np.array(host_edge),
            "edge_agg": np.array(edge_agg),
            "agg_core": np.array(agg_core),
        }


def is_scenario_failure(
    metrics: ScenarioMetrics,
    max_util_threshold: float = 1.3,
    overloaded_threshold: float = 0.02,
    underutilized_threshold: float = 0.3,
) -> bool:
    """Check if a scenario exhibits ECMP failure characteristics.
    
    Args:
        metrics: Computed scenario metrics.
        max_util_threshold: Max utilization must exceed this.
        overloaded_threshold: Fraction overloaded must exceed this.
        underutilized_threshold: Fraction underutilized must exceed this.
        
    Returns:
        True if scenario shows clear ECMP failure.
    """
    return (
        metrics.max_utilization >= max_util_threshold
        and metrics.fraction_overloaded >= overloaded_threshold
        and metrics.fraction_underutilized >= underutilized_threshold
    )


__all__ = [
    "LinkLoad",
    "ScenarioMetrics", 
    "LinkLoadAnalyzer",
    "is_scenario_failure",
]
