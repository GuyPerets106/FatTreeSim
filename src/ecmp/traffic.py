"""Traffic flow modeling and generation.

This module provides abstractions for network traffic flows and generators
for creating reproducible traffic scenarios that demonstrate ECMP behavior.

Flow Model Justification:
We model traffic at the flow level rather than packet level for several reasons:
1. ECMP hashes on flow identifiers (5-tuple), not individual packets
2. Flow-level analysis isolates the static hashing problem from queuing dynamics
3. It directly shows capacity utilization imbalance caused by hash collisions
4. The goal is demonstrating ECMP's fundamental limitation, not full network simulation

A flow represents a continuous demand between two hosts, consuming bandwidth
on every link along its ECMP-selected path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Sequence

import numpy as np
from numpy.random import Generator


@dataclass(frozen=True)
class Flow:
    """A network flow between two hosts.
    
    Attributes:
        flow_id: Unique identifier for this flow.
        src_host: Source host node ID.
        dst_host: Destination host node ID.
        rate: Bandwidth demand in Gbps (or abstract units).
        salt: Additional entropy for ECMP hashing (simulates 5-tuple variation).
    """
    
    flow_id: int
    src_host: str
    dst_host: str
    rate: float
    salt: str = ""
    
    @property
    def flow_key(self) -> str:
        """Generate the key used for ECMP hashing."""
        return f"{self.src_host}|{self.dst_host}|{self.salt}"


@dataclass
class TrafficPattern:
    """A collection of flows representing a traffic scenario.
    
    Attributes:
        flows: List of Flow objects.
        name: Human-readable scenario name.
        description: Detailed description of the traffic pattern.
    """
    
    flows: list[Flow]
    name: str = "unnamed"
    description: str = ""
    
    @property
    def total_demand(self) -> float:
        """Total bandwidth demand across all flows."""
        return sum(f.rate for f in self.flows)
    
    @property
    def flow_count(self) -> int:
        """Number of flows in this pattern."""
        return len(self.flows)
    
    def __iter__(self) -> Iterator[Flow]:
        return iter(self.flows)


class TrafficGenerator:
    """Generator for reproducible traffic patterns.
    
    Creates traffic scenarios for demonstrating ECMP behavior:
    - Success scenario: diverse traffic with high entropy
    - Failure scenario: constrained traffic causing hash collisions
    """
    
    def __init__(self, hosts: Sequence[str], rng: Generator) -> None:
        """Initialize traffic generator.
        
        Args:
            hosts: List of all host node IDs in the topology.
            rng: NumPy random generator for reproducibility.
        """
        self.hosts = list(hosts)
        self.rng = rng
        
        if len(self.hosts) < 2:
            raise ValueError("Need at least 2 hosts for traffic generation")
    
    def generate_uniform_random(
        self,
        num_flows: int,
        rate_min: float = 0.2,
        rate_max: float = 1.0,
        name: str = "uniform_random",
    ) -> TrafficPattern:
        """Generate uniformly random traffic across all hosts.
        
        This typically results in good ECMP load balancing due to high entropy
        in source-destination pairs.
        
        Args:
            num_flows: Number of flows to generate.
            rate_min: Minimum flow rate.
            rate_max: Maximum flow rate.
            name: Pattern name.
            
        Returns:
            TrafficPattern with randomly distributed flows.
        """
        flows = []
        for i in range(num_flows):
            # Random source and destination (different hosts)
            src_idx = self.rng.integers(0, len(self.hosts))
            dst_idx = self.rng.integers(0, len(self.hosts) - 1)
            if dst_idx >= src_idx:
                dst_idx += 1
            
            src = self.hosts[src_idx]
            dst = self.hosts[dst_idx]
            rate = self.rng.uniform(rate_min, rate_max)
            
            # Use flow index as salt for additional entropy
            salt = f"flow_{i}"
            
            flows.append(Flow(
                flow_id=i,
                src_host=src,
                dst_host=dst,
                rate=rate,
                salt=salt,
            ))
        
        return TrafficPattern(
            flows=flows,
            name=name,
            description=(
                f"Uniform random traffic: {num_flows} flows, "
                f"rates [{rate_min}, {rate_max}] Gbps, "
                f"distributed across all {len(self.hosts)} hosts"
            ),
        )
    
    def generate_pod_constrained(
        self,
        num_flows: int,
        src_pods: Sequence[int],
        dst_pods: Sequence[int],
        hosts_by_pod: dict[int, list[str]],
        rate_min: float = 0.5,
        rate_max: float = 1.0,
        use_same_salt: bool = False,
        name: str = "pod_constrained",
    ) -> TrafficPattern:
        """Generate traffic constrained to specific pods.
        
        Constraining source/destination pods reduces ECMP entropy and can
        cause hash collisions, leading to link imbalance.
        
        Args:
            num_flows: Number of flows to generate.
            src_pods: Pod indices for source hosts.
            dst_pods: Pod indices for destination hosts.
            hosts_by_pod: Mapping from pod index to list of host IDs.
            rate_min: Minimum flow rate.
            rate_max: Maximum flow rate.
            use_same_salt: If True, all flows use same salt (worst-case collisions).
            name: Pattern name.
            
        Returns:
            TrafficPattern with pod-constrained flows.
        """
        src_hosts = []
        for pod in src_pods:
            src_hosts.extend(hosts_by_pod.get(pod, []))
        
        dst_hosts = []
        for pod in dst_pods:
            dst_hosts.extend(hosts_by_pod.get(pod, []))
        
        if not src_hosts or not dst_hosts:
            raise ValueError("No hosts found in specified pods")
        
        flows = []
        for i in range(num_flows):
            src = src_hosts[self.rng.integers(0, len(src_hosts))]
            dst = dst_hosts[self.rng.integers(0, len(dst_hosts))]
            
            # Ensure src != dst
            attempts = 0
            while src == dst and attempts < 100:
                dst = dst_hosts[self.rng.integers(0, len(dst_hosts))]
                attempts += 1
            
            if src == dst:
                continue  # Skip if we can't find different hosts
            
            rate = self.rng.uniform(rate_min, rate_max)
            salt = "same" if use_same_salt else f"flow_{i}"
            
            flows.append(Flow(
                flow_id=i,
                src_host=src,
                dst_host=dst,
                rate=rate,
                salt=salt,
            ))
        
        return TrafficPattern(
            flows=flows,
            name=name,
            description=(
                f"Pod-constrained traffic: {len(flows)} flows, "
                f"src pods {list(src_pods)}, dst pods {list(dst_pods)}, "
                f"rates [{rate_min}, {rate_max}] Gbps"
            ),
        )
    
    def generate_hotspot(
        self,
        num_flows: int,
        hotspot_hosts: Sequence[str],
        rate_min: float = 0.5,
        rate_max: float = 1.0,
        inbound: bool = True,
        name: str = "hotspot",
    ) -> TrafficPattern:
        """Generate traffic with hotspot destinations or sources.
        
        Many flows targeting the same hosts can cause severe imbalance
        as they may hash to the same paths.
        
        Args:
            num_flows: Number of flows to generate.
            hotspot_hosts: Hosts that are either sources or destinations.
            rate_min: Minimum flow rate.
            rate_max: Maximum flow rate.
            inbound: If True, hotspots are destinations; else sources.
            name: Pattern name.
            
        Returns:
            TrafficPattern with hotspot traffic.
        """
        other_hosts = [h for h in self.hosts if h not in hotspot_hosts]
        if not other_hosts:
            other_hosts = self.hosts.copy()
        
        flows = []
        for i in range(num_flows):
            hotspot = hotspot_hosts[self.rng.integers(0, len(hotspot_hosts))]
            other = other_hosts[self.rng.integers(0, len(other_hosts))]
            
            if inbound:
                src, dst = other, hotspot
            else:
                src, dst = hotspot, other
            
            if src == dst:
                continue
            
            rate = self.rng.uniform(rate_min, rate_max)
            
            flows.append(Flow(
                flow_id=i,
                src_host=src,
                dst_host=dst,
                rate=rate,
                salt=f"flow_{i}",
            ))
        
        return TrafficPattern(
            flows=flows,
            name=name,
            description=(
                f"Hotspot traffic: {len(flows)} flows, "
                f"{len(hotspot_hosts)} {'destination' if inbound else 'source'} hotspots, "
                f"rates [{rate_min}, {rate_max}] Gbps"
            ),
        )


def get_hosts_by_pod(hosts: Sequence[str], host_attrs: dict[str, dict]) -> dict[int, list[str]]:
    """Group hosts by their pod index.
    
    Args:
        hosts: List of host node IDs.
        host_attrs: Node attributes dict from graph.nodes[host].
        
    Returns:
        Mapping from pod index to list of host IDs.
    """
    by_pod: dict[int, list[str]] = {}
    for host in hosts:
        attrs = host_attrs.get(host, {})
        pod = attrs.get("pod")
        if pod is not None:
            by_pod.setdefault(pod, []).append(host)
    return by_pod


__all__ = ["Flow", "TrafficPattern", "TrafficGenerator", "get_hosts_by_pod"]
