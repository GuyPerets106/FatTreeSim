"""ECMP routing implementation with stable hashing.

This module implements Equal-Cost Multi-Path (ECMP) routing using deterministic
hashing. Unlike Python's built-in hash() which is salted per process, we use
SHA-256 to ensure reproducible path selection across runs.

The ECMP implementation follows the Fat-Tree structure:
- Host -> Edge switch (unique, single path)
- Edge -> Aggregation (k/2 equal-cost choices, hash-selected)
- Aggregation -> Core (k/2 equal-cost choices for inter-pod, hash-selected)
- Core -> Aggregation -> Edge -> Host (deterministic downward path)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import networkx as nx

from ..primitives import TIER_AGG, TIER_CORE, TIER_EDGE


def stable_hash(key: str) -> int:
    """Compute a stable hash using SHA-256.
    
    Unlike Python's hash(), this is deterministic across processes and runs.
    
    Args:
        key: String to hash (typically flow identifier).
        
    Returns:
        Non-negative integer hash value.
    """
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    # Use first 8 bytes for a 64-bit integer
    return int.from_bytes(digest[:8], byteorder="big")


@dataclass(frozen=True)
class PathResult:
    """Result of ECMP path computation."""
    
    path: tuple[str, ...]  # Ordered sequence of node IDs from src to dst
    valid: bool
    error: str | None = None


class ECMPRouter:
    """ECMP router for Fat-Tree topologies.
    
    Implements static-hash-based ECMP where flows are assigned to paths
    deterministically based on their flow key (src, dst, salt).
    
    Attributes:
        graph: NetworkX graph representing the Fat-Tree topology.
        k: Fat-Tree parameter (number of ports per switch).
    """
    
    def __init__(self, graph: nx.Graph, k: int) -> None:
        """Initialize ECMP router.
        
        Args:
            graph: Fat-Tree topology graph with node attributes.
            k: Fat-Tree parameter k (must be even positive integer).
        """
        self.graph = graph
        self.k = k
        self._half_k = k // 2
        
        # Build lookup structures for efficient routing
        self._host_to_edge: dict[str, str] = {}
        self._edge_to_pod: dict[str, int] = {}
        self._agg_to_pod: dict[str, int] = {}
        self._pod_edge_switches: dict[int, list[str]] = {}
        self._pod_agg_switches: dict[int, list[str]] = {}
        self._core_switches: list[str] = []
        self._core_groups: dict[int, list[str]] = {}  # group_idx -> core switches
        self._agg_to_group_idx: dict[str, int] = {}  # agg switch -> its core group index
        
        self._build_lookup_tables()
    
    def _build_lookup_tables(self) -> None:
        """Build lookup tables from graph structure."""
        for node, attrs in self.graph.nodes(data=True):
            node_type = attrs.get("type")
            
            if node_type == "host":
                edge_id = attrs.get("edge")
                if edge_id:
                    self._host_to_edge[node] = edge_id
                    
            elif node_type == "switch":
                tier = attrs.get("tier")
                pod = attrs.get("pod")
                
                if tier == TIER_EDGE and pod is not None:
                    self._edge_to_pod[node] = pod
                    self._pod_edge_switches.setdefault(pod, []).append(node)
                    
                elif tier == TIER_AGG and pod is not None:
                    self._agg_to_pod[node] = pod
                    self._pod_agg_switches.setdefault(pod, []).append(node)
                    # Extract agg index from ID: "agg_{pod}_{idx}"
                    parts = node.split("_")
                    if len(parts) >= 3:
                        agg_idx = int(parts[2])
                        self._agg_to_group_idx[node] = agg_idx
                        
                elif tier == TIER_CORE:
                    self._core_switches.append(node)
                    # Extract group index from ID: "core_{group}_{offset}"
                    parts = node.split("_")
                    if len(parts) >= 3:
                        group_idx = int(parts[1])
                        self._core_groups.setdefault(group_idx, []).append(node)
        
        # Sort lists for determinism
        for pod in self._pod_edge_switches:
            self._pod_edge_switches[pod].sort()
        for pod in self._pod_agg_switches:
            self._pod_agg_switches[pod].sort()
        self._core_switches.sort()
        for group in self._core_groups:
            self._core_groups[group].sort()
    
    def get_host_pod(self, host_id: str) -> int | None:
        """Get the pod index for a host."""
        edge = self._host_to_edge.get(host_id)
        if edge:
            return self._edge_to_pod.get(edge)
        return None
    
    def compute_path(
        self, 
        src_host: str, 
        dst_host: str, 
        flow_salt: str = ""
    ) -> PathResult:
        """Compute ECMP path from source to destination host.
        
        Uses stable hashing to deterministically select among equal-cost paths.
        
        Args:
            src_host: Source host node ID.
            dst_host: Destination host node ID.
            flow_salt: Additional salt for hash (e.g., flow index or 5-tuple).
            
        Returns:
            PathResult with the computed path or error information.
        """
        if src_host == dst_host:
            return PathResult(path=(src_host,), valid=True)
        
        # Get edge switches
        src_edge = self._host_to_edge.get(src_host)
        dst_edge = self._host_to_edge.get(dst_host)
        
        if not src_edge or not dst_edge:
            return PathResult(
                path=(), 
                valid=False, 
                error=f"Host not found: {src_host if not src_edge else dst_host}"
            )
        
        src_pod = self._edge_to_pod.get(src_edge)
        dst_pod = self._edge_to_pod.get(dst_edge)
        
        if src_pod is None or dst_pod is None:
            return PathResult(path=(), valid=False, error="Pod not found")
        
        # Build flow key for hashing
        flow_key = f"{src_host}|{dst_host}|{flow_salt}"
        flow_hash = stable_hash(flow_key)
        
        # Case 1: Same edge switch (intra-rack)
        if src_edge == dst_edge:
            path = (src_host, src_edge, dst_host)
            return PathResult(path=path, valid=True)
        
        # Case 2: Same pod, different edge (intra-pod)
        if src_pod == dst_pod:
            # Choose aggregation switch via ECMP
            agg_switches = self._pod_agg_switches.get(src_pod, [])
            if not agg_switches:
                return PathResult(path=(), valid=False, error="No agg switches in pod")
            
            agg_idx = flow_hash % len(agg_switches)
            chosen_agg = agg_switches[agg_idx]
            
            path = (src_host, src_edge, chosen_agg, dst_edge, dst_host)
            return PathResult(path=path, valid=True)
        
        # Case 3: Different pods (inter-pod)
        # Step 1: Choose aggregation switch in source pod
        src_agg_switches = self._pod_agg_switches.get(src_pod, [])
        if not src_agg_switches:
            return PathResult(path=(), valid=False, error="No agg switches in src pod")
        
        src_agg_idx = flow_hash % len(src_agg_switches)
        chosen_src_agg = src_agg_switches[src_agg_idx]
        
        # Step 2: Choose core switch from the group connected to chosen_src_agg
        agg_group = self._agg_to_group_idx.get(chosen_src_agg, 0)
        core_group = self._core_groups.get(agg_group, [])
        if not core_group:
            return PathResult(path=(), valid=False, error="No core switches in group")
        
        # Use a different part of the hash for core selection
        core_hash = stable_hash(f"{flow_key}|core")
        core_idx = core_hash % len(core_group)
        chosen_core = core_group[core_idx]
        
        # Step 3: Deterministic path down to destination
        # Core -> dst_agg (same group index in dst pod) -> dst_edge -> dst_host
        dst_agg_switches = self._pod_agg_switches.get(dst_pod, [])
        
        # Find the aggregation switch in dst_pod that connects to chosen_core
        # In Fat-Tree, core_{g}_{*} connects to agg_{*}_{g} in each pod
        chosen_dst_agg = None
        for agg in dst_agg_switches:
            if self.graph.has_edge(chosen_core, agg):
                chosen_dst_agg = agg
                break
        
        if not chosen_dst_agg:
            return PathResult(
                path=(), 
                valid=False, 
                error=f"No path from core {chosen_core} to pod {dst_pod}"
            )
        
        path = (
            src_host, src_edge, chosen_src_agg, 
            chosen_core, 
            chosen_dst_agg, dst_edge, dst_host
        )
        return PathResult(path=path, valid=True)
    
    def get_path_links(self, path: Sequence[str]) -> list[tuple[str, str]]:
        """Extract links from a path as normalized (u, v) tuples.
        
        Links are normalized so that u < v alphabetically for consistent counting.
        
        Args:
            path: Sequence of node IDs forming a path.
            
        Returns:
            List of (u, v) tuples representing links traversed.
        """
        links = []
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            # Normalize link direction for consistent counting
            if u > v:
                u, v = v, u
            links.append((u, v))
        return links
    
    def validate_path(self, path: Sequence[str]) -> tuple[bool, str | None]:
        """Validate that a path exists in the topology.
        
        Args:
            path: Sequence of node IDs.
            
        Returns:
            Tuple of (is_valid, error_message).
        """
        if len(path) < 2:
            return True, None
        
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            if not self.graph.has_edge(u, v):
                return False, f"Edge ({u}, {v}) does not exist"
        
        return True, None
    
    def count_equal_cost_paths(self, src_host: str, dst_host: str) -> int:
        """Count the number of equal-cost shortest paths between hosts.
        
        This is useful for understanding ECMP entropy.
        
        Args:
            src_host: Source host ID.
            dst_host: Destination host ID.
            
        Returns:
            Number of equal-cost paths.
        """
        if src_host == dst_host:
            return 1
        
        src_edge = self._host_to_edge.get(src_host)
        dst_edge = self._host_to_edge.get(dst_host)
        
        if not src_edge or not dst_edge:
            return 0
        
        src_pod = self._edge_to_pod.get(src_edge)
        dst_pod = self._edge_to_pod.get(dst_edge)
        
        if src_pod is None or dst_pod is None:
            return 0
        
        # Same edge switch
        if src_edge == dst_edge:
            return 1
        
        # Same pod: k/2 aggregation choices
        if src_pod == dst_pod:
            return self._half_k
        
        # Different pods: k/2 agg choices * k/2 core choices = (k/2)^2
        return self._half_k * self._half_k


__all__ = ["ECMPRouter", "PathResult", "stable_hash"]
