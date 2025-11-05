"""Fat-tree topology construction utilities."""

from __future__ import annotations

import networkx as nx

from .primitives import (
    Host,
    Link,
    Switch,
    TIER_AGG,
    TIER_CORE,
    TIER_EDGE,
    make_host_attrs,
    make_link_attrs,
    make_switch_attrs,
)


class FatTree:
    """Construct a canonical k-ary 3-tier Fat-tree topology."""

    def __init__(self, k: int, seed: int | None = None) -> None:
        if k <= 0 or k % 2 != 0:
            raise ValueError("Fat-tree parameter k must be a positive even integer")
        self.k = k
        self.seed = seed
        self._graph: nx.Graph | None = None

    def build(self) -> nx.Graph:
        """Build and return the canonical k-ary Fat-tree graph."""

        graph = nx.Graph()
        half_k = self.k // 2

        # Core switches organized into groups.
        core_groups: dict[int, list[str]] = {}
        for group_idx in range(half_k):
            group: list[str] = []
            for offset in range(half_k):
                core_id = f"core_{group_idx}_{offset}"
                switch = Switch(id=core_id, tier=TIER_CORE, k=self.k)
                graph.add_node(core_id, **make_switch_attrs(switch))
                group.append(core_id)
            core_groups[group_idx] = group

        pod_agg_ids: list[list[str]] = []

        for pod in range(self.k):
            edge_ids: list[str] = []
            agg_ids: list[str] = []

            for edge_idx in range(half_k):
                edge_id = f"edge_{pod}_{edge_idx}"
                edge_switch = Switch(id=edge_id, tier=TIER_EDGE, k=self.k)
                graph.add_node(edge_id, **make_switch_attrs(edge_switch, pod=pod))
                edge_ids.append(edge_id)

                for host_idx in range(half_k):
                    host_id = f"host_{pod}_{edge_idx}_{host_idx}"
                    host = Host(id=host_id, pod=pod, edge_id=edge_id)
                    graph.add_node(host_id, **make_host_attrs(host))
                    link = Link(u=edge_id, v=host_id)
                    graph.add_edge(edge_id, host_id, **make_link_attrs(link))

            for agg_idx in range(half_k):
                agg_id = f"agg_{pod}_{agg_idx}"
                agg_switch = Switch(id=agg_id, tier=TIER_AGG, k=self.k)
                graph.add_node(agg_id, **make_switch_attrs(agg_switch, pod=pod))
                agg_ids.append(agg_id)

            for edge_id in edge_ids:
                for agg_id in agg_ids:
                    link = Link(u=edge_id, v=agg_id)
                    graph.add_edge(edge_id, agg_id, **make_link_attrs(link))

            pod_agg_ids.append(agg_ids)

        for agg_ids in pod_agg_ids:
            for agg_idx, agg_id in enumerate(agg_ids):
                core_group = core_groups[agg_idx]
                for core_id in core_group:
                    link = Link(u=agg_id, v=core_id)
                    graph.add_edge(agg_id, core_id, **make_link_attrs(link))

        self._graph = graph
        return graph

    @property
    def graph(self) -> nx.Graph:
        """Return the built topology graph."""

        self._ensure_built()
        assert self._graph is not None  # for type-checkers
        return self._graph

    def _ensure_built(self) -> None:
        if self._graph is None:
            raise RuntimeError("Topology has not been built yet")

    @property
    def host_count(self) -> int:
        """Count hosts in the topology."""

        return sum(1 for _, data in self.graph.nodes(data=True) if data.get("type") == "host")

    def switch_count_by_tier(self, tier: str) -> int:
        """Count switches for a specific tier."""

        return sum(
            1
            for _, data in self.graph.nodes(data=True)
            if data.get("type") == "switch" and data.get("tier") == tier
        )

    @property
    def edge_switch_count(self) -> int:
        return self.switch_count_by_tier(TIER_EDGE)

    @property
    def agg_switch_count(self) -> int:
        return self.switch_count_by_tier(TIER_AGG)

    @property
    def core_switch_count(self) -> int:
        return self.switch_count_by_tier(TIER_CORE)

    @property
    def link_count(self) -> int:
        return self.graph.number_of_edges()

    def graph_view_up(self) -> nx.Graph:
        """Return a view containing only links that are currently up."""

        graph = self.graph

        def edge_filter(u: str, v: str) -> bool:
            return graph[u][v].get("up", True)

        return nx.subgraph_view(graph, filter_edge=edge_filter)


__all__ = ["FatTree"]
