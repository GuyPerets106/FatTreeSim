"""Metric computation helpers for Fat-tree simulations."""

from __future__ import annotations

import itertools
import math
from statistics import NormalDist
from typing import Iterable, Sequence

import networkx as nx
import numpy as np
from numpy.random import Generator

from .primitives import is_host

MAX_PAIR_SAMPLES = 2048


def sample_hosts(graph: nx.Graph, n: int, rng: Generator) -> list[str]:
    """Sample ``n`` distinct host node identifiers from ``graph``."""

    hosts = [node for node, attrs in graph.nodes(data=True) if is_host(attrs)]
    if not hosts:
        raise ValueError("Graph does not contain any host nodes")
    if n >= len(hosts):
        return hosts.copy()
    selection = rng.choice(hosts, size=n, replace=False)
    return [str(node) for node in selection]


def _graph_with_operational_links(graph: nx.Graph) -> nx.Graph:
    """Create a fresh graph containing only edges marked as up."""

    up_graph = nx.Graph()
    up_graph.add_nodes_from(graph.nodes(data=True))
    up_edges = (
        (u, v, data.copy())
        for u, v, data in graph.edges(data=True)
        if data.get("up", True)
    )
    up_graph.add_edges_from(up_edges)
    return up_graph


def _largest_host_component(graph: nx.Graph, candidates: Iterable[str]) -> list[str]:
    """Return hosts in the largest connected component among ``candidates``."""

    candidate_set = set(candidates)
    if not candidate_set:
        return []

    best_hosts: list[str] = []
    for component in nx.connected_components(graph):
        component_hosts = [node for node in component if node in candidate_set]
        if len(component_hosts) > len(best_hosts):
            best_hosts = component_hosts
    return best_hosts


def avg_shortest_path_length_among_hosts(
    graph: nx.Graph,
    host_ids: Sequence[str],
    rng: Generator,
    max_pairs: int | None = None,
) -> float:
    """Estimate mean shortest-path length among ``host_ids``.

    The computation restricts to hosts residing in the largest connected component
    reachable via links whose ``up`` attribute is ``True``.
    """

    if max_pairs is not None and max_pairs <= 0:
        raise ValueError("max_pairs must be positive when provided")

    host_candidates = [node for node in host_ids if graph.nodes.get(node, {}).get("type") == "host"]
    if not host_candidates:
        return math.nan

    up_graph = _graph_with_operational_links(graph)

    # If the sampled hosts do not yield a large enough component, fall back to all hosts.
    largest_from_sample = _largest_host_component(up_graph, host_candidates)
    if len(largest_from_sample) < 2:
        all_hosts = [node for node, attrs in graph.nodes(data=True) if is_host(attrs)]
        largest_from_sample = _largest_host_component(up_graph, all_hosts)

    if len(largest_from_sample) < 2:
        return math.nan

    pairs_iter = itertools.combinations(largest_from_sample, 2)
    pair_list = list(pairs_iter)
    if not pair_list:
        return math.nan

    limit = max_pairs or MAX_PAIR_SAMPLES
    if limit < len(pair_list):
        indices = rng.choice(len(pair_list), size=limit, replace=False)
        selected_pairs = [pair_list[int(idx)] for idx in indices]
    else:
        selected_pairs = pair_list

    distance_cache: dict[str, dict[str, int]] = {}
    total = 0.0
    count = 0
    for src, dst in selected_pairs:
        if src not in distance_cache:
            distance_cache[src] = nx.single_source_shortest_path_length(up_graph, src)
        lengths = distance_cache[src]
        distance = lengths.get(dst)
        if distance is None:
            continue
        total += float(distance)
        count += 1

    if count == 0:
        return math.nan
    return total / count


def mean_confidence_interval(
    samples: Sequence[float],
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Return mean and two-sided confidence interval for ``samples``."""

    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie between 0 and 1")

    data = np.asarray(samples, dtype=float)
    data = data[~np.isnan(data)]
    if data.size == 0:
        return math.nan, math.nan, math.nan

    mean = float(np.mean(data))
    if data.size == 1:
        return mean, mean, mean

    std = float(np.std(data, ddof=1))
    sem = std / math.sqrt(data.size)
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    half_width = z * sem
    return mean, mean - half_width, mean + half_width


__all__ = [
    "sample_hosts",
    "avg_shortest_path_length_among_hosts",
    "mean_confidence_interval",
]
