"""Metric computation helpers for Fat-tree simulations."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Sequence

import networkx as nx
import numpy as np
from numpy.random import Generator

from .primitives import is_host

MAX_PAIR_SAMPLES = 2048


@dataclass(frozen=True)
class PairwisePathSample:
    """Outcome of sampling host-to-host shortest paths within a single trial."""

    mean: float
    connected_pairs: int
    total_pairs: int

    @property
    def pair_reach_rate(self) -> float:
        """Share of sampled host pairs that were connected."""

        if self.total_pairs == 0:
            return math.nan
        return self.connected_pairs / self.total_pairs


@dataclass(frozen=True)
class PathLengthStats:
    """Aggregated statistics over multiple ``PairwisePathSample`` results."""

    mean: float
    ci_low: float
    ci_high: float
    std: float
    connected_pairs: int
    total_pairs: int
    pair_reach_rate: float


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


def avg_shortest_path_length_among_hosts(
    graph: nx.Graph,
    host_ids: Sequence[str],
    rng: Generator,
    max_pairs: int | None = None,
) -> PairwisePathSample:
    """Estimate mean shortest-path length among ``host_ids``.

    Host pairs are sampled uniformly from ``host_ids`` (optionally capped by
    ``max_pairs``). Distances are computed on the graph induced by operational
    links only. The returned sample reports the arithmetic mean across connected
    pairs, the number of connected pairs, and the total sampled pairs. ``mean`` is
    ``NaN`` when no connected pairs are observed.
    """

    if max_pairs is not None and max_pairs <= 0:
        raise ValueError("max_pairs must be positive when provided")

    host_candidates = [node for node in host_ids if graph.nodes.get(node, {}).get("type") == "host"]
    if len(host_candidates) < 2:
        return PairwisePathSample(mean=math.nan, connected_pairs=0, total_pairs=0)

    up_graph = _graph_with_operational_links(graph)

    pairs_iter = itertools.combinations(host_candidates, 2)
    pair_list = list(pairs_iter)
    if not pair_list:
        return PairwisePathSample(mean=math.nan, connected_pairs=0, total_pairs=0)

    limit = max_pairs or MAX_PAIR_SAMPLES
    if limit < len(pair_list):
        indices = rng.choice(len(pair_list), size=limit, replace=False)
        selected_pairs = [pair_list[int(idx)] for idx in indices]
    else:
        selected_pairs = pair_list

    total_pairs = len(selected_pairs)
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
        return PairwisePathSample(mean=math.nan, connected_pairs=0, total_pairs=total_pairs)
    return PairwisePathSample(mean=total / count, connected_pairs=count, total_pairs=total_pairs)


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


def summarize_path_length_trials(
    samples: Sequence[float],
    connected_pairs: int,
    total_pairs: int,
    *,
    confidence: float = 0.95,
) -> PathLengthStats:
    """Summarize trial-level averages and connectivity information.

    Args:
        samples: Iterable of per-trial mean path lengths (may include NaNs).
        connected_pairs: Total number of sampled host pairs that were connected.
        total_pairs: Total number of sampled host pairs considered.
        confidence: Confidence level for the interval reported around the mean.

    Returns:
        PathLengthStats with NaNs for mean-related fields when no connected samples
        exist or when there are insufficient connected samples to form an interval.
    """

    if connected_pairs < 0 or total_pairs < 0:
        raise ValueError("pair counts must be non-negative")

    sample_array = np.asarray(samples, dtype=float)
    finite = sample_array[np.isfinite(sample_array)]

    if finite.size == 0:
        mean = float("nan")
    else:
        mean = float(np.mean(finite))

    if finite.size >= 2:
        std = float(np.std(finite, ddof=1))
        _, ci_low, ci_high = mean_confidence_interval(finite, confidence)
    elif finite.size == 1:
        std = float("nan")
        ci_low = ci_high = float("nan")
    else:
        std = float("nan")
        ci_low = ci_high = float("nan")

    reach_rate = (
        connected_pairs / total_pairs if total_pairs > 0 else float("nan")
    )

    return PathLengthStats(
        mean=mean,
        ci_low=ci_low,
        ci_high=ci_high,
        std=std,
        connected_pairs=connected_pairs,
        total_pairs=total_pairs,
        pair_reach_rate=reach_rate,
    )


__all__ = [
    "sample_hosts",
    "avg_shortest_path_length_among_hosts",
    "mean_confidence_interval",
    "PairwisePathSample",
    "PathLengthStats",
    "summarize_path_length_trials",
]
