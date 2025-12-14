"""Metric regression tests."""

from __future__ import annotations

import math

import numpy as np

from src.failures import inject_link_failures
from src.metrics import avg_shortest_path_length_among_hosts, sample_hosts
from src.topology import FatTree


def test_avg_shortest_path_positive_when_connected() -> None:
    tree = FatTree(4)
    graph = tree.build()
    rng = np.random.default_rng(123)
    inject_link_failures(graph, 0.0, rng)
    hosts = sample_hosts(graph, 8, rng)
    sample = avg_shortest_path_length_among_hosts(graph, hosts, rng, max_pairs=16)
    assert math.isfinite(sample.mean)
    assert sample.mean > 0.0
    assert sample.connected_pairs > 0
    assert sample.total_pairs > 0


def test_avg_shortest_path_handles_disconnected() -> None:
    tree = FatTree(4)
    graph = tree.build()
    rng = np.random.default_rng(321)
    inject_link_failures(graph, 1.0, rng)
    hosts = sample_hosts(graph, 4, rng)
    sample = avg_shortest_path_length_among_hosts(graph, hosts, rng, max_pairs=6)
    assert math.isnan(sample.mean)
    assert sample.connected_pairs == 0


def test_pair_reachability_tracks_disconnected_pairs() -> None:
    tree = FatTree(4)
    graph = tree.build()
    rng = np.random.default_rng(999)
    # Explicit host set for determinism.
    host_ids = [
        "host_0_0_0",
        "host_0_0_1",
        "host_0_1_0",
        "host_0_1_1",
    ]
    # Isolate host_0_0_0 by taking down its incident edge.
    graph["edge_0_0"]["host_0_0_0"]["up"] = False
    sample = avg_shortest_path_length_among_hosts(graph, host_ids, rng, max_pairs=6)
    assert sample.total_pairs == 6  # 4 choose 2
    assert 0 < sample.connected_pairs < sample.total_pairs
    assert math.isclose(sample.pair_reach_rate, sample.connected_pairs / sample.total_pairs)
