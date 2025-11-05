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
    value = avg_shortest_path_length_among_hosts(graph, hosts, rng, max_pairs=16)
    assert math.isfinite(value)
    assert value > 0.0


def test_avg_shortest_path_handles_disconnected() -> None:
    tree = FatTree(4)
    graph = tree.build()
    rng = np.random.default_rng(321)
    inject_link_failures(graph, 1.0, rng)
    hosts = sample_hosts(graph, 4, rng)
    value = avg_shortest_path_length_among_hosts(graph, hosts, rng, max_pairs=6)
    assert math.isnan(value)
