"""Link failure behavior tests."""

from __future__ import annotations

import math

import numpy as np

from src.failures import inject_link_failures
from src.topology import FatTree


def _edge_up_fraction(graph) -> float:
    up_edges = sum(1 for _, _, data in graph.edges(data=True) if data.get("up", True))
    return up_edges / graph.number_of_edges()


def test_failure_probability_extremes() -> None:
    tree = FatTree(4)
    graph = tree.build()
    rng = np.random.default_rng(0)
    inject_link_failures(graph, 0.0, rng)
    assert all(data.get("up", False) for _, _, data in graph.edges(data=True))

    graph_down = FatTree(4).build()
    rng = np.random.default_rng(1)
    inject_link_failures(graph_down, 1.0, rng)
    assert all(not data.get("up", True) for _, _, data in graph_down.edges(data=True))


def test_failure_probability_distribution() -> None:
    tree = FatTree(8)
    graph = tree.build()
    rng = np.random.default_rng(42)
    inject_link_failures(graph, 0.05, rng)
    fraction_up = _edge_up_fraction(graph)
    fraction_down = 1.0 - fraction_up
    assert math.isclose(fraction_down, 0.05, rel_tol=0.25, abs_tol=0.02)
