"""Topology structure regression tests."""

from __future__ import annotations

import pytest

from src.primitives import TIER_EDGE
from src.topology import FatTree


@pytest.mark.parametrize("k", [4, 6, 8])
def test_fat_tree_counts(k: int) -> None:
    tree = FatTree(k)
    graph = tree.build()

    assert tree.host_count == (k**3) // 4
    assert tree.edge_switch_count == k * (k // 2)
    assert tree.agg_switch_count == k * (k // 2)
    assert tree.core_switch_count == (k // 2) ** 2

    for node, attrs in graph.nodes(data=True):
        if attrs.get("type") == "switch" and attrs.get("tier") == TIER_EDGE:
            assert graph.degree[node] == k

    for node, attrs in graph.nodes(data=True):
        if attrs.get("type") == "host":
            assert graph.degree[node] == 1
