"""Random link failure modeling utilities."""

from __future__ import annotations

import networkx as nx
from numpy.random import Generator

from .primitives import Link


def inject_link_failures(graph: nx.Graph, p: float, rng: Generator) -> None:
    """Flip link states to down with independent probability ``p``.

    Args:
        graph: NetworkX graph with ``up`` edge attributes.
        p: Failure probability in ``[0, 1]``.
        rng: NumPy random number generator for determinism.
    """

    if not 0.0 <= p <= 1.0:
        raise ValueError("Failure probability p must be within [0, 1]")

    for u, v, data in graph.edges(data=True):
        up = bool(rng.random() >= p)
        data["up"] = up
        data["obj"] = Link(u=u, v=v, up=up)
