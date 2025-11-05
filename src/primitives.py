"""Topology primitives for Fat-tree networks.

This module defines the lightweight record types and helper utilities shared across
other modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

TIER_EDGE = "edge"
TIER_AGG = "agg"
TIER_CORE = "core"
SWITCH_TIERS = {TIER_EDGE, TIER_AGG, TIER_CORE}


@dataclass(frozen=True, slots=True)
class Host:
    """Host endpoint representation.

    Attributes:
        id: Canonical unique node identifier used in the graph.
        pod: Pod index containing the host.
        edge_id: Identifier of the edge switch the host attaches to.
    """

    id: str
    pod: int
    edge_id: str


@dataclass(frozen=True, slots=True)
class Switch:
    """Switch metadata for a Fat-tree tier."""

    id: str
    tier: str
    k: int

    def __post_init__(self) -> None:
        if self.tier not in SWITCH_TIERS:
            raise ValueError(f"Invalid switch tier '{self.tier}'")
        if self.k <= 0:
            raise ValueError("Switch k must be positive")


@dataclass(frozen=True, slots=True)
class Link:
    """Undirected link state between two nodes."""

    u: str
    v: str
    up: bool = True


def is_host(attrs: Mapping[str, Any]) -> bool:
    """Return True when node attribute mapping represents a host."""

    return attrs.get("type") == "host"


def is_switch(attrs: Mapping[str, Any]) -> bool:
    """Return True when node attribute mapping represents a switch."""

    return attrs.get("type") == "switch"


def make_host_attrs(host: Host) -> dict[str, Any]:
    """Produce graph node attributes for a host."""

    return {
        "type": "host",
        "pod": host.pod,
        "edge": host.edge_id,
        "obj": host,
    }


def make_switch_attrs(switch: Switch, pod: int | None = None) -> dict[str, Any]:
    """Produce graph node attributes for a switch."""

    attrs: dict[str, Any] = {
        "type": "switch",
        "tier": switch.tier,
        "k": switch.k,
        "obj": switch,
    }
    if pod is not None:
        attrs["pod"] = pod
    return attrs


def make_link_attrs(link: Link) -> dict[str, Any]:
    """Produce edge attributes for a link."""

    return {"up": link.up, "obj": link}


__all__ = [
    "Host",
    "Switch",
    "Link",
    "TIER_EDGE",
    "TIER_AGG",
    "TIER_CORE",
    "SWITCH_TIERS",
    "is_host",
    "is_switch",
    "make_host_attrs",
    "make_switch_attrs",
    "make_link_attrs",
]
