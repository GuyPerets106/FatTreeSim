"""ECMP routing and traffic simulation for Fat-Tree networks (Homework 2)."""

from .routing import ECMPRouter, stable_hash
from .traffic import Flow, TrafficGenerator
from .analysis import LinkLoadAnalyzer, ScenarioMetrics

__all__ = [
    "ECMPRouter",
    "stable_hash",
    "Flow",
    "TrafficGenerator",
    "LinkLoadAnalyzer",
    "ScenarioMetrics",
]
