"""Tests for ECMP load analysis."""

from __future__ import annotations

import pytest
import numpy as np

from src.topology import FatTree
from src.ecmp.routing import ECMPRouter
from src.ecmp.traffic import Flow, TrafficPattern, TrafficGenerator
from src.ecmp.analysis import LinkLoadAnalyzer, ScenarioMetrics, is_scenario_failure


class TestLinkLoadAnalyzer:
    """Tests for LinkLoadAnalyzer class."""
    
    @pytest.fixture
    def setup_k4(self):
        tree = FatTree(4)
        graph = tree.build()
        router = ECMPRouter(graph, k=4)
        analyzer = LinkLoadAnalyzer(router, default_capacity=1.0)
        return graph, router, analyzer
    
    def test_empty_traffic(self, setup_k4):
        graph, router, analyzer = setup_k4
        traffic = TrafficPattern(flows=[], name="empty")
        
        routed = analyzer.route_traffic(traffic)
        assert routed == 0
        
        utils = analyzer.get_utilization_array()
        assert np.all(utils == 0.0)
    
    def test_single_flow_routing(self, setup_k4):
        graph, router, analyzer = setup_k4
        
        flow = Flow(0, "host_0_0_0", "host_1_0_0", rate=0.5)
        links = analyzer.route_flow(flow)
        
        assert links is not None
        assert len(links) > 0
        
        # Check that load was added
        loads = analyzer.get_link_loads()
        total_load = sum(l.load for l in loads)
        assert total_load == 0.5 * len(links)
    
    def test_reset(self, setup_k4):
        graph, router, analyzer = setup_k4
        
        flow = Flow(0, "host_0_0_0", "host_1_0_0", rate=1.0)
        analyzer.route_flow(flow)
        
        analyzer.reset()
        utils = analyzer.get_utilization_array()
        assert np.all(utils == 0.0)
    
    def test_utilization_calculation(self, setup_k4):
        graph, router, analyzer = setup_k4
        
        # Route a flow with rate = capacity
        flow = Flow(0, "host_0_0_0", "host_0_0_1", rate=1.0)
        analyzer.route_flow(flow)
        
        loads = analyzer.get_link_loads()
        used_links = [l for l in loads if l.load > 0]
        
        for link_load in used_links:
            assert link_load.utilization == 1.0
    
    def test_metrics_computation(self, setup_k4):
        graph, router, analyzer = setup_k4
        
        hosts = [n for n, d in graph.nodes(data=True) if d.get("type") == "host"]
        rng = np.random.default_rng(42)
        gen = TrafficGenerator(hosts, rng)
        
        traffic = gen.generate_uniform_random(num_flows=50, rate_min=0.1, rate_max=0.3)
        analyzer.route_traffic(traffic)
        
        metrics = analyzer.compute_metrics(traffic, k=4)
        
        assert metrics.num_flows == 50
        assert metrics.total_demand == traffic.total_demand
        assert metrics.num_links > 0
        assert 0 <= metrics.mean_utilization
        assert metrics.max_utilization >= metrics.mean_utilization


class TestScenarioMetrics:
    """Tests for ScenarioMetrics class."""
    
    def test_to_dict(self):
        metrics = ScenarioMetrics(
            name="test",
            num_flows=100,
            total_demand=50.0,
            num_links=48,
            num_links_used=40,
            max_utilization=1.5,
            min_utilization=0.1,
            mean_utilization=0.5,
            std_utilization=0.3,
            cv_utilization=0.6,
            fraction_overloaded=0.1,
            fraction_underutilized=0.2,
            p90_utilization=0.9,
            p99_utilization=1.2,
            total_capacity=48.0,
            aggregate_load=24.0,
        )
        
        d = metrics.to_dict()
        assert d["name"] == "test"
        assert d["num_flows"] == 100
        assert d["max_utilization"] == 1.5
    
    def test_summary_table(self):
        metrics = ScenarioMetrics(
            name="test",
            num_flows=100,
            total_demand=50.0,
            num_links=48,
            num_links_used=40,
            max_utilization=1.5,
            min_utilization=0.1,
            mean_utilization=0.5,
            std_utilization=0.3,
            cv_utilization=0.6,
            fraction_overloaded=0.1,
            fraction_underutilized=0.2,
            p90_utilization=0.9,
            p99_utilization=1.2,
            total_capacity=48.0,
            aggregate_load=24.0,
        )
        
        table = metrics.summary_table()
        assert "test" in table
        assert "100" in table
        assert "1.500" in table


class TestIsScenarioFailure:
    """Tests for is_scenario_failure function."""
    
    def test_clear_failure(self):
        metrics = ScenarioMetrics(
            name="failure",
            num_flows=100,
            total_demand=50.0,
            num_links=48,
            num_links_used=40,
            max_utilization=2.0,
            min_utilization=0.0,
            mean_utilization=0.4,
            std_utilization=0.5,
            cv_utilization=1.25,
            fraction_overloaded=0.1,
            fraction_underutilized=0.5,
            p90_utilization=1.0,
            p99_utilization=1.8,
            total_capacity=48.0,
            aggregate_load=19.2,
        )
        
        assert is_scenario_failure(metrics)
    
    def test_balanced_not_failure(self):
        metrics = ScenarioMetrics(
            name="balanced",
            num_flows=100,
            total_demand=50.0,
            num_links=48,
            num_links_used=48,
            max_utilization=0.6,
            min_utilization=0.3,
            mean_utilization=0.45,
            std_utilization=0.1,
            cv_utilization=0.22,
            fraction_overloaded=0.0,
            fraction_underutilized=0.0,
            p90_utilization=0.55,
            p99_utilization=0.58,
            total_capacity=48.0,
            aggregate_load=21.6,
        )
        
        assert not is_scenario_failure(metrics)
