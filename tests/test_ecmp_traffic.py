"""Tests for traffic generation and flow modeling."""

from __future__ import annotations

import pytest
import numpy as np

from src.topology import FatTree
from src.ecmp.traffic import Flow, TrafficPattern, TrafficGenerator, get_hosts_by_pod


class TestFlow:
    """Tests for Flow dataclass."""
    
    def test_flow_creation(self):
        flow = Flow(
            flow_id=1,
            src_host="host_0_0_0",
            dst_host="host_1_0_0",
            rate=1.0,
            salt="test",
        )
        assert flow.flow_id == 1
        assert flow.rate == 1.0
    
    def test_flow_key(self):
        flow = Flow(
            flow_id=1,
            src_host="host_0",
            dst_host="host_1",
            rate=1.0,
            salt="salt123",
        )
        assert flow.flow_key == "host_0|host_1|salt123"
    
    def test_flow_immutable(self):
        flow = Flow(flow_id=1, src_host="a", dst_host="b", rate=1.0)
        with pytest.raises(AttributeError):
            flow.rate = 2.0


class TestTrafficPattern:
    """Tests for TrafficPattern class."""
    
    def test_empty_pattern(self):
        pattern = TrafficPattern(flows=[], name="empty")
        assert pattern.flow_count == 0
        assert pattern.total_demand == 0.0
    
    def test_total_demand(self):
        flows = [
            Flow(0, "a", "b", 1.0),
            Flow(1, "c", "d", 2.5),
            Flow(2, "e", "f", 0.5),
        ]
        pattern = TrafficPattern(flows=flows)
        assert pattern.total_demand == 4.0
    
    def test_iteration(self):
        flows = [Flow(i, "a", "b", 1.0) for i in range(5)]
        pattern = TrafficPattern(flows=flows)
        
        collected = list(pattern)
        assert len(collected) == 5


class TestTrafficGenerator:
    """Tests for TrafficGenerator class."""
    
    @pytest.fixture
    def hosts(self):
        """Sample host list."""
        return [f"host_{i}" for i in range(16)]
    
    @pytest.fixture
    def generator(self, hosts):
        rng = np.random.default_rng(42)
        return TrafficGenerator(hosts, rng)
    
    def test_uniform_random_count(self, generator):
        pattern = generator.generate_uniform_random(num_flows=100)
        assert pattern.flow_count == 100
    
    def test_uniform_random_rate_bounds(self, generator):
        pattern = generator.generate_uniform_random(
            num_flows=100,
            rate_min=0.5,
            rate_max=1.5,
        )
        for flow in pattern:
            assert 0.5 <= flow.rate <= 1.5
    
    def test_uniform_random_different_hosts(self, generator):
        pattern = generator.generate_uniform_random(num_flows=100)
        for flow in pattern:
            assert flow.src_host != flow.dst_host
    
    def test_reproducibility(self, hosts):
        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)
        
        gen1 = TrafficGenerator(hosts, rng1)
        gen2 = TrafficGenerator(hosts, rng2)
        
        pattern1 = gen1.generate_uniform_random(50)
        pattern2 = gen2.generate_uniform_random(50)
        
        for f1, f2 in zip(pattern1, pattern2):
            assert f1.src_host == f2.src_host
            assert f1.dst_host == f2.dst_host
            assert f1.rate == f2.rate


class TestGetHostsByPod:
    """Tests for get_hosts_by_pod function."""
    
    def test_grouping(self):
        hosts = ["h0", "h1", "h2", "h3"]
        attrs = {
            "h0": {"pod": 0},
            "h1": {"pod": 0},
            "h2": {"pod": 1},
            "h3": {"pod": 1},
        }
        
        by_pod = get_hosts_by_pod(hosts, attrs)
        
        assert set(by_pod[0]) == {"h0", "h1"}
        assert set(by_pod[1]) == {"h2", "h3"}
    
    def test_with_fat_tree(self):
        tree = FatTree(4)
        graph = tree.build()
        
        hosts = [n for n, d in graph.nodes(data=True) if d.get("type") == "host"]
        attrs = {n: dict(d) for n, d in graph.nodes(data=True) if d.get("type") == "host"}
        
        by_pod = get_hosts_by_pod(hosts, attrs)
        
        # k=4 has 4 pods, each with (k/2)^2 = 4 hosts
        assert len(by_pod) == 4
        for pod, pod_hosts in by_pod.items():
            assert len(pod_hosts) == 4
