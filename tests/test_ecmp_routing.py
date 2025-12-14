"""Tests for ECMP routing implementation."""

from __future__ import annotations

import pytest
import numpy as np

from src.topology import FatTree
from src.ecmp.routing import ECMPRouter, stable_hash, PathResult


class TestStableHash:
    """Tests for stable_hash function."""
    
    def test_deterministic(self):
        """Same input produces same output."""
        key = "host_0|host_1|flow_42"
        h1 = stable_hash(key)
        h2 = stable_hash(key)
        assert h1 == h2
    
    def test_different_keys_different_hashes(self):
        """Different inputs produce different outputs."""
        h1 = stable_hash("key1")
        h2 = stable_hash("key2")
        assert h1 != h2
    
    def test_non_negative(self):
        """Hash values are non-negative."""
        for i in range(100):
            h = stable_hash(f"test_{i}")
            assert h >= 0


class TestECMPRouter:
    """Tests for ECMPRouter class."""
    
    @pytest.fixture
    def router_k4(self):
        """Create a k=4 Fat-Tree router."""
        tree = FatTree(4)
        graph = tree.build()
        return ECMPRouter(graph, k=4)
    
    @pytest.fixture
    def router_k8(self):
        """Create a k=8 Fat-Tree router."""
        tree = FatTree(8)
        graph = tree.build()
        return ECMPRouter(graph, k=8)
    
    def test_same_host_path(self, router_k4):
        """Path from host to itself is just the host."""
        result = router_k4.compute_path("host_0_0_0", "host_0_0_0")
        assert result.valid
        assert result.path == ("host_0_0_0",)
    
    def test_same_rack_path(self, router_k4):
        """Hosts under same edge switch: 2 hops."""
        result = router_k4.compute_path("host_0_0_0", "host_0_0_1")
        assert result.valid
        assert len(result.path) == 3  # host -> edge -> host
        assert result.path[1] == "edge_0_0"
    
    def test_same_pod_path(self, router_k4):
        """Hosts in same pod, different racks: 4 hops."""
        result = router_k4.compute_path("host_0_0_0", "host_0_1_0")
        assert result.valid
        assert len(result.path) == 5  # host -> edge -> agg -> edge -> host
        assert "edge_0_0" in result.path
        assert "edge_0_1" in result.path
    
    def test_different_pod_path(self, router_k4):
        """Hosts in different pods: 6 hops."""
        result = router_k4.compute_path("host_0_0_0", "host_1_0_0")
        assert result.valid
        assert len(result.path) == 7  # host -> edge -> agg -> core -> agg -> edge -> host
        # Verify core switch in path
        assert any("core" in node for node in result.path)
    
    def test_path_validity(self, router_k4):
        """All computed paths exist in topology."""
        test_pairs = [
            ("host_0_0_0", "host_0_0_1"),  # Same rack
            ("host_0_0_0", "host_0_1_0"),  # Same pod
            ("host_0_0_0", "host_1_0_0"),  # Different pod
            ("host_0_0_0", "host_3_1_1"),  # Far apart
        ]
        
        for src, dst in test_pairs:
            result = router_k4.compute_path(src, dst)
            assert result.valid, f"Path from {src} to {dst} invalid: {result.error}"
            is_valid, error = router_k4.validate_path(result.path)
            assert is_valid, f"Path validation failed: {error}"
    
    def test_ecmp_determinism(self, router_k4):
        """Same flow key always produces same path."""
        src, dst = "host_0_0_0", "host_1_0_0"
        
        path1 = router_k4.compute_path(src, dst, flow_salt="flow_1")
        path2 = router_k4.compute_path(src, dst, flow_salt="flow_1")
        
        assert path1.path == path2.path
    
    def test_ecmp_different_salts_can_differ(self, router_k4):
        """Different flow salts can produce different paths."""
        src, dst = "host_0_0_0", "host_1_0_0"
        
        paths = set()
        for i in range(100):
            result = router_k4.compute_path(src, dst, flow_salt=f"flow_{i}")
            paths.add(result.path)
        
        # With k=4, there should be multiple paths possible
        # (k/2)^2 = 4 paths for inter-pod
        assert len(paths) >= 2, "ECMP should produce multiple distinct paths"
    
    def test_equal_cost_path_count(self, router_k4):
        """Verify expected number of equal-cost paths."""
        # Same rack: 1 path
        assert router_k4.count_equal_cost_paths("host_0_0_0", "host_0_0_1") == 1
        
        # Same pod: k/2 = 2 paths
        assert router_k4.count_equal_cost_paths("host_0_0_0", "host_0_1_0") == 2
        
        # Different pods: (k/2)^2 = 4 paths
        assert router_k4.count_equal_cost_paths("host_0_0_0", "host_1_0_0") == 4
    
    def test_get_path_links_normalization(self, router_k4):
        """Links are normalized so u < v."""
        result = router_k4.compute_path("host_0_0_0", "host_0_0_1")
        links = router_k4.get_path_links(result.path)
        
        for u, v in links:
            assert u < v, f"Link not normalized: ({u}, {v})"


class TestECMPRouterK8:
    """Additional tests with larger topology."""
    
    @pytest.fixture
    def router(self):
        tree = FatTree(8)
        graph = tree.build()
        return ECMPRouter(graph, k=8)
    
    def test_inter_pod_path_count(self, router):
        """k=8 should have (k/2)^2 = 16 inter-pod paths."""
        count = router.count_equal_cost_paths("host_0_0_0", "host_7_3_3")
        assert count == 16
    
    def test_many_flows_use_multiple_paths(self, router):
        """Many flows should distribute across available paths."""
        src, dst = "host_0_0_0", "host_4_2_1"
        
        paths = set()
        for i in range(500):
            result = router.compute_path(src, dst, flow_salt=f"flow_{i}")
            paths.add(result.path)
        
        # Should use a good fraction of the 16 available paths
        assert len(paths) >= 8, f"Only {len(paths)} distinct paths used"
