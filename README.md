# Fat-Tree Topology Toolkit

This repository contains two assignments for Advanced Data Center Networks:
- **Homework 1**: Fat-Tree topology generation and failure analysis
- **Homework 2**: ECMP routing performance analysis

---

## Table of Contents
- [Homework 1: Topology Generation](#homework-1-topology-generation)
- [Homework 2: ECMP Performance](#homework-2-ecmp-performance)

---

# Homework 1: Topology Generation

## k-ary Fat-Tree at a Glance
A k-ary Fat-Tree (Al-Fares et al., SIGCOMM'08) is a three-tier Clos network where:
- Each of the `k` pods contains `k/2` edge and `k/2` aggregation switches.
- Edge switches attach to `k/2` hosts, so the topology carries `k * (k/2) * (k/2) = k^3 / 4` hosts.
- Switch counts: `k * (k/2)` edge, `k * (k/2)` aggregation, and `(k/2)^2` core switches organized into `k/2` groups.
- Every edge switch connects to all aggregation switches in its pod; every aggregation switch connects to exactly one switch in each core group, yielding a non-blocking fabric under full bisection bandwidth assumptions.

## Installation & Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## CLI Overview
Build, simulate, and visualize directly from the packaged CLI:
- Build a topology: `python -m src.cli build --k 8 --seed 0 --out tmp/k8.pkl`
- Sweep a metric across failure probabilities: `python -m src.cli sweep --k 8 --metric avg_path_len --fail_grid 0 0.5 1 2 3 5 --trials 20 --pairs_per_trial 16 --seed 42 --out results/k8_path_vs_p.csv`
- Plot a sweep result (emits mean, std-dev, reachability, and dashboard visuals): `python -m src.cli plot --csv results/k8_path_vs_p.csv --out results/k8_path_vs_p.png`
- Generate publication-ready dashboards (Seaborn by default, optional Altair PNG): `python -m src.viz --csv results/k8_path_vs_p.csv --outdir results --style-backend seaborn`
Failure grids accept either literal probabilities in `[0, 1]` or percentages in `[0, 100]`, automatically normalized to the required range.

## Metric Choice
The toolkit measures the **average host-to-host shortest-path length** (computed on the largest connected component reachable through operational links). This captures both path stretch and degradation in reachability as failures accumulate, giving a resilient connectivity score that is easy to compare across scenarios.

## Experiment Methodology
For the included example we evaluated a `k=4` Fat-Tree under i.i.d. link failures with probabilities in `{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0}`. Each grid point was run with the same number of trials (5) and sampled host pairs per trial (10), using seed `42`, so trends stay comparable across the sweep. Aggregated statistics (mean, standard deviation, 95% CI, connected-pair counts) are stored in `results/k4_path_vs_p.csv`.

## Results & Discussion
![Two-panel fat-tree summary](results/overview.png)
- **Top panel** couples average path length (left axis) with the same reachability series (right axis). The 95% CI band hugs the mean line, point labels read `connected_pairs/total_pairs`, and markers fade when few pairs survive.
- **Bottom panel** reuses reachability (left axis) and overlays the path-length standard deviation on the right axis. This makes it easy to see that variability spikes around the 30–40% failure window, right before reachability collapses.
- A matching Altair rendering (PNG) lives in `results/altair/overview.png`; use `--style-backend altair` to regenerate it when you need interactive HTML tooltips locally.
- Beyond 50–60% failures the reachable host set collapses quickly: paths shorten not because the network is healthy, but because only short intra-island paths remain. At ≥70% failure probability all sampled pairs disconnect, so the mean/CI vanish exactly where the reachability curve hits zero.

![Path-length dispersion across trials](results/k4_path_vs_p_std.png)
- Variation stays modest through 40% failures, showing the fabric delivers consistent performance while redundancy is intact.
- Once failure probability exceeds 0.6 the surviving trials diverge dramatically, reflecting fragmentation of the host set.

![Pair reachability per failure probability](results/k4_path_vs_p_reach.png)
- Connectivity remains reliable up to ≈60% failures, after which the share of connected host pairs rapidly collapses.
- Near-total failure (≥80%) leaves only isolated pockets of hosts; the reachability curve captures this sharp phase change without conflating it with mean-path dynamics.

![Dashboard summary combining mean, dispersion, and reliability](results/k4_path_vs_p_summary.png)
- The dual-axis view highlights how variance and reachability co-evolve, making it easy to spot operating regions where reliability drops before average path length shifts noticeably. The top panel mirrors the main figure (including reachability overlay), while the bottom panel pairs reachability with path-length dispersion.
- Use this overview to compare different `k` values or failure models by stacking multiple dashboards side-by-side.

## Reproducing the Figure
1. (Optional) Rebuild the topology artifact: `python -m src.cli build --k 4 --seed 42 --out tmp/k4.pkl`
2. Run the sweep: `python -m src.cli sweep --k 4 --metric avg_path_len --fail_grid 0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 --trials 5 --pairs_per_trial 10 --seed 42 --out results/k4_path_vs_p.csv`
3. Create the publication-ready dashboard (writes `results/overview.png`, and optionally `results/altair/overview.png`):  
   - Seaborn static export: `python -m src.viz --csv results/k4_path_vs_p.csv --outdir results --title "k=4 avg path length vs failure probability"`
   - Altair PNG (with interactive tooltip support) : `python -m src.viz --csv results/k4_path_vs_p.csv --outdir results/altair --style-backend altair --title "k=4 avg path length vs failure probability"`
4. Execute the automated tests (after installing `pytest`): `python -m pytest`

---

# Homework 2: ECMP Performance

## Objective

This assignment demonstrates empirically that **static-hash ECMP routing can cause congestion in a non-blocking Fat-Tree topology**. Even though the topology provides full bisection bandwidth, the deterministic nature of ECMP hash-based path selection can cause uneven load distribution—some links become overloaded while others remain underutilized.

## The Setup: Flow Model and ECMP Hashing

### Flow Abstraction

We model network traffic at the **flow level** rather than the packet level:

- A **Flow** is defined as `(src_host, dst_host, rate, salt)` representing a continuous bandwidth demand
- Each flow consumes its full `rate` on every link along its ECMP-selected path
- **Link utilization** = (sum of flow rates traversing link) / link_capacity
- **Congestion** is defined as utilization > 1.0 on any link

**Why this abstraction is valid:**
1. ECMP makes routing decisions per-flow (based on 5-tuple hash), not per-packet
2. Flow-level analysis isolates the fundamental ECMP collision problem from queuing dynamics
3. It directly reveals capacity imbalance caused by hash collisions
4. The goal is demonstrating ECMP's static hashing limitation, not full network simulation

### ECMP Static Hashing Implementation

We implement deterministic ECMP routing using **SHA-256 hashing** (not Python's salted `hash()`) to ensure reproducibility:

```python
def stable_hash(key: str) -> int:
    """SHA-256 based hash for reproducible ECMP selection."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big")
```

**Routing Logic:**
- **Intra-rack** (same edge switch): Single path, no ECMP choice
- **Intra-pod** (different edge switches): `k/2` equal-cost paths via aggregation switches
- **Inter-pod** (different pods): `(k/2)²` equal-cost paths via aggregation + core switches

At each ECMP decision point, the path is selected as:
```python
path_index = stable_hash(f"{src}|{dst}|{flow_salt}") % num_equal_cost_paths
```

### Why This Demonstrates the Fat-Tree ECMP Problem

1. **Fat-Tree is non-blocking**: With proper routing, it provides full bisection bandwidth
2. **ECMP uses static hashing**: Path selection depends only on flow identifiers
3. **Hash collisions cause imbalance**: When multiple flows hash to the same path, that path becomes overloaded while parallel paths remain idle
4. **The problem is fundamental**: No amount of additional capacity helps if flows deterministically collide

## The Parameters

### Scenario A: Success (Balanced Load)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Topology | k=8 Fat-Tree | 128 hosts, 384 links |
| Flows | 128 | Moderate load across topology |
| Source/Dest | Uniformly random hosts | Maximum entropy in flow distribution |
| Flow rates | Uniform [0.05, 0.25] Gbps | Moderate, varied load |
| Link capacity | 1.0 Gbps | Normalized for utilization calculation |

**Traffic characteristics**: High entropy—flows originate from and terminate at random hosts across all pods, exercising all available ECMP paths.

### Scenario B: Failure (Imbalanced Load)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Topology | k=8 Fat-Tree | Same as Scenario A |
| Flows | 128 | Same number of flows |
| Source pods | 2 randomly selected | Constrained source diversity |
| Dest pods | 2 different pods | Inter-pod traffic only |
| Flow rates | Uniform [0.15, 0.45] Gbps | Similar average rate |
| Link capacity | 1.0 Gbps | Same as Scenario A |

**Traffic characteristics**: Low entropy—by constraining flows to a subset of pods, many flows traverse the same aggregation and core switches. With only 4 pods involved (2 src, 2 dst), the effective ECMP path diversity drops significantly.

**Why does this have enough aggregate capacity?**
- Total demand ≈ 38 Gbps (128 flows × 0.30 avg rate)
- Total link capacity = 384 Gbps
- Even accounting for path overlap, a perfect load balancer could distribute this traffic
- ECMP's static hashing fails to achieve this balance

## Running the Experiment

```bash
# Install dependencies
pip install -r requirements.txt

# Run with automatic failure seed search
python -m experiments.run_hw2 --k 8 --out outputs --seed_success 42 --seed_failure 0

# Or with specific seeds
python -m experiments.run_hw2 --k 8 --out outputs --seed_success 42 --seed_failure 1337

# For smaller topology (faster)
python -m experiments.run_hw2 --k 4 --out outputs
```

**Output files:**
- `outputs/scenario_A_metrics.json` - Detailed metrics for success case
- `outputs/scenario_B_metrics.json` - Detailed metrics for failure case  
- `outputs/ecmp_dashboard.png` - Comprehensive comparison visualization
- `outputs/utilization_sorted_comparison.png` - Sorted utilization curves
- `outputs/utilization_hist_compare.png` - Utilization histograms
- `outputs/failure_seed.txt` - Auto-discovered failure seed (if seed_failure=0)

## The Evidence

### Sorted Link Utilization Comparison

![ECMP Utilization Comparison](outputs/utilization_sorted_comparison.png)

The sorted utilization curve reveals the fundamental difference:
- **Scenario A (green)**: Smooth curve, all links below capacity
- **Scenario B (red)**: Steep curve with some links exceeding capacity while many remain underutilized

### Utilization Distribution Histogram

![Utilization Histogram](outputs/utilization_hist_compare.png)

- **Scenario A**: Tight distribution centered around mean utilization
- **Scenario B**: Bimodal distribution—peaks at both low utilization (unused paths) and high utilization (congested paths)

### Summary Dashboard

![ECMP Dashboard](outputs/ecmp_dashboard.png)

Key metrics comparison (actual results from k=8 experiment):

| Metric | Scenario A (Success) | Scenario B (Failure) |
|--------|---------------------|---------------------|
| Total Demand | 19.9 Gbps | 37.9 Gbps |
| Links Used | 325/384 (85%) | 189/384 (49%) |
| Max Utilization | **1.06** | **3.11** |
| Mean Utilization | 0.30 | 0.59 |
| CV (std/mean) | 0.78 | **1.23** |
| % Overloaded | **0.8%** | **28.6%** |
| % Underutilized | 39% | **52%** |

The key observation: **Scenario B has 2.9× higher max utilization and 28.6% overloaded links despite the topology having ample capacity.** Meanwhile, 52% of links remain underutilized (<0.2)—a clear signature of ECMP hash collision.

## The Explanation: Why ECMP Fails

### Root Cause: Static Hash Collisions

ECMP selects paths using a deterministic hash of flow identifiers. When traffic patterns have **low entropy** (limited source/destination diversity), multiple flows produce similar or identical hash values, causing them to be routed through the same links.

### Mathematical Analysis

For inter-pod traffic in a k-ary Fat-Tree:
- Number of equal-cost paths: `(k/2)²`
- For k=8: 16 paths available

However, with pod-constrained traffic:
- Flows from pod X to pod Y all traverse the same set of core switches
- Even with 16 paths, hash collisions concentrate load

**Birthday paradox effect**: With n flows and m paths, expected collisions grow as `n²/2m`. For 256 flows and effectively ~4 active core paths, significant collisions are inevitable.

### Implications for Real Networks

1. **Elephant flows**: Large flows (e.g., MapReduce shuffles) can cause persistent congestion if they hash-collide
2. **Locality patterns**: Data center workloads often exhibit pod-level locality, reducing ECMP entropy
3. **Static vs. adaptive**: This motivates adaptive load balancing (e.g., flowlet switching, CONGA, Presto)

## Code Structure

```
src/ecmp/
├── __init__.py          # Package exports
├── routing.py           # ECMPRouter with stable SHA-256 hashing
├── traffic.py           # Flow, TrafficPattern, TrafficGenerator
├── analysis.py          # LinkLoadAnalyzer, ScenarioMetrics
└── visualization.py     # Plotting utilities

experiments/
└── run_hw2.py           # Main experiment runner

tests/
├── test_ecmp_routing.py # ECMP path computation tests
├── test_ecmp_traffic.py # Traffic generation tests
└── test_ecmp_analysis.py # Load analysis tests
```

## Running Tests

```bash
# Run all tests
python -m pytest

# Run only ECMP tests
python -m pytest tests/test_ecmp_*.py -v

# Run with coverage
python -m pytest --cov=src/ecmp tests/test_ecmp_*.py
```
