# Fat-Tree Topology Toolkit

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
- Plot a sweep result: `python -m src.cli plot --csv results/k8_path_vs_p.csv --out results/k8_path_vs_p.png`
Failure grids accept either literal probabilities in `[0, 1]` or percentages in `[0, 100]`, automatically normalized to the required range.

## Metric Choice
The toolkit measures the **average host-to-host shortest-path length** (computed on the largest connected component reachable through operational links). This captures both path stretch and degradation in reachability as failures accumulate, giving a resilient connectivity score that is easy to compare across scenarios.

## Experiment Methodology
For the included example we evaluated a `k=4` Fat-Tree under i.i.d. link failures with probabilities in `{0, 0.2, 0.4, 0.6, 0.8, 1.0}`. Each grid point was run for 5 trials with 10 sampled host pairs per trial, using seed `42`. Aggregated statistics (mean, standard deviation, 95% CI) are stored in `results/k4_path_vs_p.csv`.

## Results & Discussion
![Average path length vs. link failure probability](results/k4_path_vs_p.png)
- With no failures the mean hop count is ≈5.6, matching the rich multi-path structure of the fabric.
- Light failure rates (≤40%) preserve both connectivity and path length, indicating robust redundancy.
- Beyond 60% failures, the reachable host set collapses quickly: paths shorten not because the network is healthy, but because only nearby hosts remain connected.
- At 100% failure probability all trials lose reachability entirely, returning NaN as expected.

## Reproducing the Figure
1. (Optional) Rebuild the topology artifact: `python -m src.cli build --k 4 --seed 42 --out tmp/k4.pkl`
2. Run the sweep: `python -m src.cli sweep --k 4 --metric avg_path_len --fail_grid 0 0.2 0.4 0.6 0.8 1.0 --trials 5 --pairs_per_trial 10 --seed 42 --out results/k4_path_vs_p.csv`
3. Plot the results: `python -m src.cli plot --csv results/k4_path_vs_p.csv --out results/k4_path_vs_p.png --title "k=4 avg path length vs failure probability"`
4. Execute the automated tests (after installing `pytest`): `python -m pytest`
