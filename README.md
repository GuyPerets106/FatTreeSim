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
