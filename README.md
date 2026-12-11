# EROS: Emergency Response Optimization System for Uganda

**Course:** CSC8202 — Algorithms, Complexity and Data Structures  
**Institution:** Uganda Christian University (Department of Computing & Technology)  
**Assessment:** Project-Based Examination (Advent 2026 Semester)  
**Repository:** https://github.com/kisomose/Algorithms-Complexity-and-Data-Structures

---

## Overview

**EROS** is a modular, complexity-aware algorithmic platform designed to coordinate disaster response and emergency resource allocation across Uganda's dynamic road network (addressing urban flash floods in Kampala/Bwaise, Nyamwamba River flooding in Kasese, Mt. Elgon landslides in Bududa, highway trauma accidents, fires, and regional disease outbreaks).

It integrates six core algorithmic pillars:
1. **Advanced Data Structures (`eros/graph.py`, `eros/spatial.py`, `eros/prioritization.py`):** Adjacency & reverse-adjacency road graph ($\Theta(|V|+|E|)$), Disjoint Set Union ($O(\alpha(|V|))$), 2D Divide-and-Conquer KD-Tree ($\Theta(n \log n)$ build, $O(\log n)$ avg query), Versioned Binary Max-Heap with anti-starvation aging, and Inverted Edge-to-Route Index.
2. **Graph & Dynamic Network Algorithms (`eros/routing.py`, `eros/graph.py`):** Dijkstra's algorithm, A* search with admissible Haversine heuristic, Floyd–Warshall baseline, Tarjan's Bridge-Finding ($\Theta(|V|+|E|)$), and Dynamic Incremental Localized Prefix-Repair A*.
3. **Algorithm Design Paradigms (`eros/planning.py`, `eros/prioritization.py`, `eros/spatial.py`):** Divide-and-Conquer (2D KD-Tree), Greedy (Dijkstra, Priority Dispatch, 1/2-Approx Knapsack), Dynamic Programming (Held–Karp Bitmask DP, 0/1 Knapsack DP), and Backtracking/Branch-and-Bound.
4. **Complexity-Aware Hybrid Planning (`eros/planning.py`):** Automatic exact-to-heuristic switching (Held–Karp DP for $k \le 13$ stops; Nearest-Neighbor + 2-Opt / Randomized Multi-Start 2-Opt for $k > 13$).
5. **Probabilistic & Randomized Uncertainty Modeling (`eros/uncertainty.py`, `eros/prioritization.py`):** Bayesian prior shrinkage for incomplete incident reports, Log-Normal + Bernoulli flash-flood Monte Carlo reliability evaluator (Mean, P95, CVaR-95, On-Time SLA), Risk-Aware A*, and GRASP Randomized Multi-Start 2-Opt.
6. **Parallel & Concurrent Processing (`eros/parallel.py`):** Thread-safe Copy-on-Write versioned graph snapshots, `ThreadPoolExecutor` concurrent incident intake, and `ProcessPoolExecutor` multi-core batch route engine.

---

## Project Structure

```text
.
├── main.py                              # CLI entry point for live EROS Uganda demo
├── pytest.ini                           # Pytest configuration
├── README.md                            # Run instructions & architecture guide
├── eros/                                # Core EROS modular Python package
│   ├── __init__.py
│   ├── models.py                        # Domain models (Nodes, Edges, Incidents, Units, Supplies)
│   ├── graph.py                         # DynamicRoadNetwork, DSU, Tarjan Bridges, BFS
│   ├── spatial.py                       # Divide-and-Conquer 2D Spatial KD-Tree
│   ├── routing.py                       # Dijkstra, A*, Floyd-Warshall, DynamicRouteManager
│   ├── prioritization.py                # Priority Max-Heap, Allocator, 0/1 Knapsack DP & Greedy
│   ├── planning.py                      # Held-Karp DP, Branch-and-Bound, NN+2-Opt, Adaptive Planner
│   ├── uncertainty.py                   # Monte Carlo Reliability, Risk-Aware A*, Multi-Start 2-Opt
│   ├── parallel.py                      # ThreadSafeNetworkManager, ProcessPool & ThreadPool engines
│   ├── datasets.py                      # Synthetic Uganda national & scalable network generators
│   └── cli.py                           # Formatted end-to-end demonstration runner
├── experiments/
│   ├── run_benchmarks.py                # Milestone 4 full 5-experiment benchmark suite
│   └── generate_diagrams.py             # Generates architecture, map & flowchart diagrams
├── tests/
│   └── test_eros.py                     # Automated pytest correctness & invariant verification
├── data/
│   └── uganda_emergency_scenario.json   # Exported synthetic Uganda operational dataset
├── results/
│   └── benchmark_results.json           # Quantitative Milestone 4 experimental metrics
├── figures/                             # High-resolution diagrams & benchmark plots (PNG)
└── report/
    ├── EROS_Project_Report.md           # Full 5-milestone report (Markdown source)
    ├── build_docx.py                    # Word (.docx) report compiler
    └── EROS_Project_Report.docx         # Ready-to-submit Word document with embedded figures
```

---

## Requirements

- Python 3.10+ (tested on Python 3.14.7)
- Packages: `numpy`, `matplotlib`, `pytest`, `python-docx` (for regenerating `.docx` report)

Install dependencies if needed:
```bash
pip install numpy matplotlib pytest python-docx
```

---

## Quick Start & Run Instructions

### 1. Run the Live Uganda Multi-Hazard Demo
Runs all 9 algorithmic demonstrations on the 28-hub synthetic Uganda network and exports `data/uganda_emergency_scenario.json`:
```bash
python main.py demo
```

### 2. Run the Automated Unit & Algorithmic Invariant Test Suite
Verifies graph connectivity/bridges, KD-Tree exactness, Dijkstra/A*/Floyd–Warshall agreement, dynamic rerouting, prioritization aging, 0/1 Knapsack exactness, Held–Karp/Branch-and-Bound optimality, uncertainty, and parallel equivalence:
```bash
pytest -v
```

### 3. Reproduce Milestone 4 Experimental Benchmarks & Charts
Executes all 5 controlled experiments, saves raw telemetry to `results/benchmark_results.json`, and generates `figures/exp1_*.png` through `figures/exp5_*.png`:
```bash
python experiments/run_benchmarks.py
```

### 4. Regenerate Architecture, Map, and Flowchart Diagrams
```bash
python experiments/generate_diagrams.py
```

### 5. Rebuild the Formatted Word (.docx) Submission Report
```bash
python report/build_docx.py
```
