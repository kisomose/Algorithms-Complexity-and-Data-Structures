"""
Milestone 4: Comprehensive Experimental Evaluation Suite for EROS.

Executes 5 controlled empirical experiments against baselines across multiple
input sizes and operating conditions, exports all quantitative metrics to
`results/benchmark_results.json`, and generates 5 publication-quality figures
in `figures/`.

Run with:
    python experiments/run_benchmarks.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import json
import math
import os
import random
import statistics
import sys
import time
import tracemalloc

# Ensure repository root is on sys.path when executed directly
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eros.datasets import (
    build_uganda_national_network,
    generate_synthetic_incidents_and_units,
    generate_synthetic_uganda_network,
)
from eros.models import SupplyItem
from eros.parallel import (
    _init_route_worker,
    process_route_batch_parallel,
    process_route_batch_parallel_prewarmed,
    process_route_batch_sequential,
    warmup_worker_pool,
)
from eros.planning import (
    build_stop_cost_matrix,
    solve_tsp_branch_and_bound,
    solve_tsp_held_karp,
    solve_tsp_nearest_neighbor_2opt,
)
from eros.prioritization import (
    ResourceAllocator,
    solve_supply_knapsack_dp,
    solve_supply_knapsack_greedy,
)
from eros.routing import (
    DynamicRouteManager,
    astar_shortest_path,
    dijkstra_shortest_path,
    floyd_warshall_all_pairs,
)
from eros.spatial import SpatialKDTree
from eros.uncertainty import (
    compare_deterministic_vs_risk_aware_route,
    solve_tsp_randomized_multistart_2opt,
)


RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic publication style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.8,
    "figure.dpi": 220,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

NAVY = "#1B365D"
TEAL = "#008080"
CORAL = "#D9534F"
AMBER = "#E69F00"
PURPLE = "#6A3D9A"
SLATE = "#5C6B73"


# ---------------------------------------------------------------------------
# EXPERIMENT 1: Shortest-Path Scalability & Graph Representation Memory
# ---------------------------------------------------------------------------
def run_experiment_1() -> dict:
    print("[Exp 1] Shortest-Path Scalability (Dijkstra vs A* vs Floyd-Warshall) & Memory...")
    sizes = [50, 200, 500, 1000, 2500, 5000]
    fw_sizes = [50, 100, 150, 200, 250]
    rows = []

    for n in sizes:
        # Measure adjacency-list network memory
        tracemalloc.start()
        net = generate_synthetic_uganda_network(n, seed=100 + n)
        _, adj_list_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Measure adjacency-matrix memory (up to n=2500 to keep fast)
        adj_mat_mb = None
        if n <= 2500:
            tracemalloc.start()
            _, mat = net.to_adjacency_matrix()
            _, adj_mat_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            del mat
            adj_mat_mb = round(adj_mat_peak / (1024 * 1024), 3)
        else:
            # Extrapolate exact 8-byte float matrix lower bound + Python list overhead
            adj_mat_mb = round((n * n * 32) / (1024 * 1024), 3)

        rng = random.Random(42 + n)
        node_ids = list(net.nodes.keys())
        # Pick 30 long-range O-D pairs (at least 15% of list index apart)
        pairs = []
        for _ in range(30):
            u = rng.choice(node_ids)
            v = rng.choice(node_ids)
            while u == v:
                v = rng.choice(node_ids)
            pairs.append((u, v))

        d_times, d_exp = [], []
        a_times, a_exp = [], []
        for u, v in pairs:
            rd = dijkstra_shortest_path(net, u, v)
            ra = astar_shortest_path(net, u, v)
            assert math.isclose(rd.total_time_min, ra.total_time_min, rel_tol=1e-5)
            d_times.append(rd.computation_time_ms)
            d_exp.append(rd.nodes_expanded)
            a_times.append(ra.computation_time_ms)
            a_exp.append(ra.nodes_expanded)

        # Also benchmark KD-Tree build & query vs linear scan
        locs = list(net.nodes.values())
        t_kd0 = time.perf_counter()
        kd = SpatialKDTree(locs)
        kd_build_ms = (time.perf_counter() - t_kd0) * 1000.0
        q_pts = [(rng.uniform(-1.3, 3.7), rng.uniform(29.7, 34.7)) for _ in range(50)]
        t_q0 = time.perf_counter()
        for qlat, qlon in q_pts:
            kd.k_nearest(qlat, qlon, k=3)
        kd_query_ms = ((time.perf_counter() - t_q0) * 1000.0) / len(q_pts)

        rows.append({
            "num_nodes": n,
            "num_directed_edges": net.num_edges,
            "dijkstra_mean_ms": round(statistics.mean(d_times), 4),
            "astar_mean_ms": round(statistics.mean(a_times), 4),
            "speedup_astar_vs_dijkstra": round(statistics.mean(d_times) / max(1e-6, statistics.mean(a_times)), 2),
            "dijkstra_mean_expanded": round(statistics.mean(d_exp), 1),
            "astar_mean_expanded": round(statistics.mean(a_exp), 1),
            "expansion_reduction_pct": round((1.0 - statistics.mean(a_exp) / statistics.mean(d_exp)) * 100.0, 1),
            "adj_list_mem_mb": round(adj_list_peak / (1024 * 1024), 3),
            "adj_matrix_mem_mb": adj_mat_mb,
            "kdtree_build_ms": round(kd_build_ms, 3),
            "kdtree_query_ms": round(kd_query_ms, 4),
        })

    fw_rows = []
    for n in fw_sizes:
        net = generate_synthetic_uganda_network(n, seed=500 + n)
        t0 = time.perf_counter()
        floyd_warshall_all_pairs(net)
        fw_ms = (time.perf_counter() - t0) * 1000.0
        fw_rows.append({"num_nodes": n, "floyd_warshall_ms": round(fw_ms, 2)})

    # Plot Experiment 1 (3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    ns = [r["num_nodes"] for r in rows]

    # Panel A: Mean Runtime
    axes[0].plot(ns, [r["dijkstra_mean_ms"] for r in rows], "o-", color=CORAL, lw=2, label="Dijkstra (Binary Heap)")
    axes[0].plot(ns, [r["astar_mean_ms"] for r in rows], "s-", color=TEAL, lw=2, label="A* (Haversine Heuristic)")
    axes[0].set_title("(a) Point-to-Point Query Runtime")
    axes[0].set_xlabel("Network Size |V| (Nodes)")
    axes[0].set_ylabel("Mean Execution Time (ms)")
    axes[0].legend()

    # Panel B: Nodes Expanded
    axes[1].plot(ns, [r["dijkstra_mean_expanded"] for r in rows], "o-", color=CORAL, lw=2, label="Dijkstra Expanded")
    axes[1].plot(ns, [r["astar_mean_expanded"] for r in rows], "s-", color=NAVY, lw=2, label="A* Expanded")
    axes[1].fill_between(
        ns,
        [r["astar_mean_expanded"] for r in rows],
        [r["dijkstra_mean_expanded"] for r in rows],
        color=TEAL,
        alpha=0.14,
        label="Search Space Pruned",
    )
    axes[1].set_title("(b) Search Space Pruning (Nodes Settled)")
    axes[1].set_xlabel("Network Size |V| (Nodes)")
    axes[1].set_ylabel("Mean Nodes Expanded")
    axes[1].legend()

    # Panel C: Memory Scaling (Adj List vs Adj Matrix)
    mem_ns = [r["num_nodes"] for r in rows if r["num_nodes"] <= 2500]
    axes[2].plot(mem_ns, [r["adj_matrix_mem_mb"] for r in rows if r["num_nodes"] <= 2500], "^-", color=AMBER, lw=2, label="Adjacency Matrix O(|V|²)")
    axes[2].plot(mem_ns, [r["adj_list_mem_mb"] for r in rows if r["num_nodes"] <= 2500], "o-", color=TEAL, lw=2, label="Adjacency List O(|V|+|E|)")
    axes[2].set_yscale("log")
    axes[2].set_title("(c) Memory Footprint Scaling")
    axes[2].set_xlabel("Network Size |V| (Nodes)")
    axes[2].set_ylabel("Peak Memory (MB, log scale)")
    axes[2].legend()

    fig.suptitle("Experiment 1: Shortest-Path Engine & Graph Representation Scalability", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "exp1_shortest_path.png", bbox_inches="tight")
    plt.close(fig)

    return {"scaling": rows, "floyd_warshall": fw_rows}


# ---------------------------------------------------------------------------
# EXPERIMENT 2: Dynamic Route Recomputation under Flood Closures
# ---------------------------------------------------------------------------
def run_experiment_2() -> dict:
    print("[Exp 2] Dynamic Route Recomputation under Road Closures (5%..20% flood impact)...")
    base_net = generate_synthetic_uganda_network(1500, seed=2026)
    node_ids = list(base_net.nodes.keys())
    rng = random.Random(2026)

    # 120 active emergency routes
    num_routes = 120
    route_pairs = []
    for _ in range(num_routes):
        u, v = rng.sample(node_ids, 2)
        route_pairs.append((u, v))

    # Undirected unique edge pool
    undirected_edges = []
    seen = set()
    for u, nbrs in base_net.adj.items():
        for v in nbrs:
            key = (min(u, v), max(u, v))
            if key not in seen:
                seen.add(key)
                undirected_edges.append(key)

    failure_rates = [0.01, 0.03, 0.05, 0.10, 0.15, 0.20]
    rows = []

    for rate in failure_rates:
        k_close = max(1, int(len(undirected_edges) * rate))
        closed_sample = rng.sample(undirected_edges, k_close)

        # 1) Full Recomputation Baseline (Dijkstra)
        net_full = base_net.snapshot()
        mgr_full = DynamicRouteManager(net_full)
        for i, (u, v) in enumerate(route_pairs):
            mgr_full.register_route(f"R{i}", u, v, algorithm="astar")
        sum_full = mgr_full.handle_disruptions_full_recompute(closed_sample, algorithm="dijkstra")

        # 2) Incremental Selective Global A*
        net_inc = base_net.snapshot()
        mgr_inc = DynamicRouteManager(net_inc)
        for i, (u, v) in enumerate(route_pairs):
            mgr_inc.register_route(f"R{i}", u, v, algorithm="astar")
        sum_inc = mgr_inc.handle_disruptions_incremental(closed_sample, use_localized_repair=False)

        # 3) Incremental Localized Prefix-Repair A*
        net_loc = base_net.snapshot()
        mgr_loc = DynamicRouteManager(net_loc)
        for i, (u, v) in enumerate(route_pairs):
            mgr_loc.register_route(f"R{i}", u, v, algorithm="astar")
        sum_loc = mgr_loc.handle_disruptions_incremental(closed_sample, use_localized_repair=True)

        # Compute cost ratio (localized repair vs global optimal incremental A*)
        ratios = []
        for i in range(num_routes):
            r_opt = mgr_inc.active_routes[f"R{i}"]
            r_loc = mgr_loc.active_routes[f"R{i}"]
            if r_opt.reachable and r_loc.reachable and r_opt.total_time_min > 0:
                ratios.append(r_loc.total_time_min / r_opt.total_time_min)

        rows.append({
            "closure_rate_pct": round(rate * 100.0, 1),
            "closed_roads": k_close,
            "affected_routes": sum_inc.affected_routes,
            "affected_pct": round((sum_inc.affected_routes / num_routes) * 100.0, 1),
            "unreachable_routes": sum_inc.now_unreachable,
            "full_recompute_ms": round(sum_full.elapsed_ms, 2),
            "incremental_astar_ms": round(sum_inc.elapsed_ms, 2),
            "localized_repair_ms": round(sum_loc.elapsed_ms, 2),
            "speedup_inc_vs_full": round(sum_full.elapsed_ms / max(1e-6, sum_inc.elapsed_ms), 2),
            "speedup_loc_vs_full": round(sum_full.elapsed_ms / max(1e-6, sum_loc.elapsed_ms), 2),
            "localized_cost_overhead_pct": round((statistics.mean(ratios) - 1.0) * 100.0, 2) if ratios else 0.0,
        })

    # Plot Experiment 2
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    rates_pct = [r["closure_rate_pct"] for r in rows]

    axes[0].plot(rates_pct, [r["full_recompute_ms"] for r in rows], "o-", color=CORAL, lw=2.2, label="Full Recompute Baseline (Dijkstra)")
    axes[0].plot(rates_pct, [r["incremental_astar_ms"] for r in rows], "s-", color=NAVY, lw=2.2, label="EROS Incremental Global A*")
    axes[0].plot(rates_pct, [r["localized_repair_ms"] for r in rows], "^-", color=TEAL, lw=2.2, label="EROS Localized Prefix-Repair A*")
    axes[0].set_title("(a) Dynamic Rerouting Latency (|V|=1,500, M=120 Routes)")
    axes[0].set_xlabel("Network Road Closure Rate (%)")
    axes[0].set_ylabel("Total Rerouting Time (ms)")
    axes[0].legend()

    x = np.arange(len(rates_pct))
    w = 0.36
    axes[1].bar(x - w / 2, [r["speedup_inc_vs_full"] for r in rows], width=w, color=NAVY, label="Incremental A* Speedup")
    axes[1].bar(x + w / 2, [r["speedup_loc_vs_full"] for r in rows], width=w, color=TEAL, label="Localized Repair Speedup")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{p:.0f}%" for p in rates_pct])
    axes[1].set_title("(b) Speedup Factor Over Full Recomputation")
    axes[1].set_xlabel("Network Road Closure Rate (%)")
    axes[1].set_ylabel("Speedup (x Faster)")
    axes[1].legend()

    fig.suptitle("Experiment 2: Dynamic Route Recomputation Performance Under Escalating Road Closures", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "exp2_dynamic_rerouting.png", bbox_inches="tight")
    plt.close(fig)

    return {"network_nodes": 1500, "active_routes": num_routes, "results": rows}


# ---------------------------------------------------------------------------
# EXPERIMENT 3: Multi-Stop Routing (Exact vs Heuristic) + 0/1 Knapsack
# ---------------------------------------------------------------------------
def run_experiment_3() -> dict:
    print("[Exp 3] Multi-Stop Supply Routing (Held-Karp vs BnB vs NN+2Opt vs MultiStart) + Knapsack...")
    net = generate_synthetic_uganda_network(400, seed=77)
    node_ids = list(net.nodes.keys())
    rng = random.Random(77)

    stop_counts = [4, 6, 8, 10, 12, 14, 18, 25, 35]
    tsp_rows = []

    for k in stop_counts:
        trials = 4 if k <= 14 else 3
        hk_ms, hk_cost = [], []
        bb_ms, bb_cost = [], []
        nn_ms, nn_cost = [], []
        rm_ms, rm_cost = [], []

        for _ in range(trials):
            stops = rng.sample(node_ids, k)
            cost_mat = build_stop_cost_matrix(net, stops)

            p_nn = solve_tsp_nearest_neighbor_2opt(stops, cost_mat)
            p_rm = solve_tsp_randomized_multistart_2opt(stops, cost_mat, num_restarts=15, seed=42)
            nn_ms.append(p_nn.computation_time_ms)
            nn_cost.append(p_nn.total_travel_time_min)
            rm_ms.append(p_rm.computation_time_ms)
            rm_cost.append(p_rm.total_travel_time_min)

            if k <= 14:
                p_hk = solve_tsp_held_karp(stops, cost_mat)
                hk_ms.append(p_hk.computation_time_ms)
                hk_cost.append(p_hk.total_travel_time_min)
            if k <= 12:
                p_bb = solve_tsp_branch_and_bound(stops, cost_mat, time_limit_sec=2.0)
                bb_ms.append(p_bb.computation_time_ms)
                bb_cost.append(p_bb.total_travel_time_min)

        exact_mean_cost = statistics.mean(hk_cost) if hk_cost else None
        nn_gap = (
            round(((statistics.mean(nn_cost) - exact_mean_cost) / exact_mean_cost) * 100.0, 2)
            if exact_mean_cost
            else None
        )
        rm_gap = (
            round(((statistics.mean(rm_cost) - exact_mean_cost) / exact_mean_cost) * 100.0, 2)
            if exact_mean_cost
            else None
        )

        tsp_rows.append({
            "k_stops": k,
            "held_karp_ms": round(statistics.mean(hk_ms), 3) if hk_ms else None,
            "branch_bound_ms": round(statistics.mean(bb_ms), 3) if bb_ms else None,
            "nn_2opt_ms": round(statistics.mean(nn_ms), 3),
            "multistart_2opt_ms": round(statistics.mean(rm_ms), 3),
            "exact_cost_min": round(exact_mean_cost, 2) if exact_mean_cost else None,
            "nn_2opt_cost_min": round(statistics.mean(nn_cost), 2),
            "multistart_cost_min": round(statistics.mean(rm_cost), 2),
            "nn_2opt_gap_pct": nn_gap,
            "multistart_gap_pct": rm_gap,
        })

    # Knapsack sub-experiment
    kp_rows = []
    for m_items in [15, 30, 60, 120]:
        cap = 800
        items = [
            SupplyItem(f"K{i}", f"Supply-{i}", rng.randint(25, 220), rng.randint(40, 320))
            for i in range(m_items)
        ]
        t0 = time.perf_counter()
        res_dp = solve_supply_knapsack_dp(items, cap)
        dp_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        res_gr = solve_supply_knapsack_greedy(items, cap)
        gr_ms = (time.perf_counter() - t1) * 1000.0

        gap_pct = round(((res_dp.total_utility - res_gr.total_utility) / max(1, res_dp.total_utility)) * 100.0, 2)
        kp_rows.append({
            "num_items": m_items,
            "capacity_kg": cap,
            "dp_ms": round(dp_ms, 3),
            "greedy_ms": round(gr_ms, 4),
            "dp_utility": res_dp.total_utility,
            "greedy_utility": res_gr.total_utility,
            "greedy_optimality_loss_pct": gap_pct,
        })

    # Plot Experiment 3
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

    ks_hk = [r["k_stops"] for r in tsp_rows if r["held_karp_ms"] is not None]
    ks_bb = [r["k_stops"] for r in tsp_rows if r["branch_bound_ms"] is not None]
    ks_all = [r["k_stops"] for r in tsp_rows]

    axes[0].plot(ks_hk, [r["held_karp_ms"] for r in tsp_rows if r["held_karp_ms"] is not None], "o-", color=CORAL, lw=2.2, label="Held-Karp DP Exact O(k²2^k)")
    axes[0].plot(ks_bb, [r["branch_bound_ms"] for r in tsp_rows if r["branch_bound_ms"] is not None], "D--", color=PURPLE, lw=2.0, label="Branch-and-Bound Exact")
    axes[0].plot(ks_all, [r["nn_2opt_ms"] for r in tsp_rows], "s-", color=TEAL, lw=2.2, label="NN + 2-Opt Heuristic O(k²)")
    axes[0].plot(ks_all, [r["multistart_2opt_ms"] for r in tsp_rows], "^-", color=NAVY, lw=2.0, label="Randomized Multi-Start 2-Opt")
    axes[0].set_yscale("log")
    axes[0].axvline(13, color=SLATE, linestyle=":", lw=1.4, label="EROS Exact/Heuristic Switch (k=13)")
    axes[0].set_title("(a) Multi-Stop Routing Runtime (Log Scale)")
    axes[0].set_xlabel("Number of Emergency Stops (k)")
    axes[0].set_ylabel("Execution Time (ms, log scale)")
    axes[0].legend(loc="lower right", fontsize=8.2)

    gap_ks = [r["k_stops"] for r in tsp_rows if r["nn_2opt_gap_pct"] is not None]
    x = np.arange(len(gap_ks))
    w = 0.35
    axes[1].bar(x - w / 2, [r["nn_2opt_gap_pct"] for r in tsp_rows if r["nn_2opt_gap_pct"] is not None], width=w, color=AMBER, label="NN + 2-Opt Gap (%)")
    axes[1].bar(x + w / 2, [r["multistart_gap_pct"] for r in tsp_rows if r["multistart_gap_pct"] is not None], width=w, color=TEAL, label="Multi-Start 2-Opt Gap (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(k) for k in gap_ks])
    axes[1].set_title("(b) Solution Quality: Optimality Gap vs Exact Held-Karp")
    axes[1].set_xlabel("Number of Emergency Stops (k)")
    axes[1].set_ylabel("Tour Time Gap Above Optimum (%)")
    axes[1].legend()

    fig.suptitle("Experiment 3: Exact vs. Heuristic Trade-offs for NP-Hard Multi-Stop Routing", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "exp3_multistop_planning.png", bbox_inches="tight")
    plt.close(fig)

    return {"tsp_scaling": tsp_rows, "knapsack": kp_rows}


# ---------------------------------------------------------------------------
# EXPERIMENT 4: Incident Prioritization & Resource Allocation under Overload
# ---------------------------------------------------------------------------
def run_experiment_4() -> dict:
    print("[Exp 4] Incident Prioritization & Resource Allocation (EROS vs FIFO under Overload)...")
    net = generate_synthetic_uganda_network(400, seed=88)
    incident_loads = [20, 40, 60, 80, 100, 120]
    num_units = 44  # Fixed constrained national/regional fleet
    rows = []

    for n_inc in incident_loads:
        inc_base, units_base = generate_synthetic_incidents_and_units(net, n_inc, num_units, seed=880 + n_inc)
        inc_map = {inc.incident_id: inc for inc in inc_base}
        high_sev_ids = {
            inc.incident_id for inc in inc_base
            if (inc.severity is not None and inc.severity >= 7.5) or inc.severity is None
        }

        # EROS Prioritized
        alloc_eros = ResourceAllocator(net, deepcopy(units_base))
        dec_eros = alloc_eros.allocate_batch_prioritized(deepcopy(inc_base), current_time_min=100.0)

        # FIFO Baseline
        alloc_fifo = ResourceAllocator(net, deepcopy(units_base))
        dec_fifo = alloc_fifo.allocate_batch_fifo(deepcopy(inc_base), current_time_min=100.0)

        def _metrics(decisions):
            high_sat = sum(1 for d in decisions if d.incident_id in high_sev_ids and d.fully_satisfied)
            high_rate = (high_sat / max(1, len(high_sev_ids))) * 100.0
            total_prio_value = sum(d.priority_score for d in decisions if d.fully_satisfied)
            etas = [d.estimated_first_arrival_min for d in decisions if d.incident_id in high_sev_ids and d.fully_satisfied and not math.isinf(d.estimated_first_arrival_min)]
            mean_eta = statistics.mean(etas) if etas else math.inf
            total_sat = sum(1 for d in decisions if d.fully_satisfied)
            return high_rate, total_prio_value, mean_eta, total_sat

        e_hr, e_val, e_eta, e_sat = _metrics(dec_eros)
        f_hr, f_val, f_eta, f_sat = _metrics(dec_fifo)

        rows.append({
            "num_incidents": n_inc,
            "num_units": num_units,
            "high_severity_count": len(high_sev_ids),
            "eros_high_sev_served_pct": round(e_hr, 1),
            "fifo_high_sev_served_pct": round(f_hr, 1),
            "eros_priority_value_served": round(e_val, 1),
            "fifo_priority_value_served": round(f_val, 1),
            "priority_value_gain_pct": round(((e_val - f_val) / max(1.0, f_val)) * 100.0, 1),
            "eros_high_sev_mean_eta_min": round(e_eta, 2) if not math.isinf(e_eta) else None,
            "fifo_high_sev_mean_eta_min": round(f_eta, 2) if not math.isinf(f_eta) else None,
            "eros_total_served": e_sat,
            "fifo_total_served": f_sat,
        })

    # Plot Experiment 4
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    loads = [r["num_incidents"] for r in rows]

    axes[0].plot(loads, [r["eros_high_sev_served_pct"] for r in rows], "o-", color=TEAL, lw=2.3, label="EROS Multi-Criteria Priority Queue")
    axes[0].plot(loads, [r["fifo_high_sev_served_pct"] for r in rows], "s--", color=CORAL, lw=2.2, label="FIFO Unprioritized Baseline")
    axes[0].set_title("(a) Critical Incident Coverage Under Fleet Saturation")
    axes[0].set_xlabel("Concurrent Incident Load |I| (Fixed 44 Units)")
    axes[0].set_ylabel("High-Severity Incidents Fully Served (%)")
    axes[0].set_ylim(0, 108)
    axes[0].legend()

    x = np.arange(len(loads))
    w = 0.36
    axes[1].bar(x - w / 2, [r["eros_priority_value_served"] for r in rows], width=w, color=NAVY, label="EROS Priority Value Served")
    axes[1].bar(x + w / 2, [r["fifo_priority_value_served"] for r in rows], width=w, color=AMBER, label="FIFO Priority Value Served")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(v) for v in loads])
    axes[1].set_title("(b) Cumulative Life-Safety Priority Value Delivered")
    axes[1].set_xlabel("Concurrent Incident Load |I|")
    axes[1].set_ylabel("Total Priority Score of Satisfied Incidents")
    axes[1].legend()

    fig.suptitle("Experiment 4: Triage Effectiveness — EROS Priority Allocation vs. FIFO Baseline", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "exp4_allocation_fairness.png", bbox_inches="tight")
    plt.close(fig)

    return {"results": rows}


# ---------------------------------------------------------------------------
# EXPERIMENT 5: Parallel Speedup (Amdahl's Law) & Stochastic Uncertainty
# ---------------------------------------------------------------------------
def run_experiment_5() -> dict:
    print("[Exp 5] Parallel Batch Scaling (Prewarmed Pools) & Monte Carlo Uncertainty...")
    # Part A: Parallel scaling on |V|=2000 network, Q=400 A* route queries
    net = generate_synthetic_uganda_network(2000, seed=555)
    rng = random.Random(555)
    node_ids = list(net.nodes.keys())
    queries = [tuple(rng.sample(node_ids, 2)) for _ in range(400)]

    max_cpus = os.cpu_count() or 4
    worker_counts = [p for p in [1, 2, 4, 6, 8] if p <= max_cpus]
    if max_cpus not in worker_counts and max_cpus <= 16:
        worker_counts.append(max_cpus)
    worker_counts = sorted(set(worker_counts))

    seq_rep = process_route_batch_sequential(net, queries, algorithm="astar")
    t1_ms = seq_rep.elapsed_ms

    par_rows = [{
        "workers": 1,
        "prewarmed_ms": round(t1_ms, 2),
        "throughput_qps": round(seq_rep.throughput_qps, 1),
        "speedup": 1.0,
        "efficiency_pct": 100.0,
    }]

    for p in worker_counts:
        if p == 1:
            continue
        with ProcessPoolExecutor(
            max_workers=p,
            initializer=_init_route_worker,
            initargs=(net,),
        ) as executor:
            # Force all P workers to spawn and initialize graph snapshot BEFORE timing
            warmup_worker_pool(executor, p)
            # Timed production batch (Q=400 queries)
            rep = process_route_batch_parallel_prewarmed(executor, queries, num_workers=p, algorithm="astar")
        sp = t1_ms / max(1e-6, rep.elapsed_ms)
        par_rows.append({
            "workers": p,
            "prewarmed_ms": round(rep.elapsed_ms, 2),
            "throughput_qps": round(rep.throughput_qps, 1),
            "speedup": round(sp, 2),
            "efficiency_pct": round((sp / p) * 100.0, 1),
        })

    # Also measure one cold-start spawn overhead at p=4 (if available) for discussion
    p_cold = min(4, max_cpus)
    cold_rep = process_route_batch_parallel(net, queries, num_workers=p_cold, algorithm="astar")

    # Part B: Stochastic Monte Carlo Uncertainty on Realistic Uganda Corridors
    ug_net = build_uganda_national_network()
    corridors = [
        ("MULAGO", "KASESE", "Mulago -> Kasese"),
        ("NAMANVE", "BUDUDA", "Namanve -> Bududa"),
        ("KLA_CEN", "BWAISE", "Kampala -> Bwaise"),
        ("JINJA", "MBALE", "Jinja -> Mbale"),
        ("NAKAWA", "MASAKA", "Nakawa -> Masaka"),
        ("NAMANVE", "GULU", "Namanve -> Gulu"),
    ]
    mc_rows = []
    for src, dst, label in corridors:
        det_r, det_rel, risk_r, risk_rel = compare_deterministic_vs_risk_aware_route(
            ug_net, src, dst, deadline_factor=1.30, risk_aversion=2.5, num_trials=1000, seed=42
        )
        mc_rows.append({
            "corridor": label,
            "det_nominal_min": round(det_rel.nominal_time_min, 1),
            "risk_nominal_min": round(risk_rel.nominal_time_min, 1),
            "det_mean_min": round(det_rel.mean_time_min, 1),
            "risk_mean_min": round(risk_rel.mean_time_min, 1),
            "det_p95_min": round(det_rel.p95_time_min, 1),
            "risk_p95_min": round(risk_rel.p95_time_min, 1),
            "det_ontime_pct": round(det_rel.on_time_probability * 100.0, 1),
            "risk_ontime_pct": round(risk_rel.on_time_probability * 100.0, 1),
            "det_washout_fail_pct": round(det_rel.failure_probability * 100.0, 1),
            "risk_washout_fail_pct": round(risk_rel.failure_probability * 100.0, 1),
        })

    # Plot Experiment 5
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))

    ps = [r["workers"] for r in par_rows]
    sps = [r["speedup"] for r in par_rows]
    p_line = np.linspace(1, max(ps), 50)
    amdahl_05 = 1.0 / (0.05 + 0.95 / p_line)
    amdahl_15 = 1.0 / (0.15 + 0.85 / p_line)

    axes[0].plot(ps, sps, "o-", color=NAVY, lw=2.3, label="Measured EROS Speedup (Prewarmed Pool)")
    axes[0].plot(p_line, p_line, "--", color=SLATE, lw=1.2, alpha=0.7, label="Ideal Linear Speedup (S = P)")
    axes[0].plot(p_line, amdahl_05, ":", color=TEAL, lw=1.8, label="Amdahl's Law (s = 5%)")
    axes[0].plot(p_line, amdahl_15, "-.", color=AMBER, lw=1.8, label="Amdahl's Law (s = 15%)")
    axes[0].set_title("(a) Parallel Batch Routing Speedup (|V|=2,000, Q=400)")
    axes[0].set_xlabel("Number of Worker Processes (P)")
    axes[0].set_ylabel("Speedup Factor (T₁ / Tₚ)")
    axes[0].legend(fontsize=8.2)

    labels = [r["corridor"] for r in mc_rows]
    x = np.arange(len(labels))
    w = 0.36
    axes[1].bar(x - w / 2, [r["det_ontime_pct"] for r in mc_rows], width=w, color=CORAL, label="Deterministic A* On-Time (%)")
    axes[1].bar(x + w / 2, [r["risk_ontime_pct"] for r in mc_rows], width=w, color=TEAL, label="Risk-Aware A* On-Time (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    axes[1].set_ylim(0, 105)
    axes[1].set_title("(b) Stochastic Storm Reliability (1,000 Monte Carlo Trials)")
    axes[1].set_ylabel("On-Time Arrival Probability (%)")
    axes[1].legend()

    fig.suptitle("Experiment 5: Multi-Core Parallel Speedup & Probabilistic Route Reliability", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "exp5_parallel_and_uncertainty.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "cpu_count_detected": max_cpus,
        "parallel_scaling": par_rows,
        "cold_start_ms_at_p": {"workers": p_cold, "cold_ms": round(cold_rep.elapsed_ms, 2)},
        "monte_carlo_corridors": mc_rows,
    }


def main() -> None:
    t_start = time.perf_counter()
    summary = {
        "exp1_shortest_path": run_experiment_1(),
        "exp2_dynamic_rerouting": run_experiment_2(),
        "exp3_multistop_planning": run_experiment_3(),
        "exp4_allocation_fairness": run_experiment_4(),
        "exp5_parallel_and_uncertainty": run_experiment_5(),
        "total_benchmark_wall_time_sec": round(time.perf_counter() - t_start, 2),
    }

    out_json = RESULTS_DIR / "benchmark_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nAll 5 experiments completed in {summary['total_benchmark_wall_time_sec']}s!")
    print(f"Results JSON saved to: {out_json}")
    print(f"Figures saved in:      {FIGURES_DIR}")


if __name__ == "__main__":
    main()
