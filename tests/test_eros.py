"""
Comprehensive Unit & Algorithmic Invariant Test Suite for EROS.

Verifies:
    - Graph topology, DSU connectivity, and Tarjan bridge detection
    - Divide-and-Conquer KD-Tree exact equivalence with brute-force k-NN
    - Exact optimality agreement between Dijkstra, A*, and Floyd-Warshall
    - Dynamic road closure recomputation & unreachable detection
    - Incident priority ordering, anti-starvation aging, incomplete report imputation
    - 0/1 Knapsack DP exactness vs exhaustive subset enumeration
    - Multi-stop Held-Karp DP & Branch-and-Bound exact optimality agreement
    - Monte Carlo reproducibility and risk-aware routing sanity
    - Parallel batch processing result equivalence with sequential execution
"""

from __future__ import annotations

import itertools
import math
import pytest

from eros.datasets import (
    build_uganda_crisis_scenario,
    build_uganda_national_network,
    generate_synthetic_uganda_network,
)
from eros.models import Incident, IncidentType, LocationNode, NodeType, SupplyItem, UnitType, haversine_km
from eros.parallel import (
    ingest_incidents_concurrently,
    process_route_batch_parallel,
    process_route_batch_sequential,
)
from eros.planning import (
    build_stop_cost_matrix,
    plan_multi_stop_route,
    solve_tsp_branch_and_bound,
    solve_tsp_held_karp,
    solve_tsp_nearest_neighbor_2opt,
)
from eros.prioritization import (
    IncidentPriorityQueue,
    ResourceAllocator,
    compute_priority_score,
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


def test_graph_connectivity_and_bridges() -> None:
    net = build_uganda_national_network()
    dsu = net.build_connectivity_dsu()
    assert dsu.num_components == 1
    assert dsu.connected("KLA_CEN", "ARUA")
    assert dsu.connected("ENTEBBE", "BUDUDA")

    bridges = net.find_critical_bridges()
    # Bududa only connects to Mbale, and Arua only connects to Gulu in the Uganda network
    assert ("BUDUDA", "MBALE") in bridges
    assert ("ARUA", "GULU") in bridges

    # Closing the bridge disconnects Bududa
    net.set_road_closure("MBALE", "BUDUDA", closed=True)
    dsu_after = net.build_connectivity_dsu()
    assert dsu_after.num_components == 2
    assert not dsu_after.connected("MBALE", "BUDUDA")


def test_kdtree_matches_bruteforce() -> None:
    net = generate_synthetic_uganda_network(120, seed=7)
    locs = list(net.nodes.values())
    kd = SpatialKDTree(locs)

    queries = [(0.31, 32.58), (2.77, 32.29), (-0.61, 30.65), (1.08, 34.18)]
    for qlat, qlon in queries:
        kd_res = kd.k_nearest(qlat, qlon, k=5)
        brute = sorted(
            [(loc, haversine_km(qlat, qlon, loc.lat, loc.lon)) for loc in locs],
            key=lambda x: x[1],
        )[:5]
        assert len(kd_res) == 5
        for (_, d_kd), (_, d_bf) in zip(kd_res, brute):
            assert math.isclose(d_kd, d_bf, rel_tol=1e-7, abs_tol=1e-7)


def test_dijkstra_astar_floyd_warshall_exact_agreement() -> None:
    net = build_uganda_national_network()
    node_ids, fw_mat = floyd_warshall_all_pairs(net)
    idx = {nid: i for i, nid in enumerate(node_ids)}

    pairs = [
        ("NAMANVE", "KASESE"),
        ("KLA_CEN", "ARUA"),
        ("ENTEBBE", "BUDUDA"),
        ("KABALE", "SOROTI"),
        ("MULAGO", "BWAISE"),
    ]
    for src, dst in pairs:
        r_d = dijkstra_shortest_path(net, src, dst)
        r_a = astar_shortest_path(net, src, dst)
        fw_t = fw_mat[idx[src]][idx[dst]]
        assert r_d.reachable and r_a.reachable
        assert math.isclose(r_d.total_time_min, r_a.total_time_min, rel_tol=1e-6)
        assert math.isclose(r_d.total_time_min, fw_t, rel_tol=1e-6)
        # Admissible A* should never expand more nodes than Dijkstra (ties possible on tiny paths)
        assert r_a.nodes_expanded <= r_d.nodes_expanded + 1


def test_dynamic_route_recomputation_and_closure() -> None:
    net = build_uganda_national_network()
    mgr = DynamicRouteManager(net)
    r_before = mgr.register_route("R1", "MULAGO", "BWAISE")
    assert r_before.path == ["MULAGO", "BWAISE"]

    # Close direct Mulago-Bwaise flooded link
    summary = mgr.handle_disruptions_incremental(closed_edges=[("MULAGO", "BWAISE")])
    assert summary.affected_routes == 1
    assert summary.rerouted_successfully == 1
    r_after = mgr.active_routes["R1"]
    assert r_after.reachable
    assert r_after.path != ["MULAGO", "BWAISE"]
    assert r_after.total_time_min > r_before.total_time_min


def test_priority_queue_aging_and_incomplete_report() -> None:
    inc_complete_low = Incident(
        "I1", "KLA_CEN", IncidentType.ROAD_ACCIDENT, 4.0, 5, 0.2, report_time_min=0.0, confidence=1.0
    )
    inc_complete_high = Incident(
        "I2", "BWAISE", IncidentType.FLOOD, 9.5, 1000, 0.9, report_time_min=10.0, confidence=1.0
    )
    inc_incomplete = Incident(
        "I3", "SOROTI", IncidentType.DISEASE_OUTBREAK, None, None, 0.8, report_time_min=5.0, confidence=0.4
    )

    pq = IncidentPriorityQueue()
    s1 = pq.push_or_update(inc_complete_low, current_time_min=15.0)
    s2 = pq.push_or_update(inc_complete_high, current_time_min=15.0)
    s3 = pq.push_or_update(inc_incomplete, current_time_min=15.0)

    assert s2 > s3 > s1
    top_inc, _ = pq.pop_highest()
    assert top_inc.incident_id == "I2"

    # Verify aging increases score over time
    s1_later = compute_priority_score(inc_complete_low, current_time_min=180.0)
    assert s1_later > s1


def test_knapsack_dp_exactness() -> None:
    items = [
        SupplyItem("A", "Kit A", 10, 60),
        SupplyItem("B", "Kit B", 20, 100),
        SupplyItem("C", "Kit C", 30, 120),
        SupplyItem("D", "Kit D", 15, 75),
        SupplyItem("E", "Kit E", 25, 115),
    ]
    cap = 50
    res_dp = solve_supply_knapsack_dp(items, cap)
    res_gr = solve_supply_knapsack_greedy(items, cap)

    # Brute-force check over all 2^5 subsets
    best_bf = 0
    for r in range(len(items) + 1):
        for combo in itertools.combinations(items, r):
            if sum(x.weight_kg for x in combo) <= cap:
                best_bf = max(best_bf, sum(x.utility_score for x in combo))

    assert res_dp.total_utility == best_bf
    assert res_dp.total_weight_kg <= cap
    assert res_gr.total_utility <= res_dp.total_utility
    assert res_gr.total_utility >= 0.5 * res_dp.total_utility


def test_multistop_exact_solvers_agree() -> None:
    net = build_uganda_national_network()
    stops = ["NAMANVE", "BWAISE", "JINJA", "MBALE", "SOROTI", "LUWERO", "MASAKA"]
    cost = build_stop_cost_matrix(net, stops)

    p_hk = solve_tsp_held_karp(stops, cost)
    p_bb = solve_tsp_branch_and_bound(stops, cost)
    p_heur = solve_tsp_nearest_neighbor_2opt(stops, cost)
    p_rand = solve_tsp_randomized_multistart_2opt(stops, cost, num_restarts=10, seed=42)

    assert p_hk.feasible and p_bb.feasible and p_heur.feasible and p_rand.feasible
    assert math.isclose(p_hk.total_travel_time_min, p_bb.total_travel_time_min, rel_tol=1e-6)
    # Heuristics cannot beat the exact optimum
    assert p_heur.total_travel_time_min + 1e-6 >= p_hk.total_travel_time_min
    assert p_rand.total_travel_time_min + 1e-6 >= p_hk.total_travel_time_min
    # Adaptive selector works
    p_auto = plan_multi_stop_route(net, "NAMANVE", stops[1:], method="auto")
    assert math.isclose(p_auto.total_travel_time_min, p_hk.total_travel_time_min, rel_tol=1e-6)


def test_uncertainty_and_parallel_equivalence() -> None:
    net, incidents, units, _ = build_uganda_crisis_scenario()
    det_r, det_rel, risk_r, risk_rel = compare_deterministic_vs_risk_aware_route(
        net, "MULAGO", "KASESE", num_trials=300, seed=123
    )
    assert det_r.reachable and risk_r.reachable
    assert 0.0 <= det_rel.on_time_probability <= 1.0
    assert 0.0 <= risk_rel.on_time_probability <= 1.0

    # Concurrent incident ingestion
    scored = ingest_incidents_concurrently(incidents, current_time_min=30.0, max_threads=2)
    assert len(scored) == len(incidents)
    assert scored[0][1] >= scored[-1][1]

    # Parallel batch routes match sequential results
    nodes = list(net.nodes.keys())
    queries = [(nodes[i % len(nodes)], nodes[(i * 5 + 3) % len(nodes)]) for i in range(20)]
    seq = process_route_batch_sequential(net, queries, algorithm="astar")
    par = process_route_batch_parallel(net, queries, num_workers=2, algorithm="astar")
    assert len(seq.results) == len(par.results) == 20
    for rs, rp in zip(seq.results, par.results):
        assert math.isclose(rs.total_time_min, rp.total_time_min, rel_tol=1e-7)
