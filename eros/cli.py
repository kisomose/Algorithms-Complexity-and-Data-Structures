"""
Command-Line Demonstration Interface for EROS.

Showcases every core algorithmic module on the synthetic Uganda multi-hazard
disaster scenario with clear formatted input/output telemetry.
"""

from __future__ import annotations

from pathlib import Path
import argparse

from .datasets import build_uganda_crisis_scenario, export_scenario_json
from .models import NodeType
from .parallel import process_route_batch_parallel, process_route_batch_sequential
from .planning import build_stop_cost_matrix, plan_multi_stop_route
from .prioritization import (
    ResourceAllocator,
    solve_supply_knapsack_dp,
    solve_supply_knapsack_greedy,
)
from .routing import (
    DynamicRouteManager,
    astar_shortest_path,
    dijkstra_shortest_path,
)
from .spatial import SpatialKDTree
from .uncertainty import (
    compare_deterministic_vs_risk_aware_route,
    solve_tsp_randomized_multistart_2opt,
)


def run_demo() -> None:
    print("=" * 78)
    print("  EROS: Emergency Response Optimization System for Uganda — Live Demo")
    print("=" * 78)

    net, incidents, units, supplies = build_uganda_crisis_scenario()
    data_file = export_scenario_json(Path("data"))
    print(f"\n[1] Dynamic Road Network Loaded (Exported synthetic dataset -> {data_file})")
    print(f"    Nodes: {net.num_nodes} | Directed Road Links: {net.num_edges}")
    dsu = net.build_connectivity_dsu()
    bridges = net.find_critical_bridges()
    print(f"    Connected Components (DSU): {dsu.num_components}")
    print(f"    Critical Single-Point-of-Failure Road Bridges (Tarjan): {bridges}")

    # 2. Divide-and-Conquer Spatial KD-Tree
    hospitals = net.get_nodes_by_type(NodeType.HOSPITAL)
    kd = SpatialKDTree(hospitals)
    bwaise = net.nodes["BWAISE"]
    nearest_hosps = kd.k_nearest(bwaise.lat, bwaise.lon, k=3)
    print("\n[2] Divide-and-Conquer 2D KD-Tree: 3 Nearest Hospitals to Bwaise Flood Zone")
    for loc, dist_km in nearest_hosps:
        print(f"    - {loc.name} ({loc.node_id}): {dist_km:.2f} km straight-line")

    # 3. Shortest-Path Routing: Dijkstra vs A*
    print("\n[3] Shortest-Path Routing Engine: Namanve Relief Depot -> Kasese Flood Zone")
    r_dijk = dijkstra_shortest_path(net, "NAMANVE", "KASESE")
    r_astar = astar_shortest_path(net, "NAMANVE", "KASESE")
    print(
        f"    Dijkstra : time={r_dijk.total_time_min:.2f} min | dist={r_dijk.total_distance_km:.1f} km | "
        f"expanded={r_dijk.nodes_expanded} | path={' -> '.join(r_dijk.path)}"
    )
    print(
        f"    A* Search: time={r_astar.total_time_min:.2f} min | dist={r_astar.total_distance_km:.1f} km | "
        f"expanded={r_astar.nodes_expanded} | path={' -> '.join(r_astar.path)}"
    )

    # 4. Dynamic Route Recomputation after Flood/Road Closures
    print("\n[4] Dynamic Route Recomputation: Flash Flood Closes Fort Portal-Kasese & Mulago-Bwaise")
    mgr = DynamicRouteManager(net)
    mgr.register_route("R-KASESE", "NAMANVE", "KASESE")
    mgr.register_route("R-BWAISE", "MULAGO", "BWAISE")
    mgr.register_route("R-BUDUDA", "NAMANVE", "BUDUDA")
    mgr.register_route("R-GULU", "KLA_CEN", "GULU")
    summary = mgr.handle_disruptions_incremental(
        closed_edges=[("FORT_PORTAL", "KASESE"), ("MULAGO", "BWAISE")],
        congested_edges=[("MAKINDYE", "MASAKA", 1.8)],
    )
    print(
        f"    Active Routes: {summary.total_active_routes} | Affected: {summary.affected_routes} | "
        f"Rerouted OK: {summary.rerouted_successfully} | Time: {summary.elapsed_ms:.3f} ms"
    )
    for rid in ("R-KASESE", "R-BWAISE"):
        rr = mgr.active_routes[rid]
        print(f"    Updated {rid}: time={rr.total_time_min:.2f} min | path={' -> '.join(rr.path)}")

    # Reopen edges for subsequent scenario steps
    net.set_road_closure("FORT_PORTAL", "KASESE", closed=False)
    net.set_road_closure("MULAGO", "BWAISE", closed=False)
    net.update_congestion("MAKINDYE", "MASAKA", 1.18)

    # 5. Incident Prioritization & Constrained Resource Allocation
    print("\n[5] Incident Prioritization (with Incomplete Report Imputation) & Resource Allocation")
    allocator = ResourceAllocator(net, units)
    decisions = allocator.allocate_batch_prioritized(incidents, current_time_min=30.0)
    for d in decisions:
        unit_str = ", ".join(f"{uid}({eta}m)" for uid, _, eta in d.assigned_units) or "NONE"
        unmet_str = {k.value: v for k, v in d.unmet_demand.items()} if d.unmet_demand else "None"
        print(
            f"    {d.incident_id} | Score={d.priority_score:6.2f} | FirstETA={d.estimated_first_arrival_min:6.1f}m | "
            f"Assigned=[{unit_str}] | Unmet={unmet_str}"
        )

    # 6. Exact 0/1 Knapsack DP vs Greedy for Constrained Relief Supply Truck Loading
    print("\n[6] Constrained Relief Supply Loading (Truck Payload = 750 kg)")
    kp_dp = solve_supply_knapsack_dp(supplies, capacity_kg=750)
    kp_gr = solve_supply_knapsack_greedy(supplies, capacity_kg=750)
    print(
        f"    0/1 Knapsack DP (Exact) : utility={kp_dp.total_utility} | weight={kp_dp.total_weight_kg}/750 kg | "
        f"items={[it.item_id for it in kp_dp.selected_items]}"
    )
    print(
        f"    Greedy Half-Approx      : utility={kp_gr.total_utility} | weight={kp_gr.total_weight_kg}/750 kg | "
        f"items={[it.item_id for it in kp_gr.selected_items]}"
    )

    # 7. Multi-Stop Emergency Supply Routing (Held-Karp DP vs Branch-and-Bound vs NN+2-Opt vs Randomized)
    print("\n[7] Multi-Stop Supply Delivery Tour from Namanve Depot (7 Affected Locations)")
    stops = ["BWAISE", "JINJA", "MBALE", "BUDUDA", "SOROTI", "LUWERO", "MASAKA"]
    full_stops = ["NAMANVE"] + stops
    cost_mat = build_stop_cost_matrix(net, full_stops)
    p_hk = plan_multi_stop_route(net, "NAMANVE", stops, method="held_karp")
    p_bb = plan_multi_stop_route(net, "NAMANVE", stops, method="branch_and_bound")
    p_h = plan_multi_stop_route(net, "NAMANVE", stops, method="heuristic")
    p_rand = solve_tsp_randomized_multistart_2opt(full_stops, cost_mat, num_restarts=15, seed=42)
    for p in (p_hk, p_bb, p_h, p_rand):
        print(
            f"    {p.algorithm:26s}: total={p.total_travel_time_min:6.1f} min | "
            f"time={p.computation_time_ms:6.2f} ms | states={p.states_explored}"
        )
    print(f"    Optimal Tour: {' -> '.join(p_hk.ordered_stops)}")

    # 8. Probabilistic Uncertainty Modeling (Monte Carlo Reliability)
    print("\n[8] Stochastic Monte Carlo Reliability: Kampala (MULAGO) -> Kasese (1,000 Trials)")
    det_r, det_rel, risk_r, risk_rel = compare_deterministic_vs_risk_aware_route(
        net, "MULAGO", "KASESE", deadline_factor=1.30, risk_aversion=2.5, num_trials=1000, seed=42
    )
    print(
        f"    Deterministic A* : nominal={det_rel.nominal_time_min:.1f}m | mean={det_rel.mean_time_min:.1f}m | "
        f"P95={det_rel.p95_time_min:.1f}m | On-Time={det_rel.on_time_probability*100:.1f}% | "
        f"WashoutFail={det_rel.failure_probability*100:.1f}%"
    )
    print(
        f"    Risk-Aware A*    : nominal={risk_rel.nominal_time_min:.1f}m | mean={risk_rel.mean_time_min:.1f}m | "
        f"P95={risk_rel.p95_time_min:.1f}m | On-Time={risk_rel.on_time_probability*100:.1f}% | "
        f"WashoutFail={risk_rel.failure_probability*100:.1f}%"
    )

    # 9. Parallel Batch Request Processing
    print("\n[9] Parallel Batch Route Engine (200 Concurrent Emergency Route Queries)")
    nodes = list(net.nodes.keys())
    queries = [(nodes[i % len(nodes)], nodes[(i * 7 + 5) % len(nodes)]) for i in range(200)]
    seq = process_route_batch_sequential(net, queries, algorithm="astar")
    par = process_route_batch_parallel(net, queries, num_workers=2, algorithm="astar")
    print(f"    Sequential (1 core): {seq.elapsed_ms:.2f} ms ({seq.throughput_qps:.0f} queries/sec)")
    print(f"    Parallel (2 procs) : {par.elapsed_ms:.2f} ms ({par.throughput_qps:.0f} queries/sec, includes spawn)")
    print("\n" + "=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="EROS: Emergency Response Optimization System CLI")
    parser.add_argument(
        "command",
        nargs="?",
        default="demo",
        choices=["demo"],
        help="Subcommand to execute (default: demo)",
    )
    args = parser.parse_args()
    if args.command == "demo":
        run_demo()


if __name__ == "__main__":
    main()
