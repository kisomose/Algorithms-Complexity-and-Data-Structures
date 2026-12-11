"""
Multi-Stop Emergency Supply Routing & NP-Hard Planning Algorithms.

Models the multi-stop supply delivery / patient collection tour starting and ending
at a depot (Metric/Asymmetric TSP on the shortest-path travel-time closure of the
Uganda road network).

Implements four complementary complexity-aware solvers:
    1. Exact Held-Karp Dynamic Programming (Bitmask DP):
       - Time Complexity:  Theta(k^2 * 2^k) where k = number of stops (including depot)
       - Space Complexity: Theta(k * 2^k)
       - Optimal for small emergency missions (k <= 15).
    2. Exact Branch-and-Bound Backtracking:
       - Uses greedy nearest-neighbor initial upper bound + outgoing minimum-edge
         lower bound pruning to fathom suboptimal subtrees early.
       - Time Complexity:  O(k!) worst case; dramatically pruned in practice
       - Space Complexity: O(k) recursion stack.
    3. Nearest-Neighbor + 2-Opt Local Search Heuristic:
       - Time Complexity:  O(k^2 * passes)
       - Space Complexity: O(k)
       - Scales effortlessly to k = 50..500+ stops with typical optimality gap < 3-6%.
    4. Adaptive Planner (`plan_multi_stop_route`):
       - Automatically selects exact Held-Karp DP when k <= exact_threshold (default 13)
         and switches to Nearest-Neighbor + 2-Opt for larger instances, directly
         embodying complexity-aware hybrid algorithm design.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import time

from .graph import DynamicRoadNetwork
from .routing import dijkstra_single_source_all


@dataclass
class MultiStopPlan:
    """Output of a multi-stop emergency supply routing solver."""
    depot_id: str
    ordered_stops: List[str]       # Includes depot at start and end
    total_travel_time_min: float
    algorithm: str
    computation_time_ms: float
    states_explored: int
    feasible: bool = True


def build_stop_cost_matrix(
    network: DynamicRoadNetwork, stop_ids: List[str]
) -> List[List[float]]:
    """
    Compute the k x k shortest-path travel-time matrix among `stop_ids`
    using k single-source Dijkstra runs.

    Time Complexity: O(k * (|V| + |E|) log |V|)
    Space Complexity: Theta(k^2 + |V|)
    """
    k = len(stop_ids)
    cost = [[math.inf] * k for _ in range(k)]
    for i, src in enumerate(stop_ids):
        dist_map, _ = dijkstra_single_source_all(network, src)
        cost[i][i] = 0.0
        for j, dst in enumerate(stop_ids):
            if dst in dist_map:
                cost[i][j] = dist_map[dst]
    return cost


def _tour_cost(order: List[int], cost: List[List[float]]) -> float:
    total = 0.0
    for i in range(len(order) - 1):
        c = cost[order[i]][order[i + 1]]
        if math.isinf(c):
            return math.inf
        total += c
    return total


def solve_tsp_held_karp(
    stop_ids: List[str], cost: List[List[float]]
) -> MultiStopPlan:
    """
    Exact Held-Karp Bitmask Dynamic Programming for Multi-Stop Routing.

    Depot is stop_ids[0]. Finds the minimum-time Hamiltonian cycle visiting all
    k stops and returning to depot 0.

    Recurrence:
        dp[mask][j] = min_{i in mask, i != j} ( dp[mask ^ (1 << j)][i] + cost[i][j] )
    Base case:
        dp[1 << 0][0] = 0

    Time Complexity:  Theta(k^2 * 2^k)
    Space Complexity: Theta(k * 2^k)
    """
    t0 = time.perf_counter()
    k = len(stop_ids)
    if k == 0:
        raise ValueError("stop_ids must contain at least the depot")
    if k == 1:
        return MultiStopPlan(stop_ids[0], [stop_ids[0]], 0.0, "Held-Karp-DP", 0.0, 1, True)
    if k > 18:
        raise ValueError(f"Held-Karp DP is intractable for k={k} (>18); use heuristic solver.")

    # Use dict/arrays indexed by bitmask for stops 1..k-1 (reduces states by 2x!)
    n_rem = k - 1
    num_masks = 1 << n_rem
    dp = [[math.inf] * n_rem for _ in range(num_masks)]
    parent = [[-1] * n_rem for _ in range(num_masks)]

    states = 0
    for i in range(n_rem):
        dp[1 << i][i] = cost[0][i + 1]
        states += 1

    for mask in range(1, num_masks):
        # Iterate set bits in mask
        for last in range(n_rem):
            if not (mask & (1 << last)):
                continue
            cur_val = dp[mask][last]
            if math.isinf(cur_val):
                continue
            row_cost = cost[last + 1]
            rem_bits = (~mask) & (num_masks - 1)
            nxt = 0
            while rem_bits:
                lsb = rem_bits & -rem_bits
                nxt = lsb.bit_length() - 1
                rem_bits ^= lsb
                step = row_cost[nxt + 1]
                if math.isinf(step):
                    continue
                new_mask = mask | lsb
                cand = cur_val + step
                if cand < dp[new_mask][nxt]:
                    dp[new_mask][nxt] = cand
                    parent[new_mask][nxt] = last
                states += 1

    full_mask = num_masks - 1
    best_cost = math.inf
    best_last = -1
    for last in range(n_rem):
        cand = dp[full_mask][last] + cost[last + 1][0]
        if cand < best_cost:
            best_cost = cand
            best_last = last

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if best_last == -1 or math.isinf(best_cost):
        return MultiStopPlan(stop_ids[0], [], math.inf, "Held-Karp-DP", elapsed_ms, states, False)

    # Reconstruct optimal tour
    rev_indices: List[int] = []
    curr_mask = full_mask
    curr = best_last
    while curr != -1:
        rev_indices.append(curr + 1)
        prev_node = parent[curr_mask][curr]
        curr_mask ^= (1 << curr)
        curr = prev_node
    rev_indices.reverse()

    tour = [stop_ids[0]] + [stop_ids[idx] for idx in rev_indices] + [stop_ids[0]]
    return MultiStopPlan(
        depot_id=stop_ids[0],
        ordered_stops=tour,
        total_travel_time_min=best_cost,
        algorithm="Held-Karp-DP",
        computation_time_ms=elapsed_ms,
        states_explored=states,
        feasible=True,
    )


def solve_tsp_nearest_neighbor_2opt(
    stop_ids: List[str],
    cost: List[List[float]],
    max_2opt_passes: int = 100,
) -> MultiStopPlan:
    """
    Greedy Nearest-Neighbor Construction + 2-Opt Local Search Improvement.

    Time Complexity:
        - Nearest-Neighbor: Theta(k^2)
        - 2-Opt Refinement: O(k^2) per improving pass, bounded by `max_2opt_passes`
    Space Complexity: Theta(k)
    """
    t0 = time.perf_counter()
    k = len(stop_ids)
    if k == 0:
        raise ValueError("stop_ids must contain at least the depot")
    if k == 1:
        return MultiStopPlan(stop_ids[0], [stop_ids[0]], 0.0, "NN+2-Opt", 0.0, 1, True)

    visited = [False] * k
    visited[0] = True
    tour = [0]
    curr = 0
    ops = 0

    for _ in range(k - 1):
        best_nxt = -1
        best_c = math.inf
        for cand in range(1, k):
            ops += 1
            if not visited[cand] and cost[curr][cand] < best_c:
                best_c = cost[curr][cand]
                best_nxt = cand
        if best_nxt == -1:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return MultiStopPlan(stop_ids[0], [], math.inf, "NN+2-Opt", elapsed_ms, ops, False)
        visited[best_nxt] = True
        tour.append(best_nxt)
        curr = best_nxt
    tour.append(0)

    best_total = _tour_cost(tour, cost)
    if math.isinf(best_total):
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return MultiStopPlan(stop_ids[0], [], math.inf, "NN+2-Opt", elapsed_ms, ops, False)

    # 2-Opt Local Search (handles both symmetric and asymmetric road times safely)
    improved = True
    passes = 0
    while improved and passes < max_2opt_passes:
        improved = False
        passes += 1
        for i in range(1, k - 1):
            for j in range(i + 1, k):
                ops += 1
                new_tour = tour[:i] + list(reversed(tour[i : j + 1])) + tour[j + 1 :]
                new_cost = _tour_cost(new_tour, cost)
                if new_cost + 1e-9 < best_total:
                    tour = new_tour
                    best_total = new_cost
                    improved = True

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return MultiStopPlan(
        depot_id=stop_ids[0],
        ordered_stops=[stop_ids[idx] for idx in tour],
        total_travel_time_min=best_total,
        algorithm="NN+2-Opt",
        computation_time_ms=elapsed_ms,
        states_explored=ops,
        feasible=True,
    )


def solve_tsp_branch_and_bound(
    stop_ids: List[str],
    cost: List[List[float]],
    time_limit_sec: float = 5.0,
) -> MultiStopPlan:
    """
    Exact Branch-and-Bound Backtracking for Multi-Stop Emergency Routing.

    Bounding Strategy:
        - Initial Upper Bound: Fast Nearest-Neighbor + 2-Opt feasible tour cost.
        - Lower Bound at partial path ending at `curr` with unvisited set `U`:
            LB = current_cost + min_out(curr -> U) + sum_{u in U} min_out(u -> (U union {0}) minus {u})
          Because every unvisited stop must be departed at least once to eventually
          reach depot 0, this lower bound is admissible and prunes large subtrees.

    Time Complexity:
        - Worst Case: O(k!)
        - Typical Pruned Case: Dramatically faster than exhaustive search on metric graphs
    Space Complexity: O(k) recursion depth + O(k) auxiliary arrays
    """
    t0 = time.perf_counter()
    k = len(stop_ids)
    if k == 0:
        raise ValueError("stop_ids must contain at least the depot")
    if k == 1:
        return MultiStopPlan(stop_ids[0], [stop_ids[0]], 0.0, "Branch-and-Bound", 0.0, 1, True)

    # Warm-start upper bound using NN + 2-Opt
    init_plan = solve_tsp_nearest_neighbor_2opt(stop_ids, cost)
    if not init_plan.feasible:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return MultiStopPlan(stop_ids[0], [], math.inf, "Branch-and-Bound", elapsed_ms, 0, False)

    id_to_idx = {sid: idx for idx, sid in enumerate(stop_ids)}
    best_cost = init_plan.total_travel_time_min
    best_tour: List[int] = [id_to_idx[sid] for sid in init_plan.ordered_stops]

    # Precompute global minimum outgoing edge from each node (admissible lower bound)
    min_out = [math.inf] * k
    for i in range(k):
        row = [cost[i][j] for j in range(k) if j != i]
        min_out[i] = min(row) if row else 0.0

    # Pre-sort outgoing neighbors by cost for better branch ordering (find better UB faster)
    sorted_nbrs: List[List[int]] = [
        sorted([j for j in range(1, k) if j != i], key=lambda j, src=i: cost[src][j])
        for i in range(k)
    ]

    visited = [False] * k
    visited[0] = True
    path = [0]
    nodes_explored = 0
    timed_out = False
    rem_min_sum = sum(min_out[1:])  # Sum of min outgoing edges for all unvisited nodes

    def _dfs(curr: int, depth: int, curr_cost: float, unvisited_lb: float) -> None:
        nonlocal best_cost, best_tour, nodes_explored, timed_out
        nodes_explored += 1
        if (nodes_explored & 2047) == 0 and (time.perf_counter() - t0) > time_limit_sec:
            timed_out = True
            return

        if depth == k:
            total = curr_cost + cost[curr][0]
            if total < best_cost - 1e-9:
                best_cost = total
                best_tour = path + [0]
            return

        # Admissible lower bound check: curr_cost + min_out[curr] + sum_{u unvisited} min_out[u]
        if curr_cost + min_out[curr] + unvisited_lb >= best_cost - 1e-9:
            return

        for nxt in sorted_nbrs[curr]:
            if visited[nxt]:
                continue
            step = cost[curr][nxt]
            if math.isinf(step):
                continue
            next_cost = curr_cost + step
            next_lb = unvisited_lb - min_out[nxt]
            if next_cost + min_out[nxt] + next_lb >= best_cost - 1e-9:
                continue
            visited[nxt] = True
            path.append(nxt)
            _dfs(nxt, depth + 1, next_cost, next_lb)
            path.pop()
            visited[nxt] = False
            if timed_out:
                return

    _dfs(0, 1, 0.0, rem_min_sum)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    algo_name = "Branch-and-Bound (Time-Limited)" if timed_out else "Branch-and-Bound-Exact"
    return MultiStopPlan(
        depot_id=stop_ids[0],
        ordered_stops=[stop_ids[idx] for idx in best_tour],
        total_travel_time_min=best_cost,
        algorithm=algo_name,
        computation_time_ms=elapsed_ms,
        states_explored=nodes_explored,
        feasible=True,
    )


def plan_multi_stop_route(
    network: DynamicRoadNetwork,
    depot_id: str,
    target_stop_ids: List[str],
    method: str = "auto",
    exact_threshold: int = 13,
) -> MultiStopPlan:
    """
    Complexity-aware Multi-Stop Emergency Supply Route Planner.

    Args:
        network: Active Uganda DynamicRoadNetwork.
        depot_id: Starting and ending supply depot / response station.
        target_stop_ids: Affected locations requiring supply drop-offs.
        method: One of 'auto', 'held_karp', 'branch_and_bound', 'heuristic'.
        exact_threshold: Maximum k for automatic exact Held-Karp selection.
    """
    unique_targets = [s for s in dict.fromkeys(target_stop_ids) if s != depot_id]
    stops = [depot_id] + unique_targets
    cost = build_stop_cost_matrix(network, stops)

    if method == "held_karp":
        return solve_tsp_held_karp(stops, cost)
    if method == "branch_and_bound":
        return solve_tsp_branch_and_bound(stops, cost)
    if method == "heuristic":
        return solve_tsp_nearest_neighbor_2opt(stops, cost)

    # Adaptive complexity-aware selection
    if len(stops) <= exact_threshold:
        return solve_tsp_held_karp(stops, cost)
    return solve_tsp_nearest_neighbor_2opt(stops, cost)
