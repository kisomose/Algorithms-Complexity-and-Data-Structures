"""
Probabilistic and Randomized Techniques for Uncertainty Handling in EROS.

Implements:
    1. Monte Carlo Route Reliability Evaluator:
       - Simulates S stochastic weather/traffic realizations using right-skewed
         log-normal travel-time noise + Bernoulli flood-surge delays on flood-prone links.
       - Estimates mean ETA, 95th-percentile travel time (P95), Conditional Value at
         Risk (CVaR-95), and probability of arriving within a clinical deadline (e.g.,
         golden hour / SLA target).
       - Time Complexity: O(S * |path|)
       - Space Complexity: O(S)
    2. Risk-Aware vs Deterministic Route Comparison:
       - Compares shortest deterministic route (A* on nominal travel times) against
         risk-penalized route (A* with flood-risk aversion) under stochastic trials.
    3. Randomized Multi-Start 2-Opt Local Search:
       - Explores diverse alternative multi-stop emergency plans using randomized
         greedy-RCL (GRASP-style) restarts + 2-Opt refinement to escape local minima.
       - Time Complexity: O(R_starts * k^2 * passes)
       - Space Complexity: O(k)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import math
import random

from .graph import DynamicRoadNetwork
from .models import RouteResult
from .planning import MultiStopPlan, _tour_cost
from .routing import astar_shortest_path, default_weight_fn, risk_aware_weight_fn


@dataclass
class ReliabilityReport:
    """Probabilistic travel-time reliability metrics from Monte Carlo simulation."""
    route_label: str
    nominal_time_min: float
    mean_time_min: float
    std_time_min: float
    p95_time_min: float
    cvar95_time_min: float
    deadline_min: float
    on_time_probability: float
    failure_probability: float
    num_trials: int


def evaluate_route_monte_carlo(
    network: DynamicRoadNetwork,
    route: RouteResult,
    deadline_min: float,
    num_trials: int = 1000,
    seed: int = 42,
    route_label: str = "Route",
) -> ReliabilityReport:
    """
    Evaluate stochastic travel-time distribution of a planned path via Monte Carlo.

    Edge Travel Time Model (for each edge e in path):
        T_e ~ T_nominal(e) * LogNormal(0, sigma_e^2) + FloodPenalty_e * Bernoulli(p_flood(e))
    where severe flood surge can either cause a 2.5x detour delay or temporary blockage
    with probability 0.25 * flood_risk.

    Time Complexity:  O(num_trials * |path|)
    Space Complexity: O(num_trials)
    """
    if not route.reachable or len(route.path) < 2:
        return ReliabilityReport(
            route_label=route_label,
            nominal_time_min=math.inf,
            mean_time_min=math.inf,
            std_time_min=0.0,
            p95_time_min=math.inf,
            cvar95_time_min=math.inf,
            deadline_min=deadline_min,
            on_time_probability=0.0,
            failure_probability=1.0,
            num_trials=num_trials,
        )

    rng = random.Random(seed)
    edges = []
    for i in range(len(route.path) - 1):
        edge = network.get_edge(route.path[i], route.path[i + 1])
        if edge is None or not edge.is_open:
            return ReliabilityReport(
                route_label, math.inf, math.inf, 0.0, math.inf, math.inf,
                deadline_min, 0.0, 1.0, num_trials
            )
        edges.append(edge)

    samples: List[float] = []
    failures = 0
    on_time = 0

    for _ in range(num_trials):
        total_t = 0.0
        blocked = False
        for e in edges:
            # Probability of complete flash-flood washout during storm
            if e.flood_risk > 0.0 and rng.random() < (0.18 * e.flood_risk):
                blocked = True
                break
            # Right-skewed log-normal travel time perturbation
            sigma = max(0.05, e.variance_factor)
            # Mean-centered log-normal multiplier
            mu = -0.5 * sigma * sigma
            mult = math.exp(rng.gauss(mu, sigma))
            seg_time = e.travel_time_min * mult
            # Partial flooding / traffic jam surge
            if e.flood_risk > 0.0 and rng.random() < e.flood_risk:
                seg_time *= 1.0 + rng.uniform(0.5, 1.8)
            total_t += seg_time

        if blocked:
            failures += 1
        else:
            samples.append(total_t)
            if total_t <= deadline_min:
                on_time += 1

    if not samples:
        return ReliabilityReport(
            route_label, route.total_time_min, math.inf, 0.0, math.inf, math.inf,
            deadline_min, 0.0, 1.0, num_trials
        )

    samples.sort()
    n_ok = len(samples)
    mean_t = sum(samples) / n_ok
    var_t = sum((x - mean_t) ** 2 for x in samples) / max(1, n_ok - 1)
    std_t = math.sqrt(var_t)

    p95_idx = min(n_ok - 1, int(math.ceil(0.95 * n_ok)) - 1)
    p95_t = samples[p95_idx]
    tail = samples[p95_idx:]
    cvar95_t = sum(tail) / len(tail)

    return ReliabilityReport(
        route_label=route_label,
        nominal_time_min=route.total_time_min,
        mean_time_min=mean_t,
        std_time_min=std_t,
        p95_time_min=p95_t,
        cvar95_time_min=cvar95_t,
        deadline_min=deadline_min,
        on_time_probability=on_time / num_trials,
        failure_probability=failures / num_trials,
        num_trials=num_trials,
    )


def compare_deterministic_vs_risk_aware_route(
    network: DynamicRoadNetwork,
    source: str,
    target: str,
    deadline_factor: float = 1.25,
    risk_aversion: float = 2.0,
    num_trials: int = 1000,
    seed: int = 42,
) -> Tuple[RouteResult, ReliabilityReport, RouteResult, ReliabilityReport]:
    """
    Compute both the nominal shortest path and a flood-risk-aware path, then
    benchmark their stochastic reliability under identical Monte Carlo conditions.
    """
    det_route = astar_shortest_path(network, source, target, weight_fn=default_weight_fn)
    risk_route = astar_shortest_path(
        network, source, target, weight_fn=risk_aware_weight_fn(risk_aversion)
    )
    # Re-evaluate nominal travel time of risk_route (without the risk penalty)
    if risk_route.reachable:
        nom_t = 0.0
        for i in range(len(risk_route.path) - 1):
            e = network.get_edge(risk_route.path[i], risk_route.path[i + 1])
            if e is not None:
                nom_t += e.travel_time_min
        risk_route.total_time_min = nom_t

    deadline = det_route.total_time_min * deadline_factor if det_route.reachable else 60.0
    det_rel = evaluate_route_monte_carlo(
        network, det_route, deadline, num_trials=num_trials, seed=seed, route_label="Deterministic-A*"
    )
    risk_rel = evaluate_route_monte_carlo(
        network, risk_route, deadline, num_trials=num_trials, seed=seed, route_label="Risk-Aware-A*"
    )
    return det_route, det_rel, risk_route, risk_rel


def solve_tsp_randomized_multistart_2opt(
    stop_ids: List[str],
    cost: List[List[float]],
    num_restarts: int = 20,
    rcl_size: int = 3,
    seed: int = 42,
) -> MultiStopPlan:
    """
    Randomized Multi-Start Greedy (GRASP Restricted Candidate List) + 2-Opt Local Search.

    Explores multiple alternative multi-stop emergency plans by randomly sampling
    from the top-`rcl_size` closest unvisited stops during tour construction, then
    polishing each tour with 2-Opt local search.

    Time Complexity:  O(num_restarts * k^2 * passes)
    Space Complexity: O(k)
    """
    import time
    t0 = time.perf_counter()
    k = len(stop_ids)
    if k <= 1:
        return MultiStopPlan(stop_ids[0], stop_ids[:], 0.0, "Randomized-MultiStart-2Opt", 0.0, 1, True)

    rng = random.Random(seed)
    best_tour: List[int] = []
    best_cost = math.inf
    total_ops = 0

    for restart in range(num_restarts):
        visited = [False] * k
        visited[0] = True
        tour = [0]
        curr = 0
        feasible = True

        for _ in range(k - 1):
            candidates = [
                (cost[curr][j], j) for j in range(1, k)
                if not visited[j] and not math.isinf(cost[curr][j])
            ]
            total_ops += k
            if not candidates:
                feasible = False
                break
            candidates.sort(key=lambda x: x[0])
            # First restart is pure greedy; subsequent restarts pick from Restricted Candidate List
            pick_pool = 1 if restart == 0 else min(rcl_size, len(candidates))
            _, nxt = candidates[rng.randrange(pick_pool)]
            visited[nxt] = True
            tour.append(nxt)
            curr = nxt

        if not feasible:
            continue
        tour.append(0)
        cur_cost = _tour_cost(tour, cost)
        if math.isinf(cur_cost):
            continue

        # 2-Opt local refinement
        improved = True
        passes = 0
        while improved and passes < 60:
            improved = False
            passes += 1
            for i in range(1, k - 1):
                for j in range(i + 1, k):
                    total_ops += 1
                    new_tour = tour[:i] + list(reversed(tour[i : j + 1])) + tour[j + 1 :]
                    nc = _tour_cost(new_tour, cost)
                    if nc + 1e-9 < cur_cost:
                        tour = new_tour
                        cur_cost = nc
                        improved = True

        if cur_cost < best_cost:
            best_cost = cur_cost
            best_tour = tour

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not best_tour:
        return MultiStopPlan(stop_ids[0], [], math.inf, "Randomized-MultiStart-2Opt", elapsed_ms, total_ops, False)

    return MultiStopPlan(
        depot_id=stop_ids[0],
        ordered_stops=[stop_ids[idx] for idx in best_tour],
        total_travel_time_min=best_cost,
        algorithm="Randomized-MultiStart-2Opt",
        computation_time_ms=elapsed_ms,
        states_explored=total_ops,
        feasible=True,
    )
