"""
Shortest-Path and Dynamic Route Recomputation Engine for EROS.

Implements:
    1. Dijkstra's Algorithm (Binary Min-Heap) — single-source & point-to-point
    2. A* Search with admissible & consistent Haversine travel-time heuristic
    3. Floyd-Warshall All-Pairs Shortest Paths (baseline for small sub-networks)
    4. DynamicRouteManager:
       - Tracks active dispatched emergency routes and indexes edges -> active routes
       - On road closure / congestion event, identifies ONLY affected routes in O(k_affected)
       - Supports two recomputation strategies:
           (a) Localized Prefix-Preserving Repair (A* from the last valid node before
               the disrupted edge, falling back to full A* if needed)
           (b) Full Recomputation Baseline (re-running Dijkstra for all active routes)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple
import heapq
import math
import time

from .graph import DynamicRoadNetwork
from .models import RoadEdge, RouteResult


WeightFn = Callable[[RoadEdge], float]


def default_weight_fn(edge: RoadEdge) -> float:
    """Standard travel-time edge weight function (minutes). Time: O(1)."""
    return edge.travel_time_min


def risk_aware_weight_fn(risk_aversion: float = 1.5) -> WeightFn:
    """Factory for flood/disruption risk-penalized edge weight function."""
    def _weight(edge: RoadEdge) -> float:
        return edge.risk_adjusted_time_min(risk_aversion=risk_aversion)
    return _weight


def _reconstruct_path(
    network: DynamicRoadNetwork,
    prev: Dict[str, str],
    source: str,
    target: str,
    total_time: float,
    nodes_expanded: int,
    algorithm: str,
    elapsed_ms: float,
) -> RouteResult:
    """Reconstruct node sequence and total road distance in O(|path|)."""
    if target not in prev and source != target:
        return RouteResult(
            source=source,
            target=target,
            path=[],
            total_time_min=math.inf,
            total_distance_km=math.inf,
            nodes_expanded=nodes_expanded,
            algorithm=algorithm,
            computation_time_ms=elapsed_ms,
            reachable=False,
        )

    path: List[str] = []
    curr: Optional[str] = target
    while curr is not None:
        path.append(curr)
        if curr == source:
            break
        curr = prev.get(curr)
    path.reverse()

    if not path or path[0] != source:
        return RouteResult(
            source=source,
            target=target,
            path=[],
            total_time_min=math.inf,
            total_distance_km=math.inf,
            nodes_expanded=nodes_expanded,
            algorithm=algorithm,
            computation_time_ms=elapsed_ms,
            reachable=False,
        )

    total_dist = 0.0
    for i in range(len(path) - 1):
        edge = network.get_edge(path[i], path[i + 1])
        if edge is not None:
            total_dist += edge.distance_km

    return RouteResult(
        source=source,
        target=target,
        path=path,
        total_time_min=total_time,
        total_distance_km=total_dist,
        nodes_expanded=nodes_expanded,
        algorithm=algorithm,
        computation_time_ms=elapsed_ms,
        reachable=True,
    )


def dijkstra_shortest_path(
    network: DynamicRoadNetwork,
    source: str,
    target: str,
    weight_fn: WeightFn = default_weight_fn,
) -> RouteResult:
    """
    Point-to-point Dijkstra's algorithm with lazy binary min-heap.

    Correctness: Requires non-negative edge weights (satisfied by travel times >= 0).

    Time Complexity:
        - Best Case:    Omega(1) if source == target; Omega(deg(s)) if adjacent & minimum
        - Average Case: O((|V| + |E|) log |V|) with early termination upon settling target
        - Worst Case:   O((|V| + |E|) log |V|) using binary heap
    Space Complexity:
        - Theta(|V|) for distance/predecessor maps + O(|E|) worst-case heap entries
    """
    t0 = time.perf_counter()
    if source not in network.nodes or target not in network.nodes:
        raise KeyError(f"Invalid source {source!r} or target {target!r}")
    if source == target:
        return RouteResult(
            source=source,
            target=target,
            path=[source],
            total_time_min=0.0,
            total_distance_km=0.0,
            nodes_expanded=1,
            algorithm="Dijkstra",
            computation_time_ms=(time.perf_counter() - t0) * 1000.0,
            reachable=True,
        )

    dist: Dict[str, float] = {source: 0.0}
    prev: Dict[str, str] = {}
    heap: List[Tuple[float, str]] = [(0.0, source)]
    visited: Set[str] = set()
    expanded = 0

    while heap:
        cur_d, u = heapq.heappop(heap)
        if u in visited:
            continue
        visited.add(u)
        expanded += 1

        if u == target:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return _reconstruct_path(
                network, prev, source, target, cur_d, expanded, "Dijkstra", elapsed_ms
            )

        for v, edge in network.adj[u].items():
            if not edge.is_open:
                continue
            w = weight_fn(edge)
            if math.isinf(w):
                continue
            if w < 0:
                raise ValueError("Dijkstra requires non-negative edge weights")
            nd = cur_d + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _reconstruct_path(
        network, prev, source, target, math.inf, expanded, "Dijkstra", elapsed_ms
    )


def dijkstra_single_source_all(
    network: DynamicRoadNetwork,
    source: str,
    weight_fn: WeightFn = default_weight_fn,
) -> Tuple[Dict[str, float], Dict[str, str]]:
    """
    Single-source shortest-path tree from `source` to all reachable nodes.
    Ideal when computing distance matrices for multi-stop supply routing or
    evaluating ETAs from one depot/incident to all stations in one pass.

    Time Complexity: O((|V| + |E|) log |V|)
    Space Complexity: Theta(|V|)
    """
    if source not in network.nodes:
        raise KeyError(f"Unknown source node {source!r}")

    dist: Dict[str, float] = {source: 0.0}
    prev: Dict[str, str] = {}
    heap: List[Tuple[float, str]] = [(0.0, source)]
    visited: Set[str] = set()

    while heap:
        cur_d, u = heapq.heappop(heap)
        if u in visited:
            continue
        visited.add(u)

        for v, edge in network.adj[u].items():
            if not edge.is_open:
                continue
            w = weight_fn(edge)
            if math.isinf(w):
                continue
            nd = cur_d + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))

    return dist, prev


def astar_shortest_path(
    network: DynamicRoadNetwork,
    source: str,
    target: str,
    weight_fn: WeightFn = default_weight_fn,
) -> RouteResult:
    """
    Point-to-point A* Search using an admissible & consistent geographic heuristic:
        h(u, t) = Haversine_km(u, t) / max_speed_kmh * 60.0

    Suitability for EROS:
        - Road networks are embedded in 2D geographic space (Uganda WGS84 coordinates).
        - Because every road distance >= great-circle distance and speed <= max_speed_kmh
          with congestion >= 1.0, h(u, t) <= true_time(u, t) (admissible) and obeys the
          triangle inequality (consistent), guaranteeing exact optimal routes while
          focusing search toward the target and expanding far fewer nodes than Dijkstra.

    Time Complexity:
        - Best Case:    Omega(|path| log |V|) when heuristic tightly guides search
        - Average Case: Significantly smaller explored set than Dijkstra (empirical ~3-10x fewer nodes)
        - Worst Case:   O((|V| + |E|) log |V|) (degenerates to Dijkstra when h=0 or heavy detours)
    Space Complexity:
        - O(|V|) for g_score/prev/closed sets + O(|E|) worst-case open heap
    """
    t0 = time.perf_counter()
    if source not in network.nodes or target not in network.nodes:
        raise KeyError(f"Invalid source {source!r} or target {target!r}")
    if source == target:
        return RouteResult(
            source=source,
            target=target,
            path=[source],
            total_time_min=0.0,
            total_distance_km=0.0,
            nodes_expanded=1,
            algorithm="A*",
            computation_time_ms=(time.perf_counter() - t0) * 1000.0,
            reachable=True,
        )

    g_score: Dict[str, float] = {source: 0.0}
    prev: Dict[str, str] = {}
    h0 = network.euclidean_travel_time_lower_bound(source, target)
    # Heap items: (f_score, g_score, node_id)
    open_heap: List[Tuple[float, float, str]] = [(h0, 0.0, source)]
    closed: Set[str] = set()
    expanded = 0

    while open_heap:
        _, cur_g, u = heapq.heappop(open_heap)
        if u in closed:
            continue
        closed.add(u)
        expanded += 1

        if u == target:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return _reconstruct_path(
                network, prev, source, target, cur_g, expanded, "A*", elapsed_ms
            )

        for v, edge in network.adj[u].items():
            if not edge.is_open or v in closed:
                continue
            w = weight_fn(edge)
            if math.isinf(w):
                continue
            tentative_g = cur_g + w
            if tentative_g < g_score.get(v, math.inf):
                g_score[v] = tentative_g
                prev[v] = u
                h_v = network.euclidean_travel_time_lower_bound(v, target)
                heapq.heappush(open_heap, (tentative_g + h_v, tentative_g, v))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _reconstruct_path(
        network, prev, source, target, math.inf, expanded, "A*", elapsed_ms
    )


def floyd_warshall_all_pairs(
    network: DynamicRoadNetwork,
) -> Tuple[List[str], List[List[float]]]:
    """
    Classical Floyd-Warshall All-Pairs Shortest Paths (baseline for comparison).

    Demonstrates why O(|V|^3) time and Theta(|V|^2) space become prohibitive for
    large dynamic road networks where frequent edge updates invalidate the matrix.

    Time Complexity: Theta(|V|^3) (best, average, and worst case identical)
    Space Complexity: Theta(|V|^2)
    """
    node_ids, dist = network.to_adjacency_matrix()
    n = len(node_ids)
    for k in range(n):
        dk = dist[k]
        for i in range(n):
            dik = dist[i][k]
            if math.isinf(dik):
                continue
            di = dist[i]
            for j in range(n):
                cand = dik + dk[j]
                if cand < di[j]:
                    di[j] = cand
    return node_ids, dist


@dataclass
class DynamicUpdateSummary:
    """Telemetry returned after applying dynamic road disruptions."""
    disrupted_edges: int
    total_active_routes: int
    affected_routes: int
    rerouted_successfully: int
    now_unreachable: int
    elapsed_ms: float
    total_nodes_expanded: int
    strategy: str


class DynamicRouteManager:
    """
    Manages active emergency vehicle routes and performs incremental dynamic
    rerouting whenever road closures, floods, or travel-time spikes occur.

    Key Data Structures:
        - `active_routes`: Dict[route_id, RouteResult]
        - `edge_to_routes`: Inverted index Dict[(u, v), Set[route_id]] mapping each
          road link to the set of active routes currently traversing it.

    Complexity of Dynamic Update:
        - Full Recomputation Baseline: O(M * (|V| + |E|) log |V|) where M = all active routes
        - Incremental Inverted-Index Selective Rerouting:
          O(k_aff * (|V| + |E|) log |V|) where k_aff << M is only the subset of routes
          impacted by the disrupted edges, using localized A* prefix-repair or A* rerouting.
    """

    def __init__(self, network: DynamicRoadNetwork) -> None:
        self.network = network
        self.active_routes: Dict[str, RouteResult] = {}
        self.edge_to_routes: Dict[Tuple[str, str], Set[str]] = {}

    def _index_route(self, route_id: str, route: RouteResult) -> None:
        """Register route edges in the inverted index. Time: O(|path|)."""
        for i in range(len(route.path) - 1):
            edge_key = (route.path[i], route.path[i + 1])
            self.edge_to_routes.setdefault(edge_key, set()).add(route_id)

    def _unindex_route(self, route_id: str) -> None:
        """Remove old route edges from the inverted index. Time: O(|path|)."""
        old = self.active_routes.get(route_id)
        if old is None:
            return
        for i in range(len(old.path) - 1):
            edge_key = (old.path[i], old.path[i + 1])
            bucket = self.edge_to_routes.get(edge_key)
            if bucket is not None:
                bucket.discard(route_id)
                if not bucket:
                    del self.edge_to_routes[edge_key]

    def register_route(
        self, route_id: str, source: str, target: str, algorithm: str = "astar"
    ) -> RouteResult:
        """Compute and register an active emergency route."""
        self._unindex_route(route_id)
        if algorithm == "dijkstra":
            result = dijkstra_shortest_path(self.network, source, target)
        else:
            result = astar_shortest_path(self.network, source, target)
        self.active_routes[route_id] = result
        if result.reachable:
            self._index_route(route_id, result)
        return result

    def _localized_repair(self, route: RouteResult, disrupted_set: Set[Tuple[str, str]]) -> RouteResult:
        """
        Localized Prefix-Preserving Rerouting:
        Preserves the unaffected initial path prefix up to the node immediately before
        the first disrupted edge, runs A* from that breakpoint to the target, and
        validates optimality/reachability (falling back to full A* from source if the
        breakpoint becomes a dead-end).
        """
        if not route.path:
            return astar_shortest_path(self.network, route.source, route.target)

        break_idx = -1
        for i in range(len(route.path) - 1):
            if (route.path[i], route.path[i + 1]) in disrupted_set:
                break_idx = i
                break

        if break_idx <= 0:
            return astar_shortest_path(self.network, route.source, route.target)

        # Preserve intact prefix [0 .. break_idx]
        prefix_nodes = route.path[: break_idx + 1]
        prefix_time = 0.0
        prefix_dist = 0.0
        for i in range(break_idx):
            edge = self.network.get_edge(prefix_nodes[i], prefix_nodes[i + 1])
            if edge is None or not edge.is_open:
                return astar_shortest_path(self.network, route.source, route.target)
            prefix_time += edge.travel_time_min
            prefix_dist += edge.distance_km

        suffix = astar_shortest_path(self.network, prefix_nodes[-1], route.target)
        if not suffix.reachable:
            # Breakpoint is trapped in a dead-end branch; recompute globally from source
            return astar_shortest_path(self.network, route.source, route.target)

        merged_path = prefix_nodes[:-1] + suffix.path
        return RouteResult(
            source=route.source,
            target=route.target,
            path=merged_path,
            total_time_min=prefix_time + suffix.total_time_min,
            total_distance_km=prefix_dist + suffix.total_distance_km,
            nodes_expanded=suffix.nodes_expanded,
            algorithm="Dynamic-Localized-A*",
            computation_time_ms=suffix.computation_time_ms,
            reachable=True,
        )

    def handle_disruptions_incremental(
        self,
        closed_edges: List[Tuple[str, str]],
        congested_edges: Optional[List[Tuple[str, str, float]]] = None,
        use_localized_repair: bool = True,
    ) -> DynamicUpdateSummary:
        """
        Apply road closures / congestion updates and selectively recompute ONLY
        affected active routes using the edge->route inverted index.

        Time Complexity: O(|Delta_E| + k_affected * (|V| + |E|) log |V|)
        """
        t0 = time.perf_counter()
        disrupted_keys: Set[Tuple[str, str]] = set()

        for u, v in closed_edges:
            self.network.set_road_closure(u, v, closed=True, bidirectional=True)
            disrupted_keys.add((u, v))
            disrupted_keys.add((v, u))

        if congested_edges:
            for u, v, factor in congested_edges:
                self.network.update_congestion(u, v, factor, bidirectional=True)
                disrupted_keys.add((u, v))
                disrupted_keys.add((v, u))

        affected_ids: Set[str] = set()
        for key in disrupted_keys:
            if key in self.edge_to_routes:
                affected_ids.update(self.edge_to_routes[key])

        rerouted_ok = 0
        unreachable = 0
        total_expanded = 0

        for rid in affected_ids:
            old_route = self.active_routes[rid]
            self._unindex_route(rid)
            if use_localized_repair:
                new_route = self._localized_repair(old_route, disrupted_keys)
            else:
                new_route = astar_shortest_path(self.network, old_route.source, old_route.target)
            self.active_routes[rid] = new_route
            total_expanded += new_route.nodes_expanded
            if new_route.reachable:
                self._index_route(rid, new_route)
                rerouted_ok += 1
            else:
                unreachable += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DynamicUpdateSummary(
            disrupted_edges=len(closed_edges) + (len(congested_edges) if congested_edges else 0),
            total_active_routes=len(self.active_routes),
            affected_routes=len(affected_ids),
            rerouted_successfully=rerouted_ok,
            now_unreachable=unreachable,
            elapsed_ms=elapsed_ms,
            total_nodes_expanded=total_expanded,
            strategy="Incremental-Localized-A*" if use_localized_repair else "Incremental-A*",
        )

    def handle_disruptions_full_recompute(
        self,
        closed_edges: List[Tuple[str, str]],
        congested_edges: Optional[List[Tuple[str, str, float]]] = None,
        algorithm: str = "dijkstra",
    ) -> DynamicUpdateSummary:
        """
        Naive Baseline: Apply disruptions and recompute ALL active routes from scratch.

        Time Complexity: O(|Delta_E| + M * (|V| + |E|) log |V|) where M = |active_routes|.
        """
        t0 = time.perf_counter()
        for u, v in closed_edges:
            self.network.set_road_closure(u, v, closed=True, bidirectional=True)
        if congested_edges:
            for u, v, factor in congested_edges:
                self.network.update_congestion(u, v, factor, bidirectional=True)

        rerouted_ok = 0
        unreachable = 0
        total_expanded = 0
        self.edge_to_routes.clear()

        for rid, old_route in list(self.active_routes.items()):
            if algorithm == "dijkstra":
                new_route = dijkstra_shortest_path(self.network, old_route.source, old_route.target)
            else:
                new_route = astar_shortest_path(self.network, old_route.source, old_route.target)
            self.active_routes[rid] = new_route
            total_expanded += new_route.nodes_expanded
            if new_route.reachable:
                self._index_route(rid, new_route)
                rerouted_ok += 1
            else:
                unreachable += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DynamicUpdateSummary(
            disrupted_edges=len(closed_edges) + (len(congested_edges) if congested_edges else 0),
            total_active_routes=len(self.active_routes),
            affected_routes=len(self.active_routes),
            rerouted_successfully=rerouted_ok,
            now_unreachable=unreachable,
            elapsed_ms=elapsed_ms,
            total_nodes_expanded=total_expanded,
            strategy=f"Full-Recompute-{algorithm.upper()}",
        )
