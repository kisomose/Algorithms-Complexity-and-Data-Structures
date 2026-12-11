"""
Dynamic Road Network Graph Data Structure and Connectivity Algorithms.

Implements:
    1. DynamicRoadNetwork: Adjacency-list directed weighted graph with reverse
       adjacency list, hash-indexed edge lookup, version tracking, and safe
       copy-on-write snapshotting for concurrent readers.
    2. DisjointSetUnion (Union-Find): Path compression + union by rank for
       near-constant amortized connectivity queries O(alpha(V)).
    3. Tarjan's Bridge-Finding Algorithm: Identifies single-point-of-failure
       road segments whose flood closure disconnects communities in Theta(V + E).
    4. Connected Components via BFS/DSU for post-disaster isolation assessment.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from typing import Dict, Iterable, List, Optional, Set, Tuple
import math

from .models import LocationNode, NodeType, RoadClass, RoadEdge, haversine_km


class DisjointSetUnion:
    """
    Disjoint Set Union (Union-Find) with path compression and union by rank.

    Time Complexity:
        - make_set: O(1)
        - find(x): O(alpha(n)) amortized (inverse Ackermann function)
        - union(x, y): O(alpha(n)) amortized
        - connected(x, y): O(alpha(n)) amortized
    Space Complexity:
        - Theta(n) for parent and rank hash tables.
    """

    def __init__(self, elements: Iterable[str] = ()) -> None:
        self._parent: Dict[str, str] = {}
        self._rank: Dict[str, int] = {}
        self._component_count: int = 0
        for elem in elements:
            self.make_set(elem)

    def make_set(self, x: str) -> None:
        """Register a singleton set if not present. Time: O(1)."""
        if x not in self._parent:
            self._parent[x] = x
            self._rank[x] = 0
            self._component_count += 1

    def find(self, x: str) -> str:
        """Find representative root with iterative path halving. Time: O(alpha(n)) amortized."""
        if x not in self._parent:
            raise KeyError(f"Element {x!r} not in DisjointSetUnion")
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        curr = x
        while self._parent[curr] != root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt
        return root

    def union(self, x: str, y: str) -> bool:
        """Merge sets containing x and y by rank. Returns True if merged. Time: O(alpha(n))."""
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return False
        if self._rank[rx] < self._rank[ry]:
            rx, ry = ry, rx
        self._parent[ry] = rx
        if self._rank[rx] == self._rank[ry]:
            self._rank[rx] += 1
        self._component_count -= 1
        return True

    def connected(self, x: str, y: str) -> bool:
        """Check whether x and y lie in the same component. Time: O(alpha(n))."""
        return self.find(x) == self.find(y)

    @property
    def num_components(self) -> int:
        """Current number of disjoint components. Time: O(1)."""
        return self._component_count


class DynamicRoadNetwork:
    """
    Adjacency-list representation of Uganda's dynamic road transport network.

    Maintains:
        - `nodes`: Dict[node_id, LocationNode]
        - `adj`: Dict[u, Dict[v, RoadEdge]] (O(1) expected edge lookup & update)
        - `rev_adj`: Dict[v, Dict[u, RoadEdge]] (supports backward search / affected-node propagation)
        - `max_speed_kmh`: Global maximum speed across all open edges (for admissible A* heuristic)
        - `version`: Monotonic counter incremented on every dynamic topology/weight mutation

    Space Complexity:
        Theta(|V| + |E|) — optimal for sparse road networks where |E| = O(|V|),
        unlike an adjacency matrix which requires Theta(|V|^2).
    """

    def __init__(self) -> None:
        self.nodes: Dict[str, LocationNode] = {}
        self.adj: Dict[str, Dict[str, RoadEdge]] = {}
        self.rev_adj: Dict[str, Dict[str, RoadEdge]] = {}
        self.max_speed_kmh: float = 100.0
        self.version: int = 0
        self._edge_count: int = 0

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return self._edge_count

    def add_node(self, node: LocationNode) -> None:
        """Insert or update a location vertex. Time Complexity: O(1) expected."""
        self.nodes[node.node_id] = node
        if node.node_id not in self.adj:
            self.adj[node.node_id] = {}
            self.rev_adj[node.node_id] = {}
        self.version += 1

    def add_edge(self, edge: RoadEdge, bidirectional: bool = True) -> None:
        """
        Add a directed road link (and optionally its reverse twin).

        Time Complexity: O(1) expected.
        Space Complexity: O(1) amortized.
        """
        if edge.source not in self.nodes or edge.target not in self.nodes:
            raise KeyError(
                f"Both endpoints ({edge.source}, {edge.target}) must exist before adding edge"
            )
        is_new = edge.target not in self.adj[edge.source]
        self.adj[edge.source][edge.target] = edge
        self.rev_adj[edge.target][edge.source] = edge
        if is_new:
            self._edge_count += 1
        if edge.speed_limit_kmh > self.max_speed_kmh:
            self.max_speed_kmh = edge.speed_limit_kmh

        if bidirectional:
            rev = RoadEdge(
                source=edge.target,
                target=edge.source,
                distance_km=edge.distance_km,
                speed_limit_kmh=edge.speed_limit_kmh,
                road_class=edge.road_class,
                is_open=edge.is_open,
                congestion_factor=edge.congestion_factor,
                flood_risk=edge.flood_risk,
                variance_factor=edge.variance_factor,
            )
            rev_new = edge.source not in self.adj[edge.target]
            self.adj[edge.target][edge.source] = rev
            self.rev_adj[edge.source][edge.target] = rev
            if rev_new:
                self._edge_count += 1

        self.version += 1

    def get_edge(self, u: str, v: str) -> Optional[RoadEdge]:
        """Lookup edge (u, v) in O(1) expected time."""
        return self.adj.get(u, {}).get(v)

    def neighbors(self, u: str) -> Iterable[Tuple[str, RoadEdge]]:
        """Iterate outgoing edges from node u. Time: O(deg+(u))."""
        if u not in self.adj:
            raise KeyError(f"Unknown node {u!r}")
        return self.adj[u].items()

    def set_road_closure(self, u: str, v: str, closed: bool = True, bidirectional: bool = True) -> bool:
        """
        Dynamically close or reopen a road segment (e.g., due to flooding or accident).

        Time Complexity: O(1) expected.
        """
        updated = False
        edge = self.get_edge(u, v)
        if edge is not None:
            edge.is_open = not closed
            updated = True
        if bidirectional:
            rev = self.get_edge(v, u)
            if rev is not None:
                rev.is_open = not closed
                updated = True
        if updated:
            self.version += 1
        return updated

    def update_congestion(
        self, u: str, v: str, congestion_factor: float, bidirectional: bool = True
    ) -> bool:
        """
        Dynamically update congestion/weather slowdown multiplier on a road segment.

        Time Complexity: O(1) expected.
        """
        if congestion_factor < 1.0:
            raise ValueError("Congestion factor must be >= 1.0")
        updated = False
        edge = self.get_edge(u, v)
        if edge is not None:
            edge.congestion_factor = congestion_factor
            updated = True
        if bidirectional:
            rev = self.get_edge(v, u)
            if rev is not None:
                rev.congestion_factor = congestion_factor
                updated = True
        if updated:
            self.version += 1
        return updated

    def get_nodes_by_type(self, node_type: NodeType) -> List[LocationNode]:
        """Filter nodes by functional role. Time Complexity: Theta(|V|)."""
        return [n for n in self.nodes.values() if n.node_type == node_type]

    def build_connectivity_dsu(self) -> DisjointSetUnion:
        """
        Construct a DisjointSetUnion over all currently OPEN edges.

        Time Complexity: O(|V| + |E| * alpha(|V|))
        Space Complexity: Theta(|V|)
        """
        dsu = DisjointSetUnion(self.nodes.keys())
        for u, nbrs in self.adj.items():
            for v, edge in nbrs.items():
                if edge.is_open:
                    dsu.union(u, v)
        return dsu

    def connected_components(self) -> List[Set[str]]:
        """
        Identify connected components over currently open edges using BFS.
        Used to detect communities isolated by floods or bridge washouts.

        Time Complexity: Theta(|V| + |E|)
        Space Complexity: Theta(|V|)
        """
        visited: Set[str] = set()
        components: List[Set[str]] = []

        for start in self.nodes:
            if start in visited:
                continue
            comp: Set[str] = set()
            queue: deque[str] = deque([start])
            visited.add(start)
            while queue:
                curr = queue.popleft()
                comp.add(curr)
                for nxt, edge in self.adj[curr].items():
                    if edge.is_open and nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
            components.append(comp)

        return components

    def find_critical_bridges(self) -> List[Tuple[str, str]]:
        """
        Tarjan's Bridge-Finding Algorithm (iterative/DFS) on the undirected
        projection of currently open roads.

        Identifies single-point-of-failure road links whose closure splits the
        emergency network into disconnected subgraphs (critical for disaster
        resilience planning in flood-prone corridors).

        Time Complexity: Theta(|V| + |E|)
        Space Complexity: Theta(|V| + |E|)
        """
        # Build undirected open adjacency list
        undirected: Dict[str, Set[str]] = {u: set() for u in self.nodes}
        for u, nbrs in self.adj.items():
            for v, edge in nbrs.items():
                if edge.is_open:
                    undirected[u].add(v)
                    undirected[v].add(u)

        disc: Dict[str, int] = {}
        low: Dict[str, int] = {}
        bridges: List[Tuple[str, str]] = []
        timer = 0

        # Iterative DFS to avoid Python recursion-depth limits on large networks (V >= 2500)
        for root in self.nodes:
            if root in disc:
                continue
            # Stack frames: (node, parent, iterator over neighbors)
            disc[root] = low[root] = timer
            timer += 1
            stack: List[Tuple[str, Optional[str], List[str], int]] = [
                (root, None, list(undirected[root]), 0)
            ]

            while stack:
                u, parent, nbr_list, idx = stack[-1]
                if idx < len(nbr_list):
                    v = nbr_list[idx]
                    stack[-1] = (u, parent, nbr_list, idx + 1)
                    if v == parent:
                        continue
                    if v not in disc:
                        disc[v] = low[v] = timer
                        timer += 1
                        stack.append((v, u, list(undirected[v]), 0))
                    else:
                        low[u] = min(low[u], disc[v])
                else:
                    stack.pop()
                    if parent is not None:
                        low[parent] = min(low[parent], low[u])
                        if low[u] > disc[parent]:
                            bridges.append((min(parent, u), max(parent, u)))

        return bridges

    def euclidean_travel_time_lower_bound(self, u: str, v: str) -> float:
        """
        Admissible lower bound on travel time (minutes) between u and v using
        great-circle Haversine distance divided by global max_speed_kmh.

        Time Complexity: O(1)
        """
        nu = self.nodes[u]
        nv = self.nodes[v]
        dist_km = haversine_km(nu.lat, nu.lon, nv.lat, nv.lon)
        return (dist_km / self.max_speed_kmh) * 60.0

    def snapshot(self) -> DynamicRoadNetwork:
        """
        Create an isolated deep-copy snapshot for safe concurrent/parallel reading.

        Time Complexity: Theta(|V| + |E|)
        Space Complexity: Theta(|V| + |E|)
        """
        return deepcopy(self)

    def to_adjacency_matrix(self) -> Tuple[List[str], List[List[float]]]:
        """
        Convert graph into a dense adjacency matrix (for Floyd-Warshall baseline
        and space-complexity comparison).

        Time Complexity: Theta(|V|^2)
        Space Complexity: Theta(|V|^2)
        """
        node_ids = list(self.nodes.keys())
        idx_map = {nid: i for i, nid in enumerate(node_ids)}
        n = len(node_ids)
        matrix = [[math.inf] * n for _ in range(n)]
        for i in range(n):
            matrix[i][i] = 0.0
        for u, nbrs in self.adj.items():
            iu = idx_map[u]
            for v, edge in nbrs.items():
                iv = idx_map[v]
                matrix[iu][iv] = min(matrix[iu][iv], edge.travel_time_min)
        return node_ids, matrix
