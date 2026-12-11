"""
Divide-and-Conquer Spatial Indexing: 2D KD-Tree for Geographic Queries.

Enables rapid nearest-neighbor and k-nearest-neighbor lookups of hospitals,
response stations, shelters, or incidents by (latitude, longitude) without
scanning all |V| nodes on every dispatch request.

Recurrence Relations (analyzed formally in Milestone 3):
    - Construction (sorting at each recursive split):
        T(n) = 2 T(n / 2) + Theta(n log n)  =>  T(n) = Theta(n log^2 n)
      (or with pre-sorted coordinate arrays / linear-time median selection:
        T(n) = 2 T(n / 2) + Theta(n)        =>  T(n) = Theta(n log n))
      Here we implement pre-sorted dual-axis divide-and-conquer construction
      achieving exact Theta(n log n) build time!
    - Balanced Nearest-Neighbor Search:
        Average Case: O(log n)
        Worst Case:   O(n) (pathological collinear/equidistant points)
    - Space Complexity: Theta(n)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import heapq
import math

from .models import LocationNode, haversine_km


@dataclass
class _KDNode:
    """Internal binary tree node of the 2D KD-Tree. Space: O(1)."""
    location: LocationNode
    axis: int  # 0 = latitude, 1 = longitude
    left: Optional[_KDNode] = None
    right: Optional[_KDNode] = None


class SpatialKDTree:
    """
    2D Divide-and-Conquer KD-Tree over WGS84 geographic coordinates.

    Supports:
        - Theta(n log n) construction via dual pre-sorted divide-and-conquer
        - O(log n) average-case k-nearest-neighbor geographic search using
          conservative Haversine axis-plane pruning
        - Radius search for identifying all facilities/incidents within R km
    """

    def __init__(self, locations: List[LocationNode]) -> None:
        self._size = len(locations)
        if not locations:
            self._root: Optional[_KDNode] = None
            return

        # Pre-sort once by latitude and once by longitude: O(n log n)
        by_lat = sorted(locations, key=lambda n: (n.lat, n.lon, n.node_id))
        by_lon = sorted(locations, key=lambda n: (n.lon, n.lat, n.node_id))
        self._root = self._build(by_lat, by_lon, depth=0)

    @property
    def size(self) -> int:
        return self._size

    def _build(
        self,
        by_lat: List[LocationNode],
        by_lon: List[LocationNode],
        depth: int,
    ) -> Optional[_KDNode]:
        """
        Divide-and-conquer recursive construction maintaining sorted order.

        Recurrence: T(n) = 2 T(n/2) + Theta(n)  =>  T(n) = Theta(n log n)
        Auxiliary Space: O(n) for partition slices + O(log n) recursion stack.
        """
        n = len(by_lat)
        if n == 0:
            return None
        if n == 1:
            return _KDNode(location=by_lat[0], axis=depth % 2)

        axis = depth % 2
        mid = n // 2

        if axis == 0:
            median = by_lat[mid]
            left_lat = by_lat[:mid]
            right_lat = by_lat[mid + 1 :]
            left_ids = {node.node_id for node in left_lat}
            left_lon = [node for node in by_lon if node.node_id in left_ids]
            right_lon = [
                node for node in by_lon
                if node.node_id not in left_ids and node.node_id != median.node_id
            ]
        else:
            median = by_lon[mid]
            left_lon = by_lon[:mid]
            right_lon = by_lon[mid + 1 :]
            left_ids = {node.node_id for node in left_lon}
            left_lat = [node for node in by_lat if node.node_id in left_ids]
            right_lat = [
                node for node in by_lat
                if node.node_id not in left_ids and node.node_id != median.node_id
            ]

        return _KDNode(
            location=median,
            axis=axis,
            left=self._build(left_lat, left_lon, depth + 1),
            right=self._build(right_lat, right_lon, depth + 1),
        )

    @staticmethod
    def _plane_distance_km(query_lat: float, query_lon: float, node: LocationNode, axis: int) -> float:
        """
        Lower bound on Haversine distance from query point to the splitting hyperplane.
        For latitude split, meridian arc is exact. For longitude split, minimum
        parallel arc between the two latitudes gives an admissible lower bound.
        Time Complexity: O(1).
        """
        if axis == 0:
            return haversine_km(query_lat, query_lon, node.lat, query_lon)
        # Conservative lower bound across latitudes up to Uganda/equatorial bounds
        max_abs_lat = max(abs(query_lat), abs(node.lat))
        return haversine_km(max_abs_lat, query_lon, max_abs_lat, node.lon)

    def k_nearest(self, lat: float, lon: float, k: int = 1) -> List[Tuple[LocationNode, float]]:
        """
        Find the k geographically nearest locations to (lat, lon).

        Uses a bounded max-heap of size k and branch-and-bound hyperplane pruning.

        Time Complexity:
            - Average Case: O(k log k + log n)
            - Worst Case:   O(n log k)
        Space Complexity: O(k + log n)
        """
        if k <= 0 or self._root is None:
            return []

        # Max-heap stores (-dist_km, tie_breaker_id, LocationNode)
        best_heap: List[Tuple[float, str, LocationNode]] = []

        def _search(curr: Optional[_KDNode]) -> None:
            if curr is None:
                return
            dist = haversine_km(lat, lon, curr.location.lat, curr.location.lon)
            if len(best_heap) < k:
                heapq.heappush(best_heap, (-dist, curr.location.node_id, curr.location))
            elif dist < -best_heap[0][0]:
                heapq.heapreplace(best_heap, (-dist, curr.location.node_id, curr.location))

            query_coord = lat if curr.axis == 0 else lon
            node_coord = curr.location.lat if curr.axis == 0 else curr.location.lon

            near_branch, far_branch = (
                (curr.left, curr.right) if query_coord < node_coord else (curr.right, curr.left)
            )
            _search(near_branch)

            # Prune far branch only if heap is full AND splitting plane is farther than k-th best
            plane_dist = self._plane_distance_km(lat, lon, curr.location, curr.axis)
            if len(best_heap) < k or plane_dist < -best_heap[0][0]:
                _search(far_branch)

        _search(self._root)
        results = [(node, -neg_d) for neg_d, _, node in best_heap]
        results.sort(key=lambda item: item[1])
        return results

    def radius_search(self, lat: float, lon: float, radius_km: float) -> List[Tuple[LocationNode, float]]:
        """
        Find all indexed locations within `radius_km` of (lat, lon).

        Time Complexity: O(sqrt(n) + m) average for m returned points; O(n) worst case.
        Space Complexity: O(m + log n).
        """
        if radius_km < 0 or self._root is None:
            return []

        matches: List[Tuple[LocationNode, float]] = []

        def _search(curr: Optional[_KDNode]) -> None:
            if curr is None:
                return
            dist = haversine_km(lat, lon, curr.location.lat, curr.location.lon)
            if dist <= radius_km:
                matches.append((curr.location, dist))

            query_coord = lat if curr.axis == 0 else lon
            node_coord = curr.location.lat if curr.axis == 0 else curr.location.lon
            near_branch, far_branch = (
                (curr.left, curr.right) if query_coord < node_coord else (curr.right, curr.left)
            )
            _search(near_branch)
            if self._plane_distance_km(lat, lon, curr.location, curr.axis) <= radius_km:
                _search(far_branch)

        _search(self._root)
        matches.sort(key=lambda item: item[1])
        return matches
