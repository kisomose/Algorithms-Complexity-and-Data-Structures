"""
Incident Prioritization, Resource Allocation, and Constrained Supply Loading.

Implements:
    1. Multi-Criteria Priority Scoring Function with Anti-Starvation Aging and
       Incomplete-Report Confidence Handling.
    2. IncidentPriorityQueue: Binary Max-Heap with lazy deletion supporting
       dynamic priority updates in O(log |I|) amortized time.
    3. ResourceAllocator:
       - EROS Priority-Weighted Constrained Greedy Allocation (nearest fastest
         available response units matched by unit type to highest-priority incidents)
       - FIFO Unprioritized Baseline Allocator (for Milestone 4 comparative evaluation)
    4. solve_supply_knapsack_dp: Exact 0/1 Knapsack Dynamic Programming for loading
       maximum life-saving relief value onto a capacity-constrained emergency vehicle
       in Theta(m * W) time, alongside a Greedy value-to-weight ratio heuristic
       (O(m log m)) for trade-off comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import heapq
import math

from .graph import DynamicRoadNetwork
from .models import (
    AllocationDecision,
    Incident,
    IncidentType,
    ResponseUnit,
    SupplyItem,
    UnitType,
)
from .routing import astar_shortest_path


# Historical prior averages for Uganda incident types (used when reports are incomplete)
INCIDENT_PRIORS: Dict[IncidentType, Tuple[float, int]] = {
    IncidentType.FLOOD: (7.5, 250),
    IncidentType.LANDSLIDE: (8.5, 180),
    IncidentType.FIRE: (7.8, 90),
    IncidentType.DISEASE_OUTBREAK: (8.0, 300),
    IncidentType.ROAD_ACCIDENT: (6.8, 25),
    IncidentType.MEDICAL_EMERGENCY: (7.2, 5),
}


def compute_priority_score(
    incident: Incident,
    current_time_min: float,
    w_severity: float = 0.45,
    w_population: float = 0.25,
    w_vulnerability: float = 0.20,
    w_aging: float = 0.10,
    aging_horizon_min: float = 120.0,
) -> float:
    """
    Compute a normalized [0, 100+] multi-criteria priority score for an incident.

    Decision Criteria:
        1. Clinical/Hazard Severity (45%): Uses reported severity or Bayesian-blended
           incident-type prior when missing/uncertain.
        2. Affected Population Scale (25%): Logarithmic scaling log10(1 + pop)/4 to
           prevent massive urban incidents from completely starving rural emergencies.
        3. Community Vulnerability Index (20%): Accounts for high-risk demographics
           (informal settlements, elderly, children, maternal health needs).
        4. Anti-Starvation Wait-Time Aging (10%): Linearly boosts neglected incidents
           as waiting time approaches `aging_horizon_min` so lower-severity incidents
           are guaranteed eventual service (fairness constraint).

    Time Complexity: O(1)
    Space Complexity: O(1)
    """
    prior_sev, prior_pop = INCIDENT_PRIORS.get(incident.incident_type, (6.0, 50))
    conf = incident.confidence

    # Bayesian shrinkage toward incident-type prior when report is incomplete or low confidence
    if incident.severity is None:
        eff_severity = prior_sev
    else:
        eff_severity = conf * incident.severity + (1.0 - conf) * prior_sev

    if incident.affected_population is None:
        eff_pop = float(prior_pop)
    else:
        eff_pop = conf * incident.affected_population + (1.0 - conf) * prior_pop

    sev_norm = eff_severity / 10.0  # [0.1, 1.0]
    pop_norm = min(1.0, math.log10(1.0 + max(0.0, eff_pop)) / 4.0)  # Caps smoothly near 10,000
    vuln_norm = incident.vulnerability_index
    wait_min = max(0.0, current_time_min - incident.report_time_min)
    aging_norm = min(2.0, wait_min / max(1.0, aging_horizon_min))  # Can exceed 1.0 if long overdue

    raw_score = (
        w_severity * sev_norm
        + w_population * pop_norm
        + w_vulnerability * vuln_norm
        + w_aging * aging_norm
    )
    return round(raw_score * 100.0, 4)


class IncidentPriorityQueue:
    """
    Dynamic Max-Priority Queue for Emergency Incidents using a Binary Heap
    with versioned lazy deletion.

    Operations & Complexity (I = active incidents):
        - push / update_priority: O(log |I|)
        - pop_highest:            O(log |I|) amortized
        - remove:                 O(1) lazy invalidation
        - peek:                   O(log |I|) amortized (skipping stale entries)
    Space Complexity: O(|I| + U) where U is the number of lazy priority updates
    before periodic compaction (automatically compacted when stale entries > 2|I|).
    """

    def __init__(self) -> None:
        # Min-heap stores (-priority, report_time, incident_id, version_token)
        self._heap: List[Tuple[float, float, str, int]] = []
        self._incidents: Dict[str, Incident] = {}
        self._latest_version: Dict[str, int] = {}
        self._counter: int = 0

    def __len__(self) -> int:
        return len(self._incidents)

    def is_empty(self) -> bool:
        return len(self._incidents) == 0

    def push_or_update(self, incident: Incident, current_time_min: float) -> float:
        """Insert a new incident or update an existing incident's priority. Time: O(log |I|)."""
        score = compute_priority_score(incident, current_time_min)
        self._counter += 1
        token = self._counter
        self._incidents[incident.incident_id] = incident
        self._latest_version[incident.incident_id] = token
        heapq.heappush(self._heap, (-score, incident.report_time_min, incident.incident_id, token))
        # Periodic heap compaction to bound memory to O(|I|)
        if len(self._heap) > max(64, 3 * len(self._incidents)):
            self._compact()
        return score

    def _compact(self) -> None:
        """Rebuild heap discarding stale lazy-deleted entries. Time: O(|I|)."""
        self._heap = [
            entry for entry in self._heap
            if self._latest_version.get(entry[2]) == entry[3]
        ]
        heapq.heapify(self._heap)

    def remove(self, incident_id: str) -> Optional[Incident]:
        """Lazily delete an incident from the queue. Time: O(1)."""
        inc = self._incidents.pop(incident_id, None)
        self._latest_version.pop(incident_id, None)
        return inc

    def pop_highest(self) -> Tuple[Incident, float]:
        """Extract the highest-priority valid incident. Time: O(log |I|) amortized."""
        while self._heap:
            neg_score, _, inc_id, token = heapq.heappop(self._heap)
            if self._latest_version.get(inc_id) == token:
                inc = self._incidents.pop(inc_id)
                del self._latest_version[inc_id]
                return inc, -neg_score
        raise IndexError("pop_highest from empty IncidentPriorityQueue")

    def re_score_all(self, current_time_min: float) -> None:
        """Recompute aging-adjusted scores for all waiting incidents in O(|I|)."""
        new_heap: List[Tuple[float, float, str, int]] = []
        for inc_id, inc in self._incidents.items():
            score = compute_priority_score(inc, current_time_min)
            self._counter += 1
            self._latest_version[inc_id] = self._counter
            new_heap.append((-score, inc.report_time_min, inc_id, self._counter))
        heapq.heapify(new_heap)
        self._heap = new_heap


class ResourceAllocator:
    """
    Allocates limited emergency response units to prioritized incidents under
    unit-type, availability, reachability, and response-time constraints.

    Time Complexity (for |I| incidents and |R| response units):
        - Using per-incident spatial pre-filtering (top-K nearest candidate units by
          Haversine distance) + A* verification:
          O(|I| log |I| + |I| * (|R| + K * (|V| + |E|) log |V|))
    Space Complexity:
        - O(|I| + |R| + |V|)
    """

    def __init__(self, network: DynamicRoadNetwork, units: List[ResponseUnit]) -> None:
        self.network = network
        self.units: Dict[str, ResponseUnit] = {u.unit_id: u for u in units}

    def _find_best_units_for_type(
        self,
        incident_node: str,
        unit_type: UnitType,
        quantity_needed: int,
        current_time_min: float,
        max_candidates: int = 8,
    ) -> List[Tuple[ResponseUnit, float]]:
        """
        Select up to `quantity_needed` available units of `unit_type` with minimum
        network ETA. Pre-filters by Haversine lower bound to avoid unnecessary A* calls.
        """
        available = [
            u for u in self.units.values()
            if u.unit_type == unit_type and u.available and u.available_at_min <= current_time_min
        ]
        if not available:
            return []

        # Pre-sort candidates by geographic lower-bound ETA: O(|R_t| log |R_t|)
        available.sort(
            key=lambda u: self.network.euclidean_travel_time_lower_bound(
                u.current_node_id, incident_node
            )
            / max(0.25, u.speed_multiplier)
        )

        # Evaluate exact road-network ETA via A* on top candidates
        scored: List[Tuple[float, ResponseUnit]] = []
        probe_limit = max(max_candidates, quantity_needed * 3)
        for u in available[:probe_limit]:
            route = astar_shortest_path(self.network, u.current_node_id, incident_node)
            if route.reachable:
                eta = route.total_time_min / max(0.25, u.speed_multiplier)
                scored.append((eta, u))

        scored.sort(key=lambda item: item[0])
        return [(u, eta) for eta, u in scored[:quantity_needed]]

    def allocate_batch_prioritized(
        self,
        incidents: List[Incident],
        current_time_min: float,
        service_duration_min: float = 45.0,
    ) -> List[AllocationDecision]:
        """
        EROS Priority-Queue Greedy Allocation.
        Processes incidents in descending multi-criteria priority order, assigning
        minimum-ETA units satisfying type constraints.
        """
        pq = IncidentPriorityQueue()
        for inc in incidents:
            if not inc.resolved:
                pq.push_or_update(inc, current_time_min)

        decisions: List[AllocationDecision] = []
        while not pq.is_empty():
            inc, score = pq.pop_highest()
            decisions.append(
                self._allocate_single(inc, score, current_time_min, service_duration_min)
            )
        return decisions

    def allocate_batch_fifo(
        self,
        incidents: List[Incident],
        current_time_min: float,
        service_duration_min: float = 45.0,
    ) -> List[AllocationDecision]:
        """
        Unprioritized First-In-First-Out (FIFO) Baseline Allocator.
        Used in Milestone 4 to quantify response-time and triage improvements of EROS.
        """
        ordered = sorted(
            [inc for inc in incidents if not inc.resolved],
            key=lambda i: (i.report_time_min, i.incident_id),
        )
        decisions: List[AllocationDecision] = []
        for inc in ordered:
            score = compute_priority_score(inc, current_time_min)
            decisions.append(
                self._allocate_single(inc, score, current_time_min, service_duration_min)
            )
        return decisions

    def _allocate_single(
        self,
        inc: Incident,
        score: float,
        current_time_min: float,
        service_duration_min: float,
    ) -> AllocationDecision:
        assigned: List[Tuple[str, UnitType, float]] = []
        unmet: Dict[UnitType, int] = {}

        for u_type, qty in inc.required_units.items():
            if qty <= 0:
                continue
            chosen = self._find_best_units_for_type(
                inc.node_id, u_type, qty, current_time_min
            )
            for unit, eta in chosen:
                unit.available = False
                unit.assigned_incident_id = inc.incident_id
                unit.available_at_min = current_time_min + eta + service_duration_min
                assigned.append((unit.unit_id, unit.unit_type, round(eta, 2)))
            shortfall = qty - len(chosen)
            if shortfall > 0:
                unmet[u_type] = shortfall

        first_eta = min((a[2] for a in assigned), default=math.inf)
        fully_ok = len(unmet) == 0 and len(assigned) > 0
        if fully_ok:
            inc.resolved = True

        return AllocationDecision(
            incident_id=inc.incident_id,
            priority_score=score,
            assigned_units=assigned,
            unmet_demand=unmet,
            estimated_first_arrival_min=first_eta,
            fully_satisfied=fully_ok,
        )


@dataclass
class KnapsackResult:
    """Output of constrained emergency supply kit loading."""
    selected_items: List[SupplyItem]
    total_weight_kg: int
    total_utility: int
    capacity_kg: int
    algorithm: str


def solve_supply_knapsack_dp(
    items: List[SupplyItem], capacity_kg: int
) -> KnapsackResult:
    """
    Exact 0/1 Knapsack Dynamic Programming for Constrained Relief Supply Loading.

    Given m discrete emergency supply packages (trauma kits, cholera ORS kits,
    water purifiers, blankets, tents) and a vehicle payload capacity W (kg),
    selects the subset maximizing total life-saving utility.

    DP Recurrence:
        DP[i][w] = max(DP[i-1][w], utility_i + DP[i-1][w - weight_i])  if weight_i <= w
        DP[i][w] = DP[i-1][w]                                          otherwise

    Time Complexity:  Theta(m * W)  (pseudo-polynomial; NP-hard in input bit-length)
    Space Complexity: Theta(m * W)  (full table retained for exact item backtracking)
    """
    if capacity_kg < 0:
        raise ValueError("Vehicle capacity cannot be negative")
    m = len(items)
    if m == 0 or capacity_kg == 0:
        return KnapsackResult([], 0, 0, capacity_kg, "0/1-Knapsack-DP-Exact")

    dp = [[0] * (capacity_kg + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        w_i = items[i - 1].weight_kg
        v_i = items[i - 1].utility_score
        prev_row = dp[i - 1]
        curr_row = dp[i]
        for w in range(capacity_kg + 1):
            best = prev_row[w]
            if w_i <= w:
                cand = prev_row[w - w_i] + v_i
                if cand > best:
                    best = cand
            curr_row[w] = best

    # Backtrack selected items: O(m)
    selected: List[SupplyItem] = []
    w_rem = capacity_kg
    for i in range(m, 0, -1):
        if dp[i][w_rem] != dp[i - 1][w_rem]:
            item = items[i - 1]
            selected.append(item)
            w_rem -= item.weight_kg
    selected.reverse()

    total_w = sum(it.weight_kg for it in selected)
    return KnapsackResult(
        selected_items=selected,
        total_weight_kg=total_w,
        total_utility=dp[m][capacity_kg],
        capacity_kg=capacity_kg,
        algorithm="0/1-Knapsack-DP-Exact",
    )


def solve_supply_knapsack_greedy(
    items: List[SupplyItem], capacity_kg: int
) -> KnapsackResult:
    """
    Greedy Density Heuristic (value/weight ratio) for 0/1 Supply Loading.
    Fast O(m log m) alternative when capacity W or item count m is very large;
    paired with single-best-item safeguard (giving a 1/2-approximation guarantee).

    Time Complexity: O(m log m)
    Space Complexity: O(m)
    """
    if capacity_kg < 0:
        raise ValueError("Vehicle capacity cannot be negative")
    feasible = [it for it in items if 0 < it.weight_kg <= capacity_kg]
    if not feasible:
        return KnapsackResult([], 0, 0, capacity_kg, "Knapsack-Greedy-HalfApprox")

    ordered = sorted(feasible, key=lambda it: it.utility_score / it.weight_kg, reverse=True)
    chosen: List[SupplyItem] = []
    used_w = 0
    total_u = 0
    for it in ordered:
        if used_w + it.weight_kg <= capacity_kg:
            chosen.append(it)
            used_w += it.weight_kg
            total_u += it.utility_score

    # Classic 1/2-approximation safeguard: compare against best single feasible item
    best_single = max(feasible, key=lambda it: it.utility_score)
    if best_single.utility_score > total_u:
        return KnapsackResult(
            selected_items=[best_single],
            total_weight_kg=best_single.weight_kg,
            total_utility=best_single.utility_score,
            capacity_kg=capacity_kg,
            algorithm="Knapsack-Greedy-HalfApprox",
        )

    return KnapsackResult(
        selected_items=chosen,
        total_weight_kg=used_w,
        total_utility=total_u,
        capacity_kg=capacity_kg,
        algorithm="Knapsack-Greedy-HalfApprox",
    )
