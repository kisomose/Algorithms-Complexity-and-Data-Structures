"""
Core domain models for the Emergency Response Optimization System (EROS).

All structures use immutable or explicitly validated dataclasses to ensure
type safety, clear serialization, and deterministic hashing/ordering.

Space Complexity:
    - Each entity instance uses O(1) memory (bounded fixed fields).
    - Storing |V| nodes, |E| edges, |I| incidents, |R| units requires
      Theta(|V| + |E| + |I| + |R|) memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import math


class NodeType(str, Enum):
    """Classification of physical locations in Uganda's emergency network."""
    INTERSECTION = "intersection"
    TOWN = "town"
    HOSPITAL = "hospital"
    RESPONSE_STATION = "response_station"
    SHELTER = "shelter"
    SUPPLY_DEPOT = "supply_depot"
    INCIDENT_ZONE = "incident_zone"


class RoadClass(str, Enum):
    """Ugandan road classification governing base travel speeds."""
    HIGHWAY = "highway"          # e.g., Kampala-Entebbe Expressway, Northern Corridor (80-100 km/h)
    ARTERIAL = "arterial"        # Major urban/district paved roads (50-70 km/h)
    COLLECTOR = "collector"      # Secondary paved/murram connectors (35-50 km/h)
    FEEDER = "feeder"            # Local access / rural murram roads (20-35 km/h)


class IncidentType(str, Enum):
    """Types of emergency incidents handled by EROS."""
    FLOOD = "flood"
    ROAD_ACCIDENT = "road_accident"
    FIRE = "fire"
    DISEASE_OUTBREAK = "disease_outbreak"
    LANDSLIDE = "landslide"
    MEDICAL_EMERGENCY = "medical_emergency"


class UnitType(str, Enum):
    """Types of deployable emergency response units."""
    AMBULANCE = "ambulance"
    FIRE_ENGINE = "fire_engine"
    RESCUE_BOAT = "rescue_boat"
    MEDICAL_TEAM = "medical_team"
    SUPPLY_TRUCK = "supply_truck"


@dataclass(frozen=True)
class LocationNode:
    """
    Represents a vertex v in V within the transport network.

    Space Complexity: O(1)
    """
    node_id: str
    name: str
    lat: float
    lon: float
    node_type: NodeType = NodeType.INTERSECTION
    district: str = "Kampala"
    capacity: int = 0  # Shelter beds, hospital capacity, or depot storage

    def __post_init__(self) -> None:
        if not (-90.0 <= self.lat <= 90.0):
            raise ValueError(f"Invalid latitude {self.lat} for node {self.node_id}")
        if not (-180.0 <= self.lon <= 180.0):
            raise ValueError(f"Invalid longitude {self.lon} for node {self.node_id}")
        if self.capacity < 0:
            raise ValueError(f"Capacity cannot be negative for node {self.node_id}")


@dataclass
class RoadEdge:
    """
    Represents a directed road link e = (u, v) in E with dynamic state.

    Dynamic conditions (flooding, congestion, road closure) mutate `is_open`,
    `congestion_factor`, and `flood_risk`, directly updating effective travel time.

    Space Complexity: O(1)
    """
    source: str
    target: str
    distance_km: float
    speed_limit_kmh: float
    road_class: RoadClass = RoadClass.ARTERIAL
    is_open: bool = True
    congestion_factor: float = 1.0  # >= 1.0 multiplier (1.0 = free flow)
    flood_risk: float = 0.0         # Probability [0, 1] of severe weather disruption
    variance_factor: float = 0.15   # Travel-time standard deviation ratio for uncertainty modeling

    def __post_init__(self) -> None:
        if self.distance_km < 0:
            raise ValueError(f"Negative distance {self.distance_km} on edge ({self.source}, {self.target})")
        if self.speed_limit_kmh <= 0:
            raise ValueError(f"Speed limit must be positive on edge ({self.source}, {self.target})")
        if self.congestion_factor < 1.0:
            raise ValueError("Congestion factor must be >= 1.0")
        if not (0.0 <= self.flood_risk <= 1.0):
            raise ValueError("Flood risk must be in [0.0, 1.0]")

    @property
    def base_travel_time_min(self) -> float:
        """Minimum free-flow travel time in minutes. Time Complexity: O(1)."""
        return (self.distance_km / self.speed_limit_kmh) * 60.0

    @property
    def travel_time_min(self) -> float:
        """Current effective travel time in minutes (inf if closed). Time Complexity: O(1)."""
        if not self.is_open:
            return math.inf
        return self.base_travel_time_min * self.congestion_factor

    def risk_adjusted_time_min(self, risk_aversion: float = 1.5) -> float:
        """
        Risk-penalized effective travel time incorporating flood/disruption hazard.
        Time Complexity: O(1).
        """
        if not self.is_open:
            return math.inf
        return self.travel_time_min * (1.0 + risk_aversion * self.flood_risk)


@dataclass
class Incident:
    """
    Represents an emergency incident report (possibly incomplete/uncertain).

    Space Complexity: O(1) (bounded required_units dict)
    """
    incident_id: str
    node_id: str
    incident_type: IncidentType
    severity: Optional[float]          # Scale 1.0 (minor) to 10.0 (catastrophic); None if unreported
    affected_population: Optional[int] # Estimated people impacted; None if incomplete report
    vulnerability_index: float = 0.5   # [0, 1] vulnerability (children, elderly, informal settlement)
    report_time_min: float = 0.0       # Simulation timestamp (minutes since epoch/start)
    confidence: float = 1.0            # [0, 1] report completeness/reliability
    required_units: Dict[UnitType, int] = field(default_factory=dict)
    supply_demand_kg: float = 0.0
    resolved: bool = False

    def __post_init__(self) -> None:
        if self.severity is not None and not (1.0 <= self.severity <= 10.0):
            raise ValueError(f"Severity must be in [1.0, 10.0], got {self.severity}")
        if self.affected_population is not None and self.affected_population < 0:
            raise ValueError("Affected population cannot be negative")
        if not (0.0 <= self.vulnerability_index <= 1.0):
            raise ValueError("Vulnerability index must be in [0.0, 1.0]")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("Confidence must be in [0.0, 1.0]")


@dataclass
class ResponseUnit:
    """
    Represents an emergency response asset (ambulance, fire engine, boat, medical team, truck).

    Space Complexity: O(1)
    """
    unit_id: str
    unit_type: UnitType
    home_node_id: str
    current_node_id: str
    capacity_kg: float = 500.0
    speed_multiplier: float = 1.0  # Emergency siren / off-road speed factor (>0)
    available: bool = True
    assigned_incident_id: Optional[str] = None
    available_at_min: float = 0.0


@dataclass(frozen=True)
class SupplyItem:
    """
    Represents a discrete relief supply package for constrained knapsack loading.

    Space Complexity: O(1)
    """
    item_id: str
    name: str
    weight_kg: int      # Discrete integer weight for 0/1 Knapsack DP
    utility_score: int  # Life-saving criticality score


@dataclass
class RouteResult:
    """Output of a shortest-path query."""
    source: str
    target: str
    path: List[str]
    total_time_min: float
    total_distance_km: float
    nodes_expanded: int
    algorithm: str
    computation_time_ms: float = 0.0
    reachable: bool = True


@dataclass
class AllocationDecision:
    """Output of assigning response units to a prioritized incident."""
    incident_id: str
    priority_score: float
    assigned_units: List[Tuple[str, UnitType, float]]  # (unit_id, unit_type, eta_min)
    unmet_demand: Dict[UnitType, int]
    estimated_first_arrival_min: float
    fully_satisfied: bool


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Compute great-circle distance in kilometers between two WGS84 coordinates.

    Used as an admissible, consistent geometric lower bound for A* search.
    Time Complexity: O(1)
    Space Complexity: O(1)
    """
    r_earth_km = 6371.0088
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return r_earth_km * c
