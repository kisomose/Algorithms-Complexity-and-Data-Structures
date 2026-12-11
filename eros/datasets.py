"""
Synthetic Uganda Emergency Datasets and Reproducible Benchmark Generators.

All datasets are clearly identified as SYNTHETIC operational models anchored to
real Ugandan geographic coordinates (WGS84), realistic road corridors, and
documented Ugandan hazard profiles (Kampala/Bwaise urban flash floods, Kasese
Nyamwamba River flooding, Bududa Mt. Elgon landslides, highway road traffic
accidents, and regional disease outbreaks).

Provides:
    1. `build_uganda_national_network()`: 28-node realistic Uganda & Greater
       Kampala transport network with hospitals, NECOC/Red Cross supply depots,
       response stations, shelters, and flood-prone corridors.
    2. `build_uganda_crisis_scenario()`: Multi-hazard disaster scenario (floods,
       landslide, road crash, fire, incomplete disease outbreak report), fleet
       of response units, and emergency relief supply catalog.
    3. `generate_synthetic_uganda_network(num_nodes, seed)`: Scalable sparse
       planar-plus-highway synthetic road network within Uganda's geographic
       bounding box for Milestone 4 complexity & scalability benchmarks
       (N = 50 to 5,000+ nodes).
    4. `export_scenario_json()`: Exports generated synthetic data to `data/`
       for submission reproducibility.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple
import json
import math
import random

from .graph import DynamicRoadNetwork
from .models import (
    Incident,
    IncidentType,
    LocationNode,
    NodeType,
    ResponseUnit,
    RoadClass,
    RoadEdge,
    SupplyItem,
    UnitType,
    haversine_km,
)


def build_uganda_national_network() -> DynamicRoadNetwork:
    """
    Construct a 28-node synthetic operational network anchored to real Ugandan
    cities, Greater Kampala divisions, national referral hospitals, and major
    highway corridors.

    Road distances use great-circle distance * 1.18 road-winding factor so every
    edge satisfies road_distance >= Haversine_distance (preserving A* admissibility).
    """
    net = DynamicRoadNetwork()

    raw_nodes: List[Tuple[str, str, float, float, NodeType, str, int]] = [
        # Greater Kampala Metropolitan Area (dense urban emergency cluster)
        ("KLA_CEN", "Kampala Central (NECOC HQ)", 0.3136, 32.5811, NodeType.RESPONSE_STATION, "Kampala", 0),
        ("MULAGO", "Mulago National Referral Hospital", 0.3382, 32.5768, NodeType.HOSPITAL, "Kampala", 1500),
        ("BWAISE", "Bwaise Flood Zone (Kawempe)", 0.3547, 32.5612, NodeType.INCIDENT_ZONE, "Kampala", 0),
        ("NAKAWA", "Nakawa Response Station", 0.3264, 32.6164, NodeType.RESPONSE_STATION, "Kampala", 0),
        ("MAKINDYE", "Makindye Emergency Shelter", 0.2804, 32.5855, NodeType.SHELTER, "Kampala", 600),
        ("RUBAGA", "Rubaga Hospital & Hub", 0.3029, 32.5528, NodeType.HOSPITAL, "Kampala", 450),
        ("NAMANVE", "Namanve National Relief Depot", 0.3489, 32.6956, NodeType.SUPPLY_DEPOT, "Wakiso", 50000),
        ("WAKISO", "Wakiso District Hub", 0.3987, 32.4784, NodeType.TOWN, "Wakiso", 200),
        ("ENTEBBE", "Entebbe Grade B Hospital & Airfield", 0.0512, 32.4637, NodeType.HOSPITAL, "Wakiso", 400),
        ("MUKONO", "Mukono Emergency Station", 0.3533, 32.7553, NodeType.RESPONSE_STATION, "Mukono", 300),
        # Eastern Corridor (Busoga, Bugisu, Teso, Bukedi)
        ("JINJA", "Jinja Regional Referral Hospital", 0.4244, 33.2041, NodeType.HOSPITAL, "Jinja", 600),
        ("IGANGA", "Iganga District Town", 0.6092, 33.4686, NodeType.TOWN, "Iganga", 200),
        ("TORORO", "Tororo Border Logistics Hub", 0.6928, 34.1811, NodeType.SUPPLY_DEPOT, "Tororo", 15000),
        ("MBALE", "Mbale Regional Referral Hospital", 1.0821, 34.1750, NodeType.HOSPITAL, "Mbale", 550),
        ("BUDUDA", "Bududa Landslide Zone (Mt. Elgon)", 1.0124, 34.3315, NodeType.INCIDENT_ZONE, "Bududa", 0),
        ("SOROTI", "Soroti Emergency Response Hub", 1.7146, 33.6111, NodeType.RESPONSE_STATION, "Soroti", 400),
        # Northern Corridor (Lango, Acholi, West Nile, Bunyoro)
        ("LUWERO", "Luwero Town & Shelter", 0.8492, 32.4731, NodeType.SHELTER, "Luwero", 450),
        ("MASINDI", "Masindi Junction", 1.6744, 31.7150, NodeType.TOWN, "Masindi", 250),
        ("LIRA", "Lira Regional Referral Hospital", 2.2499, 32.8998, NodeType.HOSPITAL, "Lira", 500),
        ("GULU", "Gulu Regional Referral & Depot", 2.7724, 32.2881, NodeType.SUPPLY_DEPOT, "Gulu", 20000),
        ("ARUA", "Arua Regional Referral Hospital", 3.0201, 30.9111, NodeType.HOSPITAL, "Arua", 500),
        # Western & Southwestern Corridor (Bunyoro, Tooro, Rwenzori, Ankole, Kigezi)
        ("HOIMA", "Hoima Regional Referral Hospital", 1.4331, 31.3524, NodeType.HOSPITAL, "Hoima", 400),
        ("MITYANA", "Mityana Highway Town", 0.4175, 32.0228, NodeType.TOWN, "Mityana", 200),
        ("FORT_PORTAL", "Fort Portal Regional Referral", 0.6710, 30.2750, NodeType.HOSPITAL, "Kabarole", 450),
        ("KASESE", "Kasese Flood Corridor (Nyamwamba)", 0.1833, 30.0833, NodeType.INCIDENT_ZONE, "Kasese", 0),
        ("MASAKA", "Masaka Regional Referral Hospital", -0.3338, 31.7341, NodeType.HOSPITAL, "Masaka", 500),
        ("MBARARA", "Mbarara Regional Referral & Depot", -0.6072, 30.6545, NodeType.SUPPLY_DEPOT, "Mbarara", 25000),
        ("KABALE", "Kabale Highland Shelter & Hospital", -1.2486, 29.9899, NodeType.SHELTER, "Kabale", 400),
    ]

    for nid, name, lat, lon, ntype, dist, cap in raw_nodes:
        net.add_node(LocationNode(nid, name, lat, lon, ntype, dist, cap))

    # (u, v, road_class, speed_kmh, congestion, flood_risk, winding_factor)
    raw_edges: List[Tuple[str, str, RoadClass, float, float, float, float]] = [
        # Greater Kampala urban arterials & expressway
        ("KLA_CEN", "MULAGO", RoadClass.ARTERIAL, 50.0, 1.35, 0.15, 1.18),
        ("KLA_CEN", "NAKAWA", RoadClass.ARTERIAL, 55.0, 1.30, 0.10, 1.15),
        ("KLA_CEN", "MAKINDYE", RoadClass.ARTERIAL, 50.0, 1.25, 0.15, 1.18),
        ("KLA_CEN", "RUBAGA", RoadClass.ARTERIAL, 50.0, 1.25, 0.10, 1.16),
        ("MULAGO", "BWAISE", RoadClass.COLLECTOR, 40.0, 1.45, 0.72, 1.20),
        ("RUBAGA", "BWAISE", RoadClass.COLLECTOR, 45.0, 1.30, 0.55, 1.20),
        ("BWAISE", "WAKISO", RoadClass.ARTERIAL, 55.0, 1.20, 0.35, 1.18),
        ("RUBAGA", "WAKISO", RoadClass.ARTERIAL, 55.0, 1.15, 0.10, 1.18),
        ("NAKAWA", "NAMANVE", RoadClass.HIGHWAY, 80.0, 1.25, 0.25, 1.15),
        ("MULAGO", "NAMANVE", RoadClass.ARTERIAL, 60.0, 1.20, 0.20, 1.18),
        ("NAMANVE", "MUKONO", RoadClass.HIGHWAY, 85.0, 1.15, 0.12, 1.15),
        ("MAKINDYE", "ENTEBBE", RoadClass.HIGHWAY, 95.0, 1.10, 0.08, 1.14),
        ("RUBAGA", "ENTEBBE", RoadClass.ARTERIAL, 65.0, 1.20, 0.12, 1.18),
        # Eastern Corridor
        ("MUKONO", "JINJA", RoadClass.HIGHWAY, 90.0, 1.15, 0.18, 1.16),
        ("JINJA", "IGANGA", RoadClass.HIGHWAY, 90.0, 1.10, 0.12, 1.15),
        ("IGANGA", "TORORO", RoadClass.HIGHWAY, 85.0, 1.10, 0.15, 1.16),
        ("IGANGA", "MBALE", RoadClass.ARTERIAL, 75.0, 1.15, 0.35, 1.20),  # Tirinyi swamp corridor
        ("TORORO", "MBALE", RoadClass.HIGHWAY, 85.0, 1.08, 0.15, 1.16),
        ("MBALE", "BUDUDA", RoadClass.FEEDER, 35.0, 1.25, 0.78, 1.35),   # Steep Mt. Elgon landslide road
        ("MBALE", "SOROTI", RoadClass.HIGHWAY, 85.0, 1.08, 0.22, 1.16),
        # Northern Corridor
        ("BWAISE", "LUWERO", RoadClass.HIGHWAY, 85.0, 1.15, 0.20, 1.15),
        ("WAKISO", "LUWERO", RoadClass.ARTERIAL, 70.0, 1.10, 0.12, 1.18),
        ("LUWERO", "MASINDI", RoadClass.HIGHWAY, 90.0, 1.05, 0.10, 1.16),
        ("LUWERO", "LIRA", RoadClass.HIGHWAY, 85.0, 1.08, 0.18, 1.18),
        ("SOROTI", "LIRA", RoadClass.ARTERIAL, 75.0, 1.08, 0.20, 1.18),
        ("MASINDI", "GULU", RoadClass.HIGHWAY, 95.0, 1.05, 0.12, 1.16),
        ("LIRA", "GULU", RoadClass.HIGHWAY, 85.0, 1.08, 0.15, 1.16),
        ("GULU", "ARUA", RoadClass.HIGHWAY, 85.0, 1.08, 0.22, 1.20),
        ("MASINDI", "HOIMA", RoadClass.ARTERIAL, 75.0, 1.08, 0.12, 1.18),
        # Western & Southwestern Corridor
        ("WAKISO", "MITYANA", RoadClass.HIGHWAY, 85.0, 1.12, 0.12, 1.15),
        ("MITYANA", "HOIMA", RoadClass.ARTERIAL, 75.0, 1.10, 0.15, 1.18),
        ("MITYANA", "FORT_PORTAL", RoadClass.HIGHWAY, 90.0, 1.08, 0.15, 1.18),
        ("HOIMA", "FORT_PORTAL", RoadClass.ARTERIAL, 75.0, 1.10, 0.18, 1.22),
        ("FORT_PORTAL", "KASESE", RoadClass.ARTERIAL, 70.0, 1.15, 0.68, 1.22),  # Nyamwamba flood corridor
        ("MAKINDYE", "MASAKA", RoadClass.HIGHWAY, 90.0, 1.18, 0.28, 1.16),      # Lwera swamp section
        ("ENTEBBE", "MASAKA", RoadClass.COLLECTOR, 60.0, 1.10, 0.20, 1.25),
        ("MASAKA", "MBARARA", RoadClass.HIGHWAY, 95.0, 1.08, 0.10, 1.15),
        ("MBARARA", "KASESE", RoadClass.HIGHWAY, 85.0, 1.10, 0.25, 1.18),
        ("MBARARA", "KABALE", RoadClass.HIGHWAY, 80.0, 1.10, 0.22, 1.22),
        ("KASESE", "KABALE", RoadClass.COLLECTOR, 55.0, 1.15, 0.30, 1.30),
    ]

    for u, v, rclass, speed, cong, flood, wind in raw_edges:
        nu, nv = net.nodes[u], net.nodes[v]
        dist_km = max(1.0, haversine_km(nu.lat, nu.lon, nv.lat, nv.lon) * wind)
        net.add_edge(
            RoadEdge(
                source=u,
                target=v,
                distance_km=round(dist_km, 2),
                speed_limit_kmh=speed,
                road_class=rclass,
                is_open=True,
                congestion_factor=cong,
                flood_risk=flood,
                variance_factor=0.12 + 0.25 * flood,
            ),
            bidirectional=True,
        )

    return net


def build_uganda_crisis_scenario() -> Tuple[
    DynamicRoadNetwork, List[Incident], List[ResponseUnit], List[SupplyItem]
]:
    """
    Create a realistic synthetic multi-hazard Ugandan disaster scenario for
    end-to-end demonstration and validation of all EROS modules.
    """
    net = build_uganda_national_network()

    incidents = [
        Incident(
            incident_id="INC-001",
            node_id="BWAISE",
            incident_type=IncidentType.FLOOD,
            severity=9.2,
            affected_population=1800,
            vulnerability_index=0.90,
            report_time_min=5.0,
            confidence=0.95,
            required_units={UnitType.RESCUE_BOAT: 2, UnitType.AMBULANCE: 2, UnitType.MEDICAL_TEAM: 1},
            supply_demand_kg=650.0,
        ),
        Incident(
            incident_id="INC-002",
            node_id="BUDUDA",
            incident_type=IncidentType.LANDSLIDE,
            severity=9.5,
            affected_population=650,
            vulnerability_index=0.88,
            report_time_min=10.0,
            confidence=0.80,
            required_units={UnitType.MEDICAL_TEAM: 1, UnitType.AMBULANCE: 1},
            supply_demand_kg=500.0,
        ),
        Incident(
            incident_id="INC-003",
            node_id="KASESE",
            incident_type=IncidentType.FLOOD,
            severity=8.6,
            affected_population=1200,
            vulnerability_index=0.82,
            report_time_min=12.0,
            confidence=0.90,
            required_units={UnitType.RESCUE_BOAT: 1, UnitType.AMBULANCE: 1},
            supply_demand_kg=550.0,
        ),
        Incident(
            incident_id="INC-004",
            node_id="JINJA",
            incident_type=IncidentType.ROAD_ACCIDENT,
            severity=7.4,
            affected_population=35,
            vulnerability_index=0.45,
            report_time_min=2.0,
            confidence=0.95,
            required_units={UnitType.AMBULANCE: 2, UnitType.FIRE_ENGINE: 1},
            supply_demand_kg=120.0,
        ),
        Incident(
            incident_id="INC-005",
            node_id="NAKAWA",
            incident_type=IncidentType.FIRE,
            severity=8.0,
            affected_population=140,
            vulnerability_index=0.60,
            report_time_min=8.0,
            confidence=0.92,
            required_units={UnitType.FIRE_ENGINE: 2, UnitType.AMBULANCE: 1},
            supply_demand_kg=100.0,
        ),
        # Incomplete / low-confidence rural outbreak report (tests uncertainty imputation!)
        Incident(
            incident_id="INC-006",
            node_id="SOROTI",
            incident_type=IncidentType.DISEASE_OUTBREAK,
            severity=None,
            affected_population=None,
            vulnerability_index=0.78,
            report_time_min=0.0,
            confidence=0.45,
            required_units={UnitType.MEDICAL_TEAM: 1, UnitType.SUPPLY_TRUCK: 1},
            supply_demand_kg=400.0,
        ),
        Incident(
            incident_id="INC-007",
            node_id="LUWERO",
            incident_type=IncidentType.ROAD_ACCIDENT,
            severity=5.5,
            affected_population=12,
            vulnerability_index=0.40,
            report_time_min=1.0,
            confidence=0.95,
            required_units={UnitType.AMBULANCE: 1},
            supply_demand_kg=50.0,
        ),
    ]

    units = [
        ResponseUnit("AMB-KLA-01", UnitType.AMBULANCE, "MULAGO", "MULAGO", 250.0, 1.15),
        ResponseUnit("AMB-KLA-02", UnitType.AMBULANCE, "RUBAGA", "RUBAGA", 250.0, 1.15),
        ResponseUnit("AMB-KLA-03", UnitType.AMBULANCE, "KLA_CEN", "KLA_CEN", 250.0, 1.15),
        ResponseUnit("AMB-ENT-01", UnitType.AMBULANCE, "ENTEBBE", "ENTEBBE", 250.0, 1.15),
        ResponseUnit("AMB-JNJ-01", UnitType.AMBULANCE, "JINJA", "JINJA", 250.0, 1.10),
        ResponseUnit("AMB-MBL-01", UnitType.AMBULANCE, "MBALE", "MBALE", 250.0, 1.10),
        ResponseUnit("AMB-FPT-01", UnitType.AMBULANCE, "FORT_PORTAL", "FORT_PORTAL", 250.0, 1.10),
        ResponseUnit("FIR-KLA-01", UnitType.FIRE_ENGINE, "NAKAWA", "NAKAWA", 400.0, 1.05),
        ResponseUnit("FIR-KLA-02", UnitType.FIRE_ENGINE, "KLA_CEN", "KLA_CEN", 400.0, 1.05),
        ResponseUnit("FIR-MKN-01", UnitType.FIRE_ENGINE, "MUKONO", "MUKONO", 400.0, 1.05),
        ResponseUnit("BOT-KLA-01", UnitType.RESCUE_BOAT, "NAMANVE", "NAMANVE", 600.0, 0.95),
        ResponseUnit("BOT-ENT-01", UnitType.RESCUE_BOAT, "ENTEBBE", "ENTEBBE", 600.0, 0.95),
        ResponseUnit("BOT-MBR-01", UnitType.RESCUE_BOAT, "MBARARA", "MBARARA", 600.0, 0.95),
        ResponseUnit("MED-MUL-01", UnitType.MEDICAL_TEAM, "MULAGO", "MULAGO", 350.0, 1.05),
        ResponseUnit("MED-MBL-01", UnitType.MEDICAL_TEAM, "MBALE", "MBALE", 350.0, 1.05),
        ResponseUnit("MED-SRT-01", UnitType.MEDICAL_TEAM, "SOROTI", "SOROTI", 350.0, 1.05),
        ResponseUnit("TRK-NAM-01", UnitType.SUPPLY_TRUCK, "NAMANVE", "NAMANVE", 1000.0, 0.90),
        ResponseUnit("TRK-TOR-01", UnitType.SUPPLY_TRUCK, "TORORO", "TORORO", 1000.0, 0.90),
    ]

    supply_catalog = [
        SupplyItem("SUP-01", "Trauma & Surgical Field Kit", 85, 190),
        SupplyItem("SUP-02", "Cholera & Waterborne ORS Pack", 60, 155),
        SupplyItem("SUP-03", "Portable Water Purification Unit", 140, 290),
        SupplyItem("SUP-04", "Emergency Obstetric & Maternal Kit", 55, 145),
        SupplyItem("SUP-05", "Solar Satellite Radio & Repeater", 35, 110),
        SupplyItem("SUP-06", "High-Energy Therapeutic Food (Plumpy'Nut)", 180, 260),
        SupplyItem("SUP-07", "Family Emergency Shelter Tarpaulins (x20)", 210, 275),
        SupplyItem("SUP-08", "Mosquito Nets & Malaria Rapid Tests", 75, 150),
        SupplyItem("SUP-09", "Portable Generator & Floodlights", 240, 250),
        SupplyItem("SUP-10", "Hydraulic Rescue & Extrication Tools", 160, 285),
        SupplyItem("SUP-11", "Cold-Chain Vaccine Carrier Box", 45, 130),
        SupplyItem("SUP-12", "Blankets & Hygiene Kits (x50)", 190, 210),
    ]

    return net, incidents, units, supply_catalog


def generate_synthetic_uganda_network(
    num_nodes: int,
    seed: int = 42,
    shortcut_ratio: float = 0.08,
) -> DynamicRoadNetwork:
    """
    Generate a reproducible, connected, sparse synthetic road network spanning
    Uganda's geographic extent (lat in [-1.4, 3.8], lon in [29.6, 34.8]).

    Structure:
        - Jittered 2D planar lattice of `num_nodes` vertices with horizontal,
          vertical, and occasional diagonal local roads (average degree ~4.2).
        - Plus `shortcut_ratio * num_nodes` longer-range national highway links
          modeling Uganda's expressways and trunk corridors.
        - Edge distances are Haversine * winding_factor (1.12..1.28), guaranteeing
          admissibility of the Haversine A* heuristic.

    Time Complexity: O(num_nodes)
    Space Complexity: O(num_nodes)
    """
    if num_nodes < 4:
        raise ValueError("num_nodes must be >= 4")

    rng = random.Random(seed)
    net = DynamicRoadNetwork()

    cols = max(2, int(math.ceil(math.sqrt(num_nodes))))
    rows = int(math.ceil(num_nodes / cols))

    lat_min, lat_max = -1.4, 3.8
    lon_min, lon_max = 29.6, 34.8
    d_lat = (lat_max - lat_min) / max(1, rows - 1)
    d_lon = (lon_max - lon_min) / max(1, cols - 1)

    grid_ids: List[List[str | None]] = [[None] * cols for _ in range(rows)]
    node_list: List[str] = []

    idx = 0
    for r in range(rows):
        for c in range(cols):
            if idx >= num_nodes:
                break
            nid = f"UG_{idx:05d}"
            jitter_lat = rng.uniform(-0.28, 0.28) * d_lat
            jitter_lon = rng.uniform(-0.28, 0.28) * d_lon
            lat = max(lat_min, min(lat_max, lat_min + r * d_lat + jitter_lat))
            lon = max(lon_min, min(lon_max, lon_min + c * d_lon + jitter_lon))

            roll = rng.random()
            if roll < 0.05:
                ntype = NodeType.HOSPITAL
                cap = rng.randint(150, 800)
            elif roll < 0.10:
                ntype = NodeType.RESPONSE_STATION
                cap = 0
            elif roll < 0.14:
                ntype = NodeType.SUPPLY_DEPOT
                cap = rng.randint(5000, 30000)
            elif roll < 0.20:
                ntype = NodeType.SHELTER
                cap = rng.randint(200, 1000)
            else:
                ntype = NodeType.INTERSECTION
                cap = 0

            net.add_node(LocationNode(nid, f"Location-{idx}", round(lat, 5), round(lon, 5), ntype, "Uganda", cap))
            grid_ids[r][c] = nid
            node_list.append(nid)
            idx += 1

    def _connect(u: str, v: str, rclass: RoadClass, speed: float) -> None:
        if u == v or net.get_edge(u, v) is not None:
            return
        nu, nv = net.nodes[u], net.nodes[v]
        wind = rng.uniform(1.12, 1.28)
        dist_km = max(0.5, haversine_km(nu.lat, nu.lon, nv.lat, nv.lon) * wind)
        flood_risk = round(rng.betavariate(1.2, 5.0), 3)  # Most roads low-risk, some high flood corridors
        cong = round(1.0 + rng.uniform(0.0, 0.45), 3)
        net.add_edge(
            RoadEdge(
                source=u,
                target=v,
                distance_km=round(dist_km, 3),
                speed_limit_kmh=speed,
                road_class=rclass,
                is_open=True,
                congestion_factor=cong,
                flood_risk=flood_risk,
                variance_factor=round(0.10 + 0.25 * flood_risk, 3),
            ),
            bidirectional=True,
        )

    # Planar lattice links
    for r in range(rows):
        for c in range(cols):
            u = grid_ids[r][c]
            if u is None:
                continue
            if c + 1 < cols and grid_ids[r][c + 1] is not None:
                _connect(u, grid_ids[r][c + 1], RoadClass.ARTERIAL, rng.choice([55.0, 65.0, 75.0]))
            if r + 1 < rows and grid_ids[r + 1][c] is not None:
                _connect(u, grid_ids[r + 1][c], RoadClass.ARTERIAL, rng.choice([55.0, 65.0, 75.0]))
            # Occasional diagonal collector link
            if r + 1 < rows and c + 1 < cols and grid_ids[r + 1][c + 1] is not None and rng.random() < 0.20:
                _connect(u, grid_ids[r + 1][c + 1], RoadClass.COLLECTOR, rng.choice([45.0, 50.0]))

    # Highway trunk shortcuts (small-world regional corridors)
    num_shortcuts = max(2, int(num_nodes * shortcut_ratio))
    for _ in range(num_shortcuts):
        r1 = rng.randrange(rows)
        c1 = rng.randrange(cols)
        dr = rng.randint(-4, 4)
        dc = rng.randint(-4, 4)
        r2 = max(0, min(rows - 1, r1 + dr))
        c2 = max(0, min(cols - 1, c1 + dc))
        u, v = grid_ids[r1][c1], grid_ids[r2][c2]
        if u is not None and v is not None and u != v:
            _connect(u, v, RoadClass.HIGHWAY, rng.choice([85.0, 95.0, 100.0]))

    return net


def generate_synthetic_incidents_and_units(
    network: DynamicRoadNetwork,
    num_incidents: int,
    num_units: int,
    seed: int = 42,
) -> Tuple[List[Incident], List[ResponseUnit]]:
    """Generate synthetic emergency incidents and a balanced response fleet on `network`."""
    rng = random.Random(seed)
    node_ids = list(network.nodes.keys())
    inc_types = list(IncidentType)
    unit_types = [UnitType.AMBULANCE, UnitType.FIRE_ENGINE, UnitType.RESCUE_BOAT, UnitType.MEDICAL_TEAM]

    incidents: List[Incident] = []
    for i in range(num_incidents):
        itype = rng.choice(inc_types)
        incomplete = rng.random() < 0.15
        sev = None if incomplete else round(rng.uniform(2.5, 10.0), 2)
        pop = None if incomplete else int(10 ** rng.uniform(0.7, 3.2))
        conf = round(rng.uniform(0.35, 0.65), 2) if incomplete else round(rng.uniform(0.80, 1.0), 2)
        req_type = rng.choice(unit_types)
        req_qty = rng.randint(1, 2)
        incidents.append(
            Incident(
                incident_id=f"SIM-INC-{i+1:04d}",
                node_id=rng.choice(node_ids),
                incident_type=itype,
                severity=sev,
                affected_population=pop,
                vulnerability_index=round(rng.uniform(0.15, 0.95), 2),
                report_time_min=round(rng.uniform(0.0, 90.0), 2),
                confidence=conf,
                required_units={req_type: req_qty},
                supply_demand_kg=round(rng.uniform(50.0, 600.0), 1),
            )
        )

    units: List[ResponseUnit] = []
    for j in range(num_units):
        utype = unit_types[j % len(unit_types)]
        home = rng.choice(node_ids)
        units.append(
            ResponseUnit(
                unit_id=f"SIM-UNIT-{j+1:04d}",
                unit_type=utype,
                home_node_id=home,
                current_node_id=home,
                capacity_kg=400.0,
                speed_multiplier=1.1 if utype == UnitType.AMBULANCE else 1.0,
            )
        )

    return incidents, units


def export_scenario_json(output_dir: Path) -> Path:
    """Export the synthetic Uganda national network and crisis scenario to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    net, incidents, units, supplies = build_uganda_crisis_scenario()

    payload = {
        "metadata": {
            "dataset_type": "SYNTHETIC_OPERATIONAL_MODEL",
            "region": "Uganda (National Corridors + Greater Kampala)",
            "description": (
                "Synthetic emergency transport network anchored to real WGS84 "
                "coordinates of Ugandan hubs, referral hospitals, depots, and "
                "known flood/landslide corridors."
            ),
            "num_nodes": net.num_nodes,
            "num_directed_edges": net.num_edges,
            "num_incidents": len(incidents),
            "num_response_units": len(units),
        },
        "nodes": [asdict(n) for n in net.nodes.values()],
        "edges": [
            asdict(e)
            for nbrs in net.adj.values()
            for e in nbrs.values()
        ],
        "incidents": [
            {
                **asdict(inc),
                "required_units": {k.value: v for k, v in inc.required_units.items()},
            }
            for inc in incidents
        ],
        "response_units": [asdict(u) for u in units],
        "supply_catalog": [asdict(s) for s in supplies],
    }

    out_path = output_dir / "uganda_emergency_scenario.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path
