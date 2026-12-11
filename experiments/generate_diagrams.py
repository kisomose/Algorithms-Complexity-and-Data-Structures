"""
Generates crisp, publication-quality diagrams for the EROS Project Report:
    1. figures/fig1_eros_architecture.png       — Modular Multi-Paradigm Architecture
    2. figures/fig2_uganda_network_map.png      — Uganda Emergency Network & Flood Reroute Map
    3. figures/fig3_algorithm_flowchart.png     — EROS Dispatch & Dynamic Rerouting Flowchart
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

from eros.datasets import build_uganda_national_network
from eros.models import NodeType
from eros.routing import astar_shortest_path

FIGURES_DIR = ROOT / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
BLUE = "#2B5B84"
TEAL = "#008080"
LIGHT_TEAL = "#E6F4F4"
LIGHT_BLUE = "#EBF2F8"
LIGHT_AMBER = "#FFF6E0"
AMBER = "#C9721B"
CORAL = "#C94A4A"
LIGHT_CORAL = "#FDECEC"
PURPLE = "#6A3D9A"
LIGHT_PURPLE = "#F3ECFA"
SLATE = "#4A5568"
LIGHT_GRAY = "#F7FAFC"


def _box(ax, x, y, w, h, title, body, fc, ec, title_color=None, fontsize=8.3, pad=0.006):
    """Draw a cleanly padded rounded box with non-overlapping title and body."""
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=1.5, zorder=3,
    )
    ax.add_patch(rect)
    tc = title_color or ec
    n_title_lines = title.count("\n") + 1
    title_top = y + h - 0.008
    ax.text(
        x + w / 2, title_top, title,
        ha="center", va="top",
        fontsize=fontsize + 0.5, fontweight="bold", color=tc,
        linespacing=1.15, zorder=4,
    )
    if body:
        title_height = 0.025 * n_title_lines + 0.008
        body_center_y = y + (h - title_height) / 2.0
        ax.text(
            x + w / 2, body_center_y, body,
            ha="center", va="center",
            fontsize=fontsize - 0.4, color="#222222",
            linespacing=1.28, zorder=4,
        )


def _arrow(ax, x1, y1, x2, y2, color=SLATE, style="-|>", rad=0.0, lw=1.6):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style,
        mutation_scale=13,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=5,
    )
    ax.add_patch(arr)


def generate_architecture_diagram() -> None:
    fig, ax = plt.subplots(figsize=(14.0, 8.8), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title banner (generous top margin)
    ax.text(0.5, 0.985, "EROS: Modular Multi-Paradigm System Architecture for Uganda",
            ha="center", va="top", fontsize=14.8, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.948, "Emergency Response Optimization System — Data Structures, Algorithmic Engines & Parallel Execution",
            ha="center", va="top", fontsize=9.8, color=SLATE)

    # Layer 1: Inputs & Live Event Ingestion
    _box(ax, 0.03, 0.795, 0.29, 0.115, "1A. Live Incident & Sensor Feeds",
         "999/NECOC Calls, Red Cross Reports\nWeather/Flood Alerts, Road Closures\n(Handles Incomplete/Noisy Reports)",
         LIGHT_CORAL, CORAL, fontsize=8.3)
    _box(ax, 0.355, 0.795, 0.29, 0.115, "1B. Uncertainty & Imputation Layer",
         "Bayesian Prior Shrinkage (Severity/Pop)\nLog-Normal Stochastic Travel-Time Model\nConfidence Scoring & Validation",
         LIGHT_AMBER, AMBER, fontsize=8.3)
    _box(ax, 0.68, 0.795, 0.29, 0.115, "1C. Fleet & Relief Inventory State",
         "Ambulances, Fire Engines, Rescue Boats\nMedical Teams, Supply Trucks\nHospital/Shelter Capacities & Kits",
         LIGHT_BLUE, BLUE, fontsize=8.3)

    # Layer 2 container
    layer2 = FancyBboxPatch((0.025, 0.56), 0.95, 0.19,
                            boxstyle="round,pad=0.008,rounding_size=0.018",
                            facecolor=LIGHT_GRAY, edgecolor=NAVY, linewidth=1.4, linestyle="--", zorder=1)
    ax.add_patch(layer2)
    ax.text(0.5, 0.733, "LAYER 2: Thread-Safe Versioned Data Structures & Spatial Index (Copy-on-Write Snapshots)",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color=NAVY, zorder=2)

    _box(ax, 0.042, 0.578, 0.212, 0.125, "Dynamic Road Graph",
         "Adjacency + Reverse Lists\nO(|V|+|E|) Space\nO(1) Edge Weight/Closure",
         "white", NAVY, fontsize=8.0)
    _box(ax, 0.276, 0.578, 0.212, 0.125, "2D Spatial KD-Tree",
         "Divide & Conquer Index\nBuild: Θ(n log n)\nk-NN Query: O(log n) avg",
         "white", TEAL, fontsize=8.0)
    _box(ax, 0.510, 0.578, 0.212, 0.125, "Connectivity & Bridges",
         "Disjoint Set Union O(α(V))\nTarjan Bridges Θ(|V|+|E|)\nIsolation & Resilience Check",
         "white", BLUE, fontsize=8.0)
    _box(ax, 0.744, 0.578, 0.214, 0.125, "Incident Priority Queue",
         "Versioned Binary Max-Heap\nO(log |I|) Push/Pop/Update\nAnti-Starvation Aging",
         "white", CORAL, fontsize=8.0)

    # Layer 3 container
    layer3 = FancyBboxPatch((0.025, 0.268), 0.95, 0.245,
                            boxstyle="round,pad=0.008,rounding_size=0.018",
                            facecolor="#F4F8FB", edgecolor=TEAL, linewidth=1.4, zorder=1)
    ax.add_patch(layer3)
    ax.text(0.5, 0.496, "LAYER 3: Hybrid Multi-Paradigm Algorithmic Optimization Engines",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color=TEAL, zorder=2)

    _box(ax, 0.042, 0.285, 0.212, 0.182, "Shortest-Path &\nDynamic Rerouting",
         "• A* (Haversine Admissible)\n• Dijkstra (Baseline/All-Dest)\n• Inverted Edge→Route Index\n• Localized Prefix Repair A*",
         LIGHT_TEAL, TEAL, fontsize=7.9)
    _box(ax, 0.276, 0.285, 0.212, 0.182, "Prioritization &\nResource Allocation",
         "• Multi-Criteria Triage Score\n• Constrained Greedy Dispatch\n• 0/1 Knapsack DP Θ(mW)\n• Greedy 1/2-Approx Fallback",
         LIGHT_BLUE, BLUE, fontsize=7.9)
    _box(ax, 0.510, 0.285, 0.212, 0.182, "NP-Hard Multi-Stop\nSupply Planning",
         "• Held-Karp DP Θ(k²2^k) k≤13\n• Branch-and-Bound Pruning\n• NN + 2-Opt Heuristic O(k²)\n• Complexity-Aware Selector",
         LIGHT_PURPLE, PURPLE, fontsize=7.9)
    _box(ax, 0.744, 0.285, 0.214, 0.182, "Probabilistic &\nRandomized Engine",
         "• Monte Carlo Reliability\n  (Mean, P95, CVaR-95, SLA)\n• Risk-Aware Flood Routing\n• Randomized Multi-Start 2-Opt",
         LIGHT_AMBER, AMBER, fontsize=7.9)

    # Layer 4: Parallel & Distributed Execution Layer
    _box(ax, 0.03, 0.132, 0.94, 0.092, "LAYER 4: Parallel & Concurrent Execution Engine",
         "ThreadPoolExecutor (Concurrent Incident Intake & Scoring)   |   ProcessPoolExecutor (Prewarmed Multi-Core Route Batch Engine, GIL-Free)   |   Versioned RLock Snapshots",
         LIGHT_BLUE, NAVY, fontsize=8.3)

    # Layer 5: Operational Stakeholders / Outputs
    _box(ax, 0.03, 0.018, 0.212, 0.075, "OPM NECOC Dashboard",
         "National Triage & Isolation Alerts", LIGHT_GRAY, SLATE, fontsize=7.9)
    _box(ax, 0.273, 0.018, 0.212, 0.075, "EMS & Fire Dispatch",
         "Turn-by-Turn Dynamic Routes", LIGHT_GRAY, SLATE, fontsize=7.9)
    _box(ax, 0.516, 0.018, 0.212, 0.075, "Uganda Red Cross / Depots",
         "Optimal Supply Loads & Tours", LIGHT_GRAY, SLATE, fontsize=7.9)
    _box(ax, 0.758, 0.018, 0.212, 0.075, "Audit & Telemetry Log",
         "Fairness, ETA & Reliability KPIs", LIGHT_GRAY, SLATE, fontsize=7.9)

    # Arrows
    _arrow(ax, 0.326, 0.852, 0.349, 0.852, AMBER)
    _arrow(ax, 0.175, 0.789, 0.175, 0.758, CORAL)
    _arrow(ax, 0.500, 0.789, 0.500, 0.758, AMBER)
    _arrow(ax, 0.825, 0.789, 0.825, 0.758, BLUE)

    for cx in [0.148, 0.382, 0.616, 0.851]:
        _arrow(ax, cx, 0.552, cx, 0.521, NAVY)
        _arrow(ax, cx, 0.260, cx, 0.231, TEAL)
        _arrow(ax, cx, 0.125, cx, 0.099, SLATE)

    fig.savefig(FIGURES_DIR / "fig1_eros_architecture.png", bbox_inches="tight")
    plt.close(fig)


def generate_uganda_network_map() -> None:
    net = build_uganda_national_network()
    bridges = set(net.find_critical_bridges())

    r_nom = astar_shortest_path(net, "NAMANVE", "KASESE")
    net_closed = net.snapshot()
    net_closed.set_road_closure("FORT_PORTAL", "KASESE", closed=True)
    r_detour = astar_shortest_path(net_closed, "NAMANVE", "KASESE")

    nom_edges = {(min(r_nom.path[i], r_nom.path[i + 1]), max(r_nom.path[i], r_nom.path[i + 1])) for i in range(len(r_nom.path) - 1)}
    detour_edges = {(min(r_detour.path[i], r_detour.path[i + 1]), max(r_detour.path[i], r_detour.path[i + 1])) for i in range(len(r_detour.path) - 1)}

    fig, ax = plt.subplots(figsize=(10.8, 8.8), dpi=220)
    ax.set_facecolor("#F6F9FC")

    drawn = set()
    for u, nbrs in net.adj.items():
        for v, edge in nbrs.items():
            key = (min(u, v), max(u, v))
            if key in drawn:
                continue
            drawn.add(key)
            nu, nv = net.nodes[u], net.nodes[v]
            xs, ys = [nu.lon, nv.lon], [nu.lat, nv.lat]

            if key in bridges:
                ax.plot(xs, ys, color=PURPLE, lw=3.0, linestyle="--", zorder=3)
            elif key in nom_edges and key not in detour_edges:
                ax.plot(xs, ys, color=CORAL, lw=3.2, alpha=0.9, zorder=4)
            elif key in detour_edges and key not in nom_edges:
                ax.plot(xs, ys, color=TEAL, lw=3.2, alpha=0.9, zorder=4)
            elif edge.flood_risk >= 0.45:
                ax.plot(xs, ys, color=AMBER, lw=2.3, alpha=0.85, zorder=2)
            else:
                ax.plot(xs, ys, color="#9AA5B1", lw=1.4, alpha=0.75, zorder=1)

    fp, ks = net.nodes["FORT_PORTAL"], net.nodes["KASESE"]
    ax.scatter([(fp.lon + ks.lon) / 2], [(fp.lat + ks.lat) / 2], marker="X", s=165, color="red", edgecolor="white", linewidth=1.2, zorder=8)

    style_map = {
        NodeType.HOSPITAL: ("s", "#1D6FA5", 90, "Hospital"),
        NodeType.SUPPLY_DEPOT: ("D", "#2E7D32", 105, "Relief Supply Depot"),
        NodeType.RESPONSE_STATION: ("^", NAVY, 95, "Response Station"),
        NodeType.SHELTER: ("P", "#7B1FA2", 95, "Emergency Shelter"),
        NodeType.INCIDENT_ZONE: ("*", CORAL, 195, "High-Risk Hazard Zone"),
        NodeType.TOWN: ("o", "#5C6B73", 65, "District Town / Hub"),
    }

    plotted_types = set()
    for node in net.nodes.values():
        mk, col, sz, lbl = style_map.get(node.node_type, ("o", SLATE, 60, "Node"))
        label = lbl if node.node_type not in plotted_types else None
        plotted_types.add(node.node_type)
        ax.scatter([node.lon], [node.lat], marker=mk, c=col, s=sz, edgecolor="white", linewidth=0.9, zorder=6, label=label)

    # Clean non-overlapping label positions around Kampala cluster
    offsets = {
        "KLA_CEN": (-0.08, -0.15),
        "MULAGO": (0.04, 0.13),
        "BWAISE": (-0.02, 0.23),
        "NAKAWA": (0.14, -0.09),
        "MAKINDYE": (0.12, -0.19),
        "RUBAGA": (-0.42, -0.04),
        "NAMANVE": (0.07, 0.14),
        "WAKISO": (-0.44, 0.11),
        "MUKONO": (0.10, -0.05),
        "ENTEBBE": (0.08, -0.09),
        "MITYANA": (-0.32, 0.08),
        "BUDUDA": (0.07, -0.09),
        "MBALE": (-0.23, 0.08),
        "KASESE": (-0.25, -0.12),
    }
    for nid, node in net.nodes.items():
        dx, dy = offsets.get(nid, (0.06, 0.06))
        short_lbl = nid.replace("_", " ")
        is_key = node.node_type in (NodeType.INCIDENT_ZONE, NodeType.SUPPLY_DEPOT)
        if nid in ("BWAISE", "WAKISO", "MULAGO", "RUBAGA", "MAKINDYE"):
            ax.annotate(
                short_lbl,
                xy=(node.lon, node.lat),
                xytext=(node.lon + dx, node.lat + dy),
                fontsize=7.4,
                fontweight="bold" if is_key else "normal",
                color="#1A202C",
                arrowprops=dict(arrowstyle="-", color="#A0AEC0", lw=0.7),
                zorder=7,
            )
        else:
            ax.text(
                node.lon + dx, node.lat + dy, short_lbl,
                fontsize=7.7, fontweight="bold" if is_key else "normal",
                color="#1A202C", zorder=7,
            )

    line_handles = [
        Line2D([0], [0], color=CORAL, lw=3.0, label=f"Nominal A* Route: Namanve→Kasese ({r_nom.total_time_min:.0f}m)"),
        Line2D([0], [0], color=TEAL, lw=3.0, label=f"Flood-Rerouted A* Detour ({r_detour.total_time_min:.0f}m)"),
        Line2D([0], [0], color=PURPLE, lw=2.6, linestyle="--", label="Tarjan Critical Bridge (Single Point of Failure)"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="red", markersize=10, label="Simulated Flood Closure (Fort Portal–Kasese)"),
    ]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + line_handles, loc="lower right", fontsize=8.0, framealpha=0.95, edgecolor="#CBD5E0")

    ax.set_title("Synthetic Uganda Emergency Transport Network (28 Hubs, 80 Directed Links)\nShowing Tarjan Critical Bridges & Dynamic Flood Rerouting", fontsize=12.5, fontweight="bold", color=NAVY, pad=12)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_xlim(29.55, 34.85)
    ax.set_ylim(-1.55, 3.35)
    ax.grid(True, linestyle=":", alpha=0.45)

    fig.savefig(FIGURES_DIR / "fig2_uganda_network_map.png", bbox_inches="tight")
    plt.close(fig)


def generate_algorithm_flowchart() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 8.2), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.98, "EROS Operational Algorithm Flowchart: Triage, Dynamic Rerouting & Adaptive Planning",
            ha="center", va="top", fontsize=13.2, fontweight="bold", color=NAVY)

    # Column Headers
    ax.text(0.24, 0.93, "A. Concurrent Incident Intake & Allocation", ha="center", va="center",
            fontsize=10.6, fontweight="bold", color=CORAL)
    ax.text(0.76, 0.93, "B. Dynamic Disruption & Reliability Loop", ha="center", va="center",
            fontsize=10.6, fontweight="bold", color=TEAL)

    # Left Column Boxes (taller h=0.095..0.115 with clear vertical gaps)
    left_boxes = [
        (0.805, 0.088, "1. Incident Report Arrives",
         "ThreadPool validates location, type & timestamp", LIGHT_CORAL, CORAL),
        (0.665, 0.098, "2. Complete Report? (Confidence Check)",
         "If severity/pop missing: Bayesian Shrinkage\ntoward Uganda incident-type prior", LIGHT_AMBER, AMBER),
        (0.525, 0.098, "3. Multi-Criteria Priority Max-Heap",
         "Score = 45% Sev + 25% log(Pop) + 20% Vuln\n+ 10% Anti-Starvation Aging  [O(log |I|)]", LIGHT_BLUE, BLUE),
        (0.382, 0.100, "4. Spatial Pre-Filter & A* Dispatch",
         "KD-Tree / Haversine top-K candidate units\nA* verifies road ETA; assigns nearest available", LIGHT_TEAL, TEAL),
        (0.240, 0.098, "5. Constrained Supply Truck Loading",
         "0/1 Knapsack DP Θ(mW) maximizes life-saving\nutility within payload capacity W (kg)", LIGHT_PURPLE, PURPLE),
        (0.065, 0.130, "6. Adaptive Multi-Stop Supply Planner",
         "Build k×k Dijkstra cost matrix:\n• k ≤ 13 stops → Exact Held-Karp DP Θ(k²2^k)\n• k > 13 stops → NN + 2-Opt / Multi-Start O(k²)", LIGHT_BLUE, NAVY),
    ]
    for y, h, title, body, fc, ec in left_boxes:
        _box(ax, 0.05, y, 0.38, h, title, body, fc, ec, fontsize=8.0, pad=0.005)

    for i in range(len(left_boxes) - 1):
        y_top_prev = left_boxes[i][0]
        y_next_top = left_boxes[i + 1][0] + left_boxes[i + 1][1]
        _arrow(ax, 0.24, y_top_prev - 0.006, 0.24, y_next_top + 0.006, NAVY)

    # Right Column Boxes
    right_boxes = [
        (0.805, 0.088, "1. Flood / Road Closure Event",
         "Lock network → O(1) edge closure/congestion\nIncrement graph version & publish snapshot", LIGHT_CORAL, CORAL),
        (0.665, 0.098, "2. Connectivity & Isolation Check",
         "DSU / BFS identifies isolated communities;\nTarjan Bridges flags fragile corridors", LIGHT_BLUE, BLUE),
        (0.525, 0.098, "3. Inverted Edge→Route Lookup",
         "Retrieve ONLY k_aff impacted active routes\nin O(|ΔE| + k_aff) — skip unaffected vehicles", LIGHT_TEAL, TEAL),
        (0.382, 0.100, "4. Localized Prefix-Repair A*",
         "Keep valid prefix up to disruption breakpoint;\nrun A* to target (fallback to full A* if dead-end)", LIGHT_TEAL, TEAL),
        (0.240, 0.098, "5. Monte Carlo Storm Reliability Check",
         "Simulate 1,000 log-normal + flood-surge trials;\nif On-Time < SLA, switch to Risk-Aware A*", LIGHT_AMBER, AMBER),
        (0.065, 0.130, "6. Parallel Batch Push to Field Units",
         "ProcessPoolExecutor executes high-volume\nroute waves in parallel (prewarmed workers);\npush updated ETAs to EOCs & ambulances", LIGHT_BLUE, NAVY),
    ]
    for y, h, title, body, fc, ec in right_boxes:
        _box(ax, 0.57, y, 0.38, h, title, body, fc, ec, fontsize=8.0, pad=0.005)

    for i in range(len(right_boxes) - 1):
        y_top_prev = right_boxes[i][0]
        y_next_top = right_boxes[i + 1][0] + right_boxes[i + 1][1]
        _arrow(ax, 0.76, y_top_prev - 0.006, 0.76, y_next_top + 0.006, TEAL)

    # Cross-link arrow from Step A4 (Dispatch) to Step B3 (Inverted Edge->Route Index)
    _arrow(ax, 0.436, 0.44, 0.564, 0.565, SLATE, rad=-0.12)
    ax.text(0.495, 0.545, "Active\nRoutes", ha="center", va="bottom",
            fontsize=8.0, color=SLATE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))

    fig.savefig(FIGURES_DIR / "fig3_algorithm_flowchart.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    generate_architecture_diagram()
    generate_uganda_network_map()
    generate_algorithm_flowchart()
    print(f"Regenerated 3 crisp diagrams in {FIGURES_DIR}")
