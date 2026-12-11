# Designing an Intelligent Disaster Response and Emergency Resource Allocation System for Uganda: The Emergency Response Optimization System (EROS)

**Course:** CSC8202 — Algorithms, Complexity and Data Structures  
**Institution:** Uganda Christian University — Department of Computing & Technology, Faculty of Engineering, Design and Technology  
**Assessment:** Project-Based Examination (Advent 2026 Semester)  
**Source Repository:** https://github.com/kisomose/Algorithms-Complexity-and-Data-Structures  
**Deliverables:** Modular Python Prototype (`eros/`), Synthetic Uganda Datasets (`data/`), Automated Verification Suite (`tests/`), Experimental Evaluation Suite (`experiments/`, `results/`, `figures/`), and Technical Project Report

---

## Executive Summary

Uganda faces recurring, multi-hazard emergencies—including urban flash floods in Kampala's low-lying drainage basins (Bwaise, Kawempe, Natete), riverine floods in Kasese's Nyamwamba corridor, fatal landslides on the slopes of Mount Elgon (Bududa), severe highway road traffic crashes along the Kampala–Jinja and Masaka corridors, urban fires, and periodic viral or waterborne disease outbreaks. Coordinating emergency response under these conditions requires rapid, transparent, and resilient algorithmic decision-making over dynamic transport infrastructure with scarce resources and incomplete field intelligence.

This report presents the complete design, implementation, theoretical complexity analysis, empirical evaluation, and critical reflection of the **Emergency Response Optimization System (EROS)**. EROS integrates six complementary algorithmic pillars inside a modular Python architecture:
1. **Sparse Dynamic Graph & Spatial Data Structures:** Adjacency and reverse-adjacency lists ($\Theta(|V|+|E|)$ space), Disjoint Set Union ($O(\alpha(|V|))$ connectivity), Tarjan's Bridge-Finding ($\Theta(|V|+|E|)$ fragility detection), a Divide-and-Conquer 2D KD-Tree ($\Theta(n \log n)$ build, $O(\log n)$ average query), and a Versioned Binary Max-Heap with anti-starvation aging.
2. **Shortest-Path & Incremental Dynamic Rerouting:** A* search with an admissible Haversine travel-time heuristic paired with an inverted edge-to-route index and localized prefix-preserving repair—achieving **31.6%–44.9% fewer node expansions** than Dijkstra and **15.21× faster rerouting** under 1% road closures (**3.87×** at 5% closures) with only **1.18%–2.08%** route-cost overhead.
3. **Multi-Criteria Triage & Constrained Allocation:** A Bayesian-imputed, aging-aware priority queue coupled with greedy nearest-available dispatch and exact **0/1 Knapsack Dynamic Programming** ($\Theta(mW)$) for relief truck payload optimization—delivering nearly **double the high-severity incident coverage** of an unprioritized FIFO baseline under severe fleet overload ($43.6\%$ vs. $23.6\%$ at $|I|=120$) and up to **+27.2% greater cumulative life-safety priority value**.
4. **Complexity-Aware NP-Hard Multi-Stop Supply Planning:** Automatic transition between exact **Held–Karp Bitmask DP** ($\Theta(k^2 2^k)$, $k \le 13$ stops) and polynomial **Nearest-Neighbor + 2-Opt / Randomized Multi-Start 2-Opt** ($O(k^2)$ per pass, $k > 13$)—maintaining sub-millisecond to millisecond latency up to $k=35$ stops with **0.00%–2.22%** optimality gap against exact optima.
5. **Probabilistic Uncertainty & Reliability Engineering:** Monte Carlo log-normal and flash-flood surge simulation ($1{,}000$ trials) paired with Risk-Aware A*—improving Kampala–Kasese storm on-time reliability from **37.3% to 49.9%** while cutting flash-flood washout failure probability nearly in half (**29.6% down to 15.3%**).
6. **Concurrent & Parallel Processing:** Thread-safe Copy-on-Write network snapshots, `ThreadPoolExecutor` concurrent intake, and prewarmed `ProcessPoolExecutor` batch routing—achieving **1.61× speedup (80.5% efficiency)** at $P=2$ workers while empirically exposing IPC/coherence contention at higher worker counts as predicted by Gunther's Universal Scalability Law.

---

# MILESTONE ONE: Problem Analysis and Algorithmic System Architecture (20 Marks)

## 1.1 Problem Analysis (10 Marks)

### 1.1.1 Problem Definition: Inputs, Outputs, Constraints, and Key Stakeholders

Emergency response coordination in Uganda is a real-time, safety-critical optimization problem operating over a geographically distributed, time-varying transport network. Formally, EROS models the national and metropolitan emergency landscape as a dynamic directed weighted graph $G_t = (V, E_t, w_t)$ at time $t$, coupled with a stream of emergency incidents $I_t$, a fleet of heterogeneous response units $R_t$, and discrete relief supply inventories $S_t$.

| Dimension | Specification in the Ugandan Context |
| :--- | :--- |
| **Inputs** | • **Transport Network ($V, E_t$):** Intersections, district towns, national/regional referral hospitals (e.g., Mulago, Jinja, Mbale, Mbarara, Gulu, Fort Portal), response stations, shelters, and supply depots (e.g., Namanve, Tororo, Mbarara) with WGS84 coordinates, road classes, speed limits, dynamic congestion multipliers, flood-risk indices, and live closure status.<br>• **Incident Stream ($I_t$):** Timestamped emergency reports (flood, landslide, road accident, fire, disease outbreak, medical emergency) specifying node location, severity $[1,10]$, affected population, community vulnerability index $[0,1]$, required unit types/quantities, supply demand (kg), and report confidence $[0,1]$ (fields may be missing/incomplete).<br>• **Resource & Inventory State ($R_t, S_t$):** Fleet locations, unit types (ambulance, fire engine, rescue boat, medical team, supply truck), availability windows, payload capacities (kg), speed multipliers, and discrete relief kits (weight kg, life-saving utility score). |
| **Outputs** | • **Dynamic Emergency Routes:** Optimal or risk-adjusted turn-by-turn paths, travel distances (km), and ETA distributions (nominal, mean, P95, CVaR-95, on-time probability).<br>• **Prioritized Triage Queue & Unit Dispatch Decisions:** Ranked incident queue with transparent multi-criteria scores, assigned unit-to-incident mappings, first-arrival ETAs, and explicit unmet-demand alerts.<br>• **Multi-Stop Relief Plans & Load Manifests:** Exact or near-optimal depot-to-multi-site supply delivery tours and optimal vehicle payload manifests.<br>• **Network Resilience Alerts:** Isolated community clusters (connected components) and single-point-of-failure corridors (critical bridges). |
| **Operational Constraints** | • **Hard Physical Constraints:** Road closures ($w_t(e) = \infty$), vehicle payload limits ($\sum w_i x_i \le W$), unit-type compatibility (e.g., rescue boats required for inundated zones), single-assignment exclusivity per unit until service completion.<br>• **Temporal & SLA Constraints:** Sub-second route recomputation during active emergencies; golden-hour trauma arrival targets.<br>• **Fairness & Ethics Constraints:** High-severity emergencies must receive immediate priority without permanently starving lower-severity or rural incidents.<br>• **Information Constraints:** Missing severity/population data from distressed callers and stochastic weather-induced travel-time volatility. |
| **Key Stakeholders** | • **Office of the Prime Minister (OPM) — NECOC:** National coordination, multi-agency dispatch, isolation monitoring.<br>• **Ministry of Health (MoH) & National EMS:** Ambulance dispatch, Mulago/regional hospital bed routing, outbreak logistics.<br>• **Uganda Red Cross Society & Humanitarian NGOs:** Relief depot loading (Namanve, regional hubs), shelter management, multi-stop supply convoys.<br>• **Uganda Police Fire & Rescue Services:** Rapid urban fire and road-crash extrication response.<br>• **Uganda National Roads Authority (UNRA) & KCCA:** Live road closure, bridge washout, and urban flood feeds.<br>• **District Emergency Operations Centres (DEOCs) & Citizens:** Callers and vulnerable communities in urban informal settlements (e.g., Bwaise) and rural hazard zones (e.g., Bududa, Kasese). |

### 1.1.2 Principal Algorithmic Challenges

1. **Dynamic Shortest-Path Computation & Real-Time Rerouting:** Static shortest paths rapidly become invalid when heavy rain inundates Kampala arterials or washes out a bridge in Kasese. Recomputing every active emergency route from scratch upon every edge update wastes CPU cycles; EROS must detect only impacted routes and repair them within milliseconds.
2. **Network Connectivity & Structural Vulnerability Detection:** During regional flooding, losing a single arterial link (e.g., the Mbale–Bududa mountain road or Gulu–Arua highway) can completely sever access to a district. Identifying isolated subgraphs and pre-existing single-point-of-failure "bridges" is vital for prepositioning assets.
3. **Multi-Criteria Incident Prioritization Under Incomplete Information:** Incidents arrive concurrently with heterogeneous severities, population scales, vulnerabilities, and missing fields. A naive severity-only queue starves moderate incidents indefinitely, whereas a First-In-First-Out (FIFO) queue dispatches scarce ambulances to minor fender-benders while mass-casualty floods wait.
4. **Constrained Resource Allocation & Supply Loading:** Matching limited heterogeneous units across simultaneous incidents and packing discrete life-saving medical/relief kits into fixed-capacity trucks requires solving coupled combinatorial optimization problems under tight time budgets.
5. **Multi-Stop Emergency Supply Routing:** Relief convoys leaving Namanve or regional depots must visit $k$ affected locations and return to base in minimum total time—a variant of the Travelling Salesperson / Vehicle Routing Problem (TSP/VRP) over asymmetric, dynamically changing road costs.
6. **Stochastic Uncertainty & Concurrency at Scale:** Deterministic shortest routes frequently traverse flood-prone shortcuts with high variance and washout risk. Meanwhile, a major disaster generates simultaneous surges of distress calls and route updates that must be processed concurrently without data races.

### 1.1.3 Computational Bottlenecks in Classical Approaches

Classical textbook algorithms exhibit severe computational bottlenecks when applied naively to national-scale dynamic disaster response:

* **Dijkstra's Algorithm (Uninformed Expansion):** While Dijkstra computes exact single-source shortest paths in $O((|V|+|E|)\log|V|)$ with a binary heap [1], [2], it expands vertices radially in all directions regardless of the destination's geographic bearing. For point-to-point emergency routing across thousands of intersections, roughly half the graph is explored unnecessarily, inflating latency during dispatch bursts.
* **Floyd–Warshall Algorithm (All-Pairs Shortest Paths):** Floyd–Warshall requires $\Theta(|V|^3)$ time and $\Theta(|V|^2)$ memory [1]. Even at $|V|=250$, it consumes over $1{,}000\text{ ms}$ in Python (Section 4.2); at a realistic Ugandan district road network of $|V|=10{,}000$, it demands $\sim 10^{12}$ operations and gigabytes of matrix storage—and *every single road closure invalidates the entire distance matrix*, making it completely unsuitable for dynamic emergency networks.
* **Exhaustive Search (Brute-Force Enumeration):** Checking all $(k-1)!$ permutations for a multi-stop supply tour or all $2^m$ subsets for supply loading exhibits factorial or exponential explosion. At $k=15$ stops, $(15-1)! = 8.7 \times 10^{10}$ tours would take hours or days, far exceeding emergency response windows.
* **Classical Exact Mathematical Optimization (MILP/ILP Solvers):** Formulating joint dynamic multi-vehicle routing, scheduling, and stochastic allocation as a monolithic Mixed-Integer Linear Program yields worst-case exponential branch-and-cut runtimes without predictable real-time latency guarantees, and struggles when network parameters mutate every minute.

### 1.1.4 Computationally Difficult (NP-Hard) Components

Two core planning subproblems inside EROS are provably **NP-hard** [3]:

1. **Multi-Stop Emergency Supply Routing (Metric/Asymmetric TSP & Capacitated VRP):** Given a depot $v_0$, a set of $k-1$ affected locations $S \subset V$, and shortest-path travel-time matrix $c(u, v)$, finding a minimum-cost tour visiting every stop in $S$ and returning to $v_0$ is the **Travelling Salesperson Problem (TSP)**, and extending it to fleet capacities and time windows yields the **Vehicle Routing Problem (VRP)** [4]. The decision version of TSP is NP-complete via a polynomial-time reduction from **Hamiltonian Cycle**: given an unweighted graph $H=(U, F)$, construct a complete weighted instance with $c(u, v) = 1$ if $(u,v) \in F$ and $c(u,v) = 2$ otherwise; $H$ has a Hamiltonian cycle if and only if there exists a tour of cost $\le |U|$. Consequently, unless $\text{P} = \text{NP}$, no polynomial-time algorithm can guarantee exact optimal tours for arbitrary $k$.
2. **Constrained Relief Supply Loading & Resource Allocation (0/1 Knapsack & Generalized Assignment Problem):** Selecting a subset of $m$ discrete relief kits with weights $w_i \in \mathbb{Z}^+$ and utilities $v_i \in \mathbb{Z}^+$ subject to vehicle payload $\sum w_i x_i \le W$ is the **0/1 Knapsack Problem**, which is weakly NP-hard (reducible from **Subset-Sum** / **Partition** [3]). While dynamic programming solves it in pseudo-polynomial time $\Theta(mW)$, runtime scales linearly with the numeric magnitude of $W$ (exponential in $\log W$, the bit-length of capacity). Similarly, globally optimal multi-incident, multi-unit assignment with heterogeneous travel-time costs and resource budgets generalizes the **Generalized Assignment Problem (GAP)**, which is strongly NP-hard and even APX-hard to approximate beyond constant factors.

### 1.1.5 Justification for a Multi-Paradigm Hybrid Architecture

No single algorithmic paradigm can simultaneously deliver sub-millisecond spatial lookups, exact shortest paths, dynamic fault tolerance, provably optimal small-scale multi-stop plans, scalable large-scale routing, and stochastic robustness:

* **Greedy methods** (Dijkstra, Priority Dispatch, Nearest-Neighbor, 1/2-Approx Knapsack) excel when optimal substructure and the greedy-choice property hold (or when ultra-fast feasible baselines are needed), but can produce suboptimal multi-stop tours or suboptimal discrete truck loads.
* **Divide-and-Conquer** (2D KD-Tree spatial indexing and parallel query batch partitioning) reduces $O(|V|)$ spatial facility scans to $O(\log|V|)$ average queries and splits high-volume request waves across CPU cores.
* **Dynamic Programming** (Held–Karp Bitmask DP, 0/1 Knapsack DP) exploits overlapping subproblems to compute *provably exact* solutions for NP-hard problems whenever problem parameters ($k \le 13$ stops, $W \le 2{,}000\text{ kg}$) lie in the tractable regime.
* **Backtracking with Branch-and-Bound** provides an alternative exact paradigm with $O(k)$ space complexity (avoiding Held–Karp's $\Theta(k 2^k)$ memory footprint) and anytime interruptibility via time limits.
* **Local Search & Randomized Metaheuristics** (2-Opt, Randomized Multi-Start GRASP 2-Opt) seamlessly take over beyond the exact tractability boundary ($k > 13$), finding solutions within $0\text{–}2.2\%$ of optimality in milliseconds.
* **Probabilistic & Monte Carlo Techniques** quantify tail risk (P95, CVaR-95, washout probability) and handle missing field data where deterministic algorithms fail silently.

Integrating these paradigms behind clean modular interfaces enables EROS to match the computational complexity of each subproblem to the operational latency budget of live disaster management.

---

## 1.2 System Architecture and Design (10 Marks)

Figure 1 illustrates the five-layer modular architecture of EROS, Figure 2 shows the synthetic 28-hub Uganda national emergency transport network with Tarjan bridges and dynamic flood rerouting, and Figure 3 depicts the operational control flow connecting incident intake, dynamic road disruption loops, and adaptive planning.

![Figure 1: EROS Modular Multi-Paradigm System Architecture](../figures/fig1_eros_architecture.png)
*Figure 1: Modular five-layer architecture of the Emergency Response Optimization System (EROS) for Uganda.*

![Figure 2: Synthetic Uganda Emergency Transport Network Map](../figures/fig2_uganda_network_map.png)
*Figure 2: Geographic layout of the 28-hub synthetic Uganda network showing hospital, depot, station, shelter, and hazard nodes, Tarjan single-point-of-failure bridges (Mbale–Bududa and Gulu–Arua), and dynamic A* rerouting after a simulated Fort Portal–Kasese flood closure.*

![Figure 3: EROS Operational Algorithm Flowchart](../figures/fig3_algorithm_flowchart.png)
*Figure 3: End-to-end algorithmic flowchart detailing (A) concurrent incident triage, Bayesian imputation, allocation, and adaptive multi-stop planning, and (B) dynamic flood disruption handling, localized prefix repair, and Monte Carlo reliability verification.*

### 1.2.1 Data Model and Core Data Structures

1. **Dynamic Road Network (`DynamicRoadNetwork` in `eros/graph.py`):** Represented as nested hash-based adjacency lists `adj[u][v] -> RoadEdge` paired with a reverse adjacency list `rev_adj[v][u] -> RoadEdge` and vertex table `nodes[id] -> LocationNode`. Because real road networks are nearly planar and sparse ($|E| \approx 3\text{–}5|V|$), adjacency lists require $\Theta(|V|+|E|)$ memory (versus $\Theta(|V|^2)$ for an adjacency matrix) while supporting $O(1)$ expected edge lookup, closure toggling, and congestion updates. A monotonic `version` counter supports safe copy-on-write snapshotting.
2. **2D Spatial KD-Tree (`SpatialKDTree` in `eros/spatial.py`):** A balanced binary space-partitioning tree over WGS84 `(lat, lon)` coordinates built via dual pre-sorted divide-and-conquer in $\Theta(n \log n)$ time and $\Theta(n)$ space. Accelerates $k$-nearest hospital, shelter, and depot lookups to $O(\log n)$ average time using an admissible Haversine hyperplane lower bound.
3. **Disjoint Set Union (`DisjointSetUnion` in `eros/graph.py`):** Union-Find with iterative path compression and union by rank, supporting $O(\alpha(|V|))$ amortized connectivity checks to detect severed districts immediately after floods.
4. **Incident Priority Queue (`IncidentPriorityQueue` in `eros/prioritization.py`):** A binary max-heap (implemented via negated keys in Python's `heapq`) augmented with version tokens for lazy deletion and automatic compaction when stale entries exceed $3|I|$. Supports $O(\log|I|)$ insertion, priority update, and highest-priority extraction, and $O(|I|)$ batch aging re-scoring.
5. **Inverted Edge-to-Route Index (`DynamicRouteManager` in `eros/routing.py`):** Maps each directed road link $(u, v)$ to the set of active route IDs traversing it (`Dict[Tuple[str, str], Set[str]]`). Enables $O(|\Delta E| + k_{\text{aff}})$ identification of impacted vehicles upon road closures instead of scanning all $M$ active routes.

### 1.2.2 Graph Algorithm Modules

* **Shortest-Path Engine (`eros/routing.py`):** Implements both **Dijkstra's Algorithm** (binary min-heap; used for baseline verification and single-source-to-all cost matrix generation) and **A* Search** with the admissible and consistent geographic lower-bound heuristic:
  $$h(u, t) = \frac{\text{Haversine\_km}(u, t)}{v_{\max}} \times 60 \text{ (minutes)}$$
  where $v_{\max}$ is the maximum open speed limit in the network. Because every physical road distance satisfies $d_{\text{road}}(u, v) \ge \text{Haversine\_km}(u, v)$ and congestion multipliers satisfy $\gamma_e \ge 1.0$, $h(u, t) \le d^*(u, t)$ (admissibility) and $h(u, t) \le w(u, v) + h(v, t)$ (consistency), guaranteeing exact optimal routes [5].
* **Connectivity & Critical Infrastructure Analysis (`eros/graph.py`):** Combines BFS/DSU connected-component detection with an iterative implementation of **Tarjan's Bridge-Finding Algorithm** [6] ($\Theta(|V|+|E|)$) to flag single-point-of-failure corridors (e.g., `MBALE–BUDUDA` and `GULU–ARUA`) without risking Python recursion-stack overflows on large networks.
* **Dynamic Route Recomputation (`DynamicRouteManager`):** When edges close or experience congestion spikes, EROS retrieves only affected routes via the inverted index and executes **Localized Prefix-Preserving Repair**: retaining the valid initial prefix up to the node immediately preceding the disrupted edge and invoking A* from that breakpoint to the destination (falling back to global A* from the origin if the breakpoint becomes a dead end).

### 1.2.3 Incident Prioritization and Resource Allocation Module

Every incident $i \in I$ receives a transparent, auditable multi-criteria priority score $P(i, t) \in [0, 120]$:
$$P(i, t) = 100 \times \left[ 0.45 \frac{\hat{s}_i}{10} + 0.25 \min\!\left(1, \frac{\log_{10}(1 + \hat{p}_i)}{4}\right) + 0.20 \, \nu_i + 0.10 \min\!\left(2, \frac{t - t_{0,i}}{H_{\text{age}}}\right) \right]$$
where $\hat{s}_i$ is confidence-adjusted severity, $\hat{p}_i$ is confidence-adjusted affected population (logarithmically compressed so high-density Kampala incidents do not perpetually starve rural emergencies), $\nu_i \in [0, 1]$ is community vulnerability, and $(t - t_{0,i}) / H_{\text{age}}$ ($H_{\text{age}} = 120\text{ min}$) is an **anti-starvation aging term** guaranteeing eventual dispatch to moderate incidents.

For unit dispatch, `ResourceAllocator` pops the highest-priority incident from `IncidentPriorityQueue`, pre-filters available units of each required type via geographic Haversine lower-bound sorting, evaluates true road-network ETAs via A* on top candidates, and assigns the fastest reachable units while recording any unmet shortfalls. For relief trucks carrying discrete supply kits, `solve_supply_knapsack_dp` computes the exact maximum-utility load within truck capacity $W$ (kg).

### 1.2.4 Multi-Stop Planning Module

`plan_multi_stop_route` first builds the $k \times k$ shortest-path travel-time matrix among the depot and $k-1$ target sites using $k$ single-source Dijkstra passes in $O(k(|V|+|E|)\log|V|)$ time. It then applies a complexity-aware selector:
* If $k \le 13$: invokes **Exact Held–Karp Bitmask DP** ($\Theta(k^2 2^k)$) for guaranteed globally optimal tours in under $\sim 100\text{ ms}$.
* If $k > 13$: invokes **Nearest-Neighbor + 2-Opt Local Search** ($O(k^2)$ per pass) or **Randomized Multi-Start 2-Opt** (GRASP RCL restarts + 2-Opt) to compute high-quality tours within milliseconds.
* **Branch-and-Bound Backtracking** with warm-start upper bounds and admissible outgoing-edge lower-bound pruning is also provided for memory-constrained exact solving ($O(k)$ space).

### 1.2.5 Uncertainty Handling and Parallel Processing Design

* **Incomplete Field Reports:** When callers omit severity or affected population (or report with low confidence $c_i \in [0, 1]$), EROS applies Bayesian shrinkage toward historical Ugandan incident-type priors $(\mu_{s,\text{type}}, \mu_{p,\text{type}})$: $\hat{s}_i = c_i s_i + (1 - c_i)\mu_{s,\text{type}}$.
* **Stochastic Travel-Time Reliability (`eros/uncertainty.py`):** Models each road link's storm-time latency as a mean-centered right-skewed log-normal random variable plus Bernoulli flood-surge delays and flash-flood washout probability ($0.18 \times \text{flood\_risk}$). Over $S=1{,}000$ Monte Carlo trials, EROS reports Mean ETA, P95, CVaR-95, On-Time Arrival Probability, and Washout Failure Rate, and enables switching to **Risk-Aware A*** using $w_{\text{risk}}(e) = w(e)(1 + \lambda \cdot \text{flood\_risk}_e)$.
* **Parallel & Distributed Architecture (`eros/parallel.py`):** Uses a `ThreadSafeNetworkManager` (`RLock` + lazy Copy-on-Write snapshots indexed by `network.version`) so writers never block concurrent readers. Incident validation and scoring run concurrently in a `ThreadPoolExecutor`, while CPU-bound route batches bypass Python's Global Interpreter Lock (GIL) using a prewarmed `ProcessPoolExecutor` initialized once per worker with a read-only graph snapshot. In a production distributed deployment, this maps naturally to stateless regional routing worker pods behind a message queue (e.g., RabbitMQ/Kafka) receiving delta edge-update broadcasts.

---

# MILESTONE TWO: Implementation of Core Algorithmic Components (30 Marks)

## 2.1 Prototype Architecture and Module Mapping

The working prototype of EROS is implemented in modular, type-annotated Python 3 (zero third-party graph-library shortcuts—all core data structures and graph/combinatorial algorithms are built from first principles) and verified by an 8-test automated `pytest` suite (`tests/test_eros.py`).

| Rubric Requirement | Implemented Module & Key Classes/Functions | Time Complexity | Space Complexity |
| :--- | :--- | :--- | :--- |
| **(i) Graph & Supporting Data Structures** | `eros/graph.py`: `DynamicRoadNetwork`, `DisjointSetUnion`, `find_critical_bridges`<br>`eros/spatial.py`: `SpatialKDTree` | Edge op: $O(1)$<br>DSU: $O(\alpha(V))$<br>Bridges: $\Theta(V+E)$<br>KD-Build: $\Theta(n\log n)$ | Graph: $\Theta(V+E)$<br>DSU: $\Theta(V)$<br>KD-Tree: $\Theta(n)$ |
| **(ii) Shortest-Path Engine** | `eros/routing.py`: `astar_shortest_path`, `dijkstra_shortest_path`, `dijkstra_single_source_all`, `floyd_warshall_all_pairs` | A*/Dijkstra: $O((V+E)\log V)$<br>FW: $\Theta(V^3)$ | A*/Dijkstra: $O(V+E)$<br>FW: $\Theta(V^2)$ |
| **(iii) Dynamic Route Updating** | `eros/routing.py`: `DynamicRouteManager.handle_disruptions_incremental`, `_localized_repair`, `handle_disruptions_full_recompute` | $O(|\Delta E| + k_{\text{aff}}(V+E)\log V)$ | $\Theta(M \cdot \bar{L} + V)$ |
| **(iv) Prioritization & Resource Allocation** | `eros/prioritization.py`: `compute_priority_score`, `IncidentPriorityQueue`, `ResourceAllocator`, `solve_supply_knapsack_dp`, `solve_supply_knapsack_greedy` | Heap op: $O(\log I)$<br>Knapsack DP: $\Theta(mW)$<br>Knapsack Gr: $O(m\log m)$ | Heap: $O(I)$<br>Knapsack DP: $\Theta(mW)$ |
| **(v) Difficult Planning (NP-Hard)** | `eros/planning.py`: `solve_tsp_held_karp`, `solve_tsp_branch_and_bound`, `solve_tsp_nearest_neighbor_2opt`, `plan_multi_stop_route` | Held–Karp: $\Theta(k^2 2^k)$<br>BnB: $O(k!)$ worst<br>NN+2-Opt: $O(k^2 \cdot p)$ | Held–Karp: $\Theta(k 2^k)$<br>BnB: $O(k)$<br>NN+2-Opt: $\Theta(k)$ |
| **(vi) Uncertainty & Concurrency** | `eros/uncertainty.py`: `evaluate_route_monte_carlo`, `compare_deterministic_vs_risk_aware_route`, `solve_tsp_randomized_multistart_2opt`<br>`eros/parallel.py`: `ThreadSafeNetworkManager`, `process_route_batch_parallel`, `ingest_incidents_concurrently` | MC: $O(S \cdot |path|)$<br>Parallel Batch: $O(\frac{Q}{P}(V+E)\log V + T_{\text{IPC}})$ | MC: $O(S)$<br>Parallel: $O(P(V+E))$ |

## 2.2 Core Algorithm Pseudocode

### Algorithm 1: Admissible Haversine A* Search (`eros/routing.py`)
```text
Algorithm AStarShortestPath(G = (V, E), s, t, weight_fn):
  g[s] <- 0; prev <- {}; closed <- {}
  H <- MinHeap([(h(s, t), 0, s)])          // h(u, t) = Haversine_km(u, t) / v_max * 60
  while H is not empty:
      (f_u, g_u, u) <- PopMin(H)
      if u in closed: continue
      closed <- closed U {u}
      if u == t:
          return ReconstructPath(prev, s, t, g_u)
      for each (v, edge) in G.adj[u]:
          if not edge.is_open or v in closed: continue
          w <- weight_fn(edge)
          if g_u + w < g.get(v, +inf):
              g[v] <- g_u + w
              prev[v] <- u
              Push(H, (g[v] + h(v, t), g[v], v))
  return Unreachable
```

### Algorithm 2: Incremental Localized Prefix-Repair Dynamic Rerouting (`eros/routing.py`)
```text
Algorithm DynamicIncrementalRepair(Manager, ClosedEdges, CongestedEdges):
  Disrupted <- {}
  for each (u, v) in ClosedEdges:
      G.set_road_closure(u, v, closed=True)
      Disrupted <- Disrupted U {(u, v), (v, u)}
  for each (u, v, factor) in CongestedEdges:
      G.update_congestion(u, v, factor)
      Disrupted <- Disrupted U {(u, v), (v, u)}
  Affected <- Union_{e in Disrupted} Manager.edge_to_routes[e]   // O(|DeltaE| + k_aff)
  for each rid in Affected:
      old <- Manager.active_routes[rid]
      UnindexRoute(Manager, rid)
      b <- first index i where (old.path[i], old.path[i+1]) in Disrupted
      if b > 0:
          suffix <- AStarShortestPath(G, old.path[b], old.target)
          if suffix.reachable:
              new_route <- Concatenate(old.path[0..b], suffix)
          else:
              new_route <- AStarShortestPath(G, old.source, old.target)
      else:
          new_route <- AStarShortestPath(G, old.source, old.target)
      Manager.active_routes[rid] <- new_route
      if new_route.reachable: IndexRoute(Manager, rid, new_route)
```

### Algorithm 3: Adaptive Multi-Stop Supply Routing with Held–Karp Bitmask DP (`eros/planning.py`)
```text
Algorithm PlanMultiStopRoute(G, depot, Targets, exact_threshold=13):
  Stops <- [depot] + Unique(Targets)
  k <- |Stops|
  C <- BuildCostMatrixViaDijkstra(G, Stops)            // O(k (|V|+|E|) log |V|)
  if k <= exact_threshold:
      // Exact Held-Karp Bitmask DP over subsets of {1..k-1}
      dp[mask][j] <- +inf for all masks, j in 0..k-2
      for i in 0..k-2: dp[1 << i][i] <- C[0][i+1]
      for mask in 1..(2^(k-1) - 1):
          for each last bit in mask:
              for each unset bit nxt not in mask:
                  cand <- dp[mask][last] + C[last+1][nxt+1]
                  if cand < dp[mask | (1 << nxt)][nxt]:
                      dp[mask | (1 << nxt)][nxt] <- cand
                      parent[mask | (1 << nxt)][nxt] <- last
      return BacktrackBestTour(dp, parent, C)
  else:
      return NearestNeighborPlus2Opt(Stops, C)         // O(k^2 * passes)
```

## 2.3 Efficiency, Code Quality, and Exact-vs-Heuristic Trade-Offs

* **Modularity & Defensive Engineering:** Domain models (`eros/models.py`) enforce strict post-initialization invariants (valid WGS84 bounds, non-negative distances, positive speed limits, $[0,1]$ risk/confidence probabilities, congestion $\ge 1.0$). Graph and routing routines raise explicit `KeyError`/`ValueError` exceptions on unknown nodes, negative weights, or infeasible capacities, and handle disconnected subgraphs gracefully by returning `reachable=False` with `math.inf` cost rather than crashing.
* **Complexity Annotations:** Every major class and algorithmic function includes explicit docstring annotations for best/average/worst-case time and space complexity.
* **Exact vs. Heuristic Trade-Offs Implemented:**
  1. *Multi-Stop Tours:* Held–Karp DP guarantees $0\%$ optimality gap up to $k=13$ stops (typical district-level supply missions), while NN+2-Opt and Randomized Multi-Start 2-Opt sacrifice at most $0\text{–}2.2\%$ tour duration to achieve $200\times+$ speedup and scale effortlessly to $k \ge 35$ stops.
  2. *Dynamic Rerouting:* Localized Prefix-Repair A* avoids re-searching intact route prefixes, yielding $1.4\times\text{–}15.2\times$ faster rerouting at a tiny $1.18\text{–}3.34\%$ suboptimality penalty when the optimal detour diverges earlier than the disruption point.
  3. *Constrained Supply Loading:* Exact 0/1 Knapsack DP guarantees optimal life-saving utility in $3\text{–}27\text{ ms}$ for $W=800\text{ kg}$, while the Greedy $1/2$-Approximation fallback runs in $<0.2\text{ ms}$ ($O(m\log m)$) whenever continuous or ultra-high-granularity weights make $\Theta(mW)$ impractical.

## 2.4 Running Instructions and Sample Inputs/Outputs

Full setup and CLI documentation are provided in `README.md`. The prototype executes via three commands from the project root:

```bash
# 1. Run end-to-end Uganda multi-hazard crisis demo (also exports data/uganda_emergency_scenario.json)
python main.py demo

# 2. Run automated pytest verification suite (8 test suites covering all modules)
pytest -v

# 3. Reproduce all Milestone 4 benchmarks and regenerate charts
python experiments/run_benchmarks.py
```

**Sample Verified Output from `python main.py demo` (Excerpt):**
```text
[1] Dynamic Road Network Loaded (Exported synthetic dataset -> data\uganda_emergency_scenario.json)
    Nodes: 28 | Directed Road Links: 80 | Connected Components (DSU): 1
    Critical Single-Point-of-Failure Road Bridges (Tarjan): [('ARUA', 'GULU'), ('BUDUDA', 'MBALE')]

[2] Divide-and-Conquer 2D KD-Tree: 3 Nearest Hospitals to Bwaise Flood Zone
    - Mulago National Referral Hospital (MULAGO): 2.52 km straight-line
    - Rubaga Hospital & Hub (RUBAGA): 5.84 km straight-line
    - Entebbe Grade B Hospital & Airfield (ENTEBBE): 35.45 km straight-line

[3] Shortest-Path Routing Engine: Namanve Relief Depot -> Kasese Flood Zone
    Dijkstra : time=324.48 min | dist=392.1 km | expanded=26 | path=NAMANVE -> ... -> FORT_PORTAL -> KASESE
    A* Search: time=324.48 min | dist=392.1 km | expanded=18 | path=NAMANVE -> ... -> FORT_PORTAL -> KASESE

[4] Dynamic Route Recomputation: Flash Flood Closes Fort Portal-Kasese & Mulago-Bwaise
    Active Routes: 4 | Affected: 3 | Rerouted OK: 3 | Time: 1.613 ms
    Updated R-KASESE: time=376.16 min | path=NAMANVE -> MULAGO -> KLA_CEN -> MAKINDYE -> ENTEBBE -> MASAKA -> MBARARA -> KASESE

[5] Incident Prioritization (with Incomplete Report Imputation) & Resource Allocation
    INC-001 (Bwaise Flood)    | Score= 81.33 | FirstETA=  5.7m | Assigned=[BOT-KLA-01, BOT-ENT-01, AMB-KLA-01, AMB-KLA-03, MED-MUL-01]
    INC-002 (Bududa Slide)    | Score= 78.28 | FirstETA= 50.1m | Assigned=[MED-MBL-01, AMB-MBL-01]
    INC-006 (Soroti Outbreak) | Score= 69.59 | FirstETA=  0.0m | Assigned=[MED-SRT-01, TRK-TOR-01]  <-- Imputed from incomplete report!

[6] Constrained Relief Supply Loading (Truck Payload = 750 kg)
    0/1 Knapsack DP (Exact) : utility=1525 | weight=750/750 kg
    Greedy Half-Approx      : utility=1455 | weight=655/750 kg

[8] Stochastic Monte Carlo Reliability: Kampala (MULAGO) -> Kasese (1,000 Trials)
    Deterministic A* : nominal=305.7m | mean=409.8m | P95=617.7m | On-Time=37.3% | WashoutFail=29.6%
    Risk-Aware A*    : nominal=314.9m | mean=391.9m | P95=574.5m | On-Time=49.9% | WashoutFail=15.3%
```

**Automated Test Verification (`pytest -v`):** All **8/8 tests passed in 3.49 seconds**, validating DSU/Tarjan connectivity, KD-Tree exact equivalence with brute-force $k$-NN, exact optimality identity across Dijkstra/A*/Floyd–Warshall, dynamic road closure rerouting, aging & Bayesian imputation, 0/1 Knapsack optimality against $2^5$ exhaustive enumeration, Held–Karp/Branch-and-Bound exact agreement, and sequential-vs-parallel result identity.

---

# MILESTONE THREE: Algorithm Complexity Analysis (20 Marks)

## 3.1 Asymptotic Time Complexity: Best, Average, and Worst Cases

Let $|V|$ denote network locations, $|E|$ directed road links (for sparse road graphs, $|E| = \Theta(|V|)$), $|I|$ active incidents, $|R|$ response units, $M$ active tracked routes, $k$ stops in a multi-stop mission, $m$ relief kit types, $W$ vehicle payload capacity (kg), and $S$ Monte Carlo trials.

| Algorithm / Data Structure | Best Case | Average Case | Worst Case | Mathematical Justification |
| :--- | :--- | :--- | :--- | :--- |
| **Dijkstra (Binary Heap)** | $\Omega(1)$ if $s=t$; $\Omega(\deg(s))$ if adjacent | $O((|V|+|E|)\log|V|)$ | $\Theta((|V|+|E|)\log|V|)$ | Each vertex settled once ($\le |V|$ pops of $O(\log|V|)$); each edge relaxes at most once ($\le |E|$ lazy pushes of $O(\log|E|) = O(\log|V|)$). |
| **A* Search (Haversine)** | $\Omega(|P|\log|V|)$ (tight heuristic) | $O(|V_{\text{exp}}|\log|V|)$, $|V_{\text{exp}}| \ll |V|$ | $O((|V|+|E|)\log|V|)$ | Admissible & consistent $h$ ensures each settled node is popped once; worst case occurs when $h=0$ or severe detours force exploring all reachable edges. |
| **Floyd–Warshall** | $\Omega(|V|^3)$ | $\Theta(|V|^3)$ | $\Theta(|V|^3)$ | Three fixed nested loops of length $|V|$ regardless of sparsity or edge weights. |
| **Tarjan Bridge-Finding** | $\Theta(|V|+|E|)$ | $\Theta(|V|+|E|)$ | $\Theta(|V|+|E|)$ | Single iterative DFS visits every vertex once and traverses each undirected edge twice. |
| **DSU (`find` / `union`)** | $\Omega(1)$ | $O(\alpha(|V|))$ amortized | $O(\log|V|)$ single op; $O(m\alpha(|V|))$ for $m$ ops | Tarjan's theorem for path compression + union by rank [7]; $\alpha(|V|) \le 4$ for all practical $|V|$. |
| **2D KD-Tree Build** | $\Theta(n\log n)$ | $\Theta(n\log n)$ | $\Theta(n\log n)$ | Dual pre-sorting ($O(n\log n)$) + balanced median partitioning satisfying $T(n)=2T(n/2)+\Theta(n)$ (proved in Section 3.4). |
| **2D KD-Tree $k$-NN Query** | $\Omega(\log n)$ | $O(k\log k + \log n)$ | $O(n\log k)$ | Average case prunes far subtrees via hyperplane bound; adversarial equidistant points on a circle force visiting all $n$ nodes. |
| **Dynamic Incremental Reroute** | $\Omega(|\Delta E|)$ ($k_{\text{aff}}=0$) | $O(|\Delta E| + k_{\text{aff}}|V_{\text{exp}}|\log|V|)$ | $O(|\Delta E| + M(|V|+|E|)\log|V|)$ | Inverted index skips all $M - k_{\text{aff}}$ unaffected routes; worst case occurs only if every active route uses a closed edge. |
| **Priority Queue Push/Pop** | $\Omega(1)$ (no sift needed) | $O(\log|I|)$ amortized | $O(\log|I|)$ amortized | Binary heap height is $\lfloor\log_2|I|\rfloor$; periodic $O(|I|)$ compaction after $2|I|$ lazy updates amortizes to $O(1)$ per update. |
| **0/1 Knapsack DP** | $\Theta(mW)$ | $\Theta(mW)$ | $\Theta(mW)$ | Bottom-up table fills $(m+1)(W+1)$ states with $O(1)$ transition each; backtracking takes $\Theta(m)$. |
| **0/1 Knapsack Greedy 1/2-Approx** | $\Theta(m\log m)$ | $\Theta(m\log m)$ | $\Theta(m\log m)$ | Dominated by sorting $m$ items by utility-to-weight density $v_i/w_i$, followed by $\Theta(m)$ linear scan. |
| **Held–Karp Bitmask DP** | $\Theta(k^2 2^k)$ | $\Theta(k^2 2^k)$ | $\Theta(k^2 2^k)$ | Evaluates all $2^{k-1}$ subsets and $O(k)$ endpoints with $O(k)$ transitions (derived in Section 3.4). |
| **Branch-and-Bound TSP** | $\Omega(k^2)$ (tight UB prunes immediately) | Sub-exponential on clustered metric graphs | $O(k!)$ | Admissible outgoing-edge lower bound fathoms branches; worst case with equal edge weights explores full permutation tree. |
| **NN + 2-Opt Heuristic** | $\Omega(k^2)$ (1 pass, local opt) | $O(p \cdot k^2)$ ($p \ll k$) | $O(p_{\max} \cdot k^2)$ | Nearest-Neighbor is $\Theta(k^2)$; each 2-Opt pass checks $\binom{k}{2} = \Theta(k^2)$ edge swaps, capped at $p_{\max}$. |
| **Monte Carlo Evaluator** | $\Theta(S \cdot |P|)$ | $\Theta(S \cdot |P|)$ | $\Theta(S \cdot |P| + S\log S)$ | $S$ independent path traversals of length $|P| = O(|V|)$, plus $O(S\log S)$ sort for P95/CVaR-95 quantiles. |

## 3.2 Space Complexity and Effect of Input Size

Total resident memory of EROS scales cleanly across its four primary input dimensions $(|V|, |E|, |I|, |R|)$:
$$S_{\text{EROS}} = \Theta(|V| + |E|) + \Theta(|I| + |R|) + \Theta(M \cdot \bar{L}) + S_{\text{planner}}$$
* **Graph Scaling ($|V|, |E|$):** On Uganda's sparse road network where average degree $\bar{d} \approx 4.2$ ($|E| \approx 4.2|V|$), adjacency lists grow strictly linearly in $|V|$ ($\Theta(|V|)$), consuming only **3.90 MB** at $|V|=2{,}500$ and **7.82 MB** at $|V|=5{,}000$. By contrast, a dense adjacency matrix scales quadratically ($\Theta(|V|^2)$), exploding to **48.22 MB** at $|V|=2{,}500$ and $\sim\mathbf{763\text{ MB}}$ at $|V|=5{,}000$.
* **Incident & Fleet Scaling ($|I|, |R|$):** Storing $|I|$ incidents in the versioned heap (with automatic $3|I|$ compaction) and $|R|$ units requires $\Theta(|I| + |R|)$ space—negligible (<5 MB even for 10,000 simultaneous incidents).
* **Planner Working Memory ($S_{\text{planner}}$):** Held–Karp DP is memory-bound by $\Theta(k \cdot 2^{k-1})$: at $k=13$, $12 \times 2^{12} = 49{,}152$ floats ($\sim 0.4\text{ MB}$); at $k=22$, $21 \times 2^{21} \approx 4.4 \times 10^7$ floats ($>1.4\text{ GB}$ in Python), rigorously justifying our $k=13$ exact-to-heuristic transition. Conversely, Branch-and-Bound and 2-Opt require only $\Theta(k)$ auxiliary space.
* **Parallel Snapshots:** Replicating the read-only graph across $P$ worker processes multiplies graph memory to $\Theta(P(|V|+|E|))$.

## 3.3 Comparison with Classical Algorithms and Alternative Representations

1. **Dijkstra vs. A* vs. Floyd–Warshall:** Dijkstra and A* share the same worst-case upper bound $O((|V|+|E|)\log|V|)$, yet A* strictly dominates in search space whenever an admissible geometric heuristic is available (expanding **31.6%–44.9% fewer vertices** empirically). However, in interpreted Python, evaluating trigonometric Haversine (`sin`, `cos`, `atan2`) increases A*'s per-node constant factor $c_{\text{A*}}$ relative to Dijkstra's simple float addition $c_{\text{D}}$, meaning wall-clock speedup manifests most clearly on larger networks ($|V| \ge 1{,}000$) or in compiled kernels. Floyd–Warshall's $\Theta(|V|^3)$ time and $\Theta(|V|^2)$ space make it strictly inferior for dynamic routing, useful only as a small-graph correctness oracle.
2. **Binary Heap vs. Fibonacci Heap:** A Fibonacci heap improves Dijkstra's theoretical worst-case bound to $O(|E| + |V|\log|V|)$ via $O(1)$ amortized `decrease-key` [1]. However, on sparse road graphs where $|E| = \Theta(|V|)$, both bounds simplify to $\Theta(|V|\log|V|)$, and a cache-friendly binary heap with lazy duplicate entries (Python's C-implemented `heapq`) outperforms pointer-heavy Fibonacci heaps in practice due to dramatically lower constant factors.
3. **Adjacency List vs. Adjacency Matrix:** Adjacency lists reduce memory from $\Theta(|V|^2)$ to $\Theta(|V|+|E|)$ and neighbor iteration from $\Theta(|V|)$ to $\Theta(\deg^+(u)) = O(1)$ on road graphs, cutting Dijkstra from $O(|V|^2)$ to $O(|V|\log|V|)$.
4. **Exact vs. Exhaustive vs. Heuristic Multi-Stop Routing:** Held–Karp reduces exhaustive search's $\Theta(k!)$ ($14! \approx 8.7 \times 10^{10}$) to $\Theta(k^2 2^k)$ ($14^2 \cdot 2^{13} \approx 1.6 \times 10^6$), a **54,000× theoretical reduction** at $k=14$. Beyond $k=13$, polynomial $O(k^2)$ 2-Opt heuristics replace exponential growth with millisecond execution.

## 3.4 Recurrence Relations and Formal Mathematical Solutions

### Recurrence 1: Divide-and-Conquer 2D KD-Tree Construction (`eros/spatial.py`)
In `SpatialKDTree.__init__`, points are pre-sorted once by latitude and once by longitude in $\Theta(n \log n)$ time. Each recursive call `_build(by_lat, by_lon, depth)` splits the arrays at the median index $\lfloor n/2 \rfloor$ and partitions the orthogonal sorted list in linear time $\Theta(n)$ using a hash set of left-half IDs, spawning two balanced subproblems of size $\le n/2$:
$$T(n) = 2\,T\!\left(\frac{n}{2}\right) + \Theta(n), \qquad T(1) = \Theta(1)$$
Applying the **Master Theorem** [1] with $a = 2$, $b = 2$, and $f(n) = \Theta(n)$:
$$n^{\log_b a} = n^{\log_2 2} = n^1 = n$$
Since $f(n) = \Theta(n^{\log_b a} \log^0 n)$ (Case 2 of the Master Theorem with $c = 0$), the closed-form solution is:
$$T(n) = \Theta\!\left(n^{\log_2 2} \log^{0+1} n\right) = \Theta(n \log n)$$
*Comparison:* A naive KD-Tree that re-sorts its slice at every recursive level obeys $T_{\text{naive}}(n) = 2T_{\text{naive}}(n/2) + \Theta(n\log n)$, which by the extended Case 2 ($c=1$) solves to $\Theta(n \log^2 n)$. EROS's dual pre-sorted divide-and-conquer eliminates a full $\log n$ factor!

### Recurrence 2: Exact Held–Karp Bitmask Dynamic Programming (`eros/planning.py`)
Let $C(S, j)$ be the minimum travel time starting at depot $0$, visiting every stop in subset $S \subseteq \{1, \dots, k-1\}$ exactly once, and ending at stop $j \in S$:
$$C(\{j\}, j) = c(0, j), \qquad C(S, j) = \min_{i \in S \setminus \{j\}} \Big[ C(S \setminus \{j\}, i) + c(i, j) \Big]$$
The optimal closed tour is $\text{OPT} = \min_{j \in \{1,\dots,k-1\}} [C(\{1,\dots,k-1\}, j) + c(j, 0)]$ [8]. Counting total state-transition evaluations across all subset cardinalities $r = |S|$:
$$T_{\text{HK}}(k) = \sum_{r=1}^{k-1} \binom{k-1}{r} \cdot r \cdot (k - 1 - r) + O(k)$$
Using the binomial identity $\sum_{r=0}^{n} \binom{n}{r} r(n-r) = n(n-1)2^{n-2}$ (with $n = k-1$):
$$T_{\text{HK}}(k) = (k-1)(k-2)2^{k-3} + O(k) = \Theta(k^2 2^k)$$
Space complexity stores one cost and parent pointer per $(S, j)$ state: $\sum_{r=1}^{k-1} \binom{k-1}{r} r = (k-1)2^{k-2} = \Theta(k 2^k)$.

### Recurrence 3: Branch-and-Bound Backtracking Worst-Case Bound (`eros/planning.py`)
Without pruning (adversarial identical edge weights), depth-first backtracking branches over $k-1$ unvisited stops at depth 1, $k-2$ at depth 2, etc., doing $O(1)$ incremental lower-bound work per child:
$$T_{\text{BnB}}(k) = (k - 1)\,T_{\text{BnB}}(k - 1) + \Theta(k), \qquad T_{\text{BnB}}(1) = \Theta(1)$$
Unrolling by backward substitution gives:
$$T_{\text{BnB}}(k) = (k-1)! \cdot \Theta(1) + \sum_{j=2}^{k} \frac{(k-1)!}{(j-1)!}\Theta(j) = \Theta((k-1)! \cdot k) = O(k!)$$
With EROS's warm-start 2-Opt upper bound and admissible outgoing-edge lower bound, most subtrees are fathomed early, keeping average runtime close to Held–Karp up to $k=12$ while using only $\Theta(k)$ stack space.

### Recurrence 4: Exact 0/1 Knapsack Dynamic Programming (`eros/prioritization.py`)
For item index $i \in \{1,\dots,m\}$ and remaining payload $w \in \{0,\dots,W\}$:
$$DP(i, w) = \begin{cases} 0 & \text{if } i = 0 \text{ or } w = 0 \\ DP(i-1, w) & \text{if } w_i > w \\ \max\!\big(DP(i-1, w),\; v_i + DP(i-1, w - w_i)\big) & \text{if } w_i \le w \end{cases}$$
Because each of the $(m+1)(W+1)$ subproblems is solved once in $O(1)$ time, $T_{\text{KP}}(m, W) = \Theta(mW)$ and $S_{\text{KP}}(m, W) = \Theta(mW)$.

## 3.5 Solution Quality vs. Computational Cost Implications

In emergency logistics, optimality and latency are jointly life-critical: saving 5 minutes on a 10-hour convoy route is meaningless if computing the route delays ambulance dispatch by 15 minutes. EROS resolves this tension systematically:
* **Exact Polynomial Solvers** (A*, Dijkstra, Tarjan, DSU) provide *both* zero optimality gap and real-time latency ($<15\text{ ms}$ up to $|V|=5{,}000$).
* **Exact Exponential/Pseudo-Polynomial Solvers** (Held–Karp DP, 0/1 Knapsack DP) are deployed strictly inside verified tractability envelopes ($k \le 13$, $W \le 2{,}000\text{ kg}$), guaranteeing optimal relief loads and multi-stop plans in $<260\text{ ms}$.
* **Approximation & Heuristic Solvers** (Greedy $1/2$-Approx Knapsack with provable $\ge 50\%$ worst-case bound; NN+2-Opt and Randomized Multi-Start 2-Opt) trade theoretical global optimality guarantees for $O(m\log m)$ and $O(k^2)$ scalability, achieving $<2.22\%$ (and $0.00\%$ with Multi-Start) empirical gap on Uganda road graphs.

## 3.6 Scalability Limits, Data Structures, and Parallelism Laws

By **Amdahl's Law** [9], if a fraction $s \in [0, 1]$ of a batch emergency workload is inherently serial (locking, chunk distribution, IPC serialization, result aggregation), speedup on $P$ cores is upper-bounded by:
$$S_{\text{Amdahl}}(P) = \frac{T_1}{T_P} \le \frac{1}{s + \frac{1-s}{P}}$$
However, real multi-process Python workloads also incur **inter-process coherence and contention overhead** (Windows `spawn` pickling, memory-bus saturation across replicated graph snapshots, and OS scheduling over hyper-threaded logical cores). **Gunther's Universal Scalability Law (USL)** [10] models this with a contention parameter $\sigma$ and a coherence/crosstalk penalty $\kappa$:
$$S_{\text{USL}}(P) = \frac{P}{1 + \sigma(P - 1) + \kappa P(P - 1)}$$
Whenever $\kappa > 0$, speedup reaches a peak at $P^* = \lfloor \sqrt{(1 - \sigma)/\kappa} \rfloor$ and exhibits *retrograde scaling* (slowdown) beyond $P^*$. As verified in Experiment 5, EROS's Python multiprocessing engine achieves a peak $1.61\times$ speedup at $P=2$ ($80.5\%$ efficiency) before IPC serialization and memory contention dominate at $P \ge 4$, highlighting why production national-scale deployments should offload hot-path routing kernels to compiled C++/Rust or shared-memory stateless microservices.

---

# MILESTONE FOUR: Experimental Evaluation (20 Marks)

## 4.1 Experimental Objectives, Testbed, and Synthetic Data Generation

**Objectives:** Empirically validate EROS's theoretical complexity bounds (Milestone 3), quantify efficiency and solution-quality gains over classical baselines across five core subsystems, and identify practical scaling limits.

**Execution Environment:** Windows workstation (Python 3.14.7, 8 logical CPU cores detected via `os.cpu_count()`), high-resolution wall-clock timing via `time.perf_counter()`, peak memory profiling via `tracemalloc`, and deterministic pseudorandom seeding for 100% reproducibility.

**Synthetic Data Generation Procedure (`eros/datasets.py`):** Because live OPM/NECOC operational dispatch logs are confidential and unavailable publicly, two clearly identified synthetic datasets were constructed:
1. **Uganda National & Greater Kampala Emergency Network (`data/uganda_emergency_scenario.json`):** 28 real Ugandan locations (Kampala Central, Mulago, Bwaise, Nakawa, Makindye, Rubaga, Namanve Depot, Wakiso, Entebbe, Mukono, Jinja, Iganga, Tororo, Mbale, Bududa, Soroti, Luwero, Masindi, Lira, Gulu, Arua, Hoima, Mityana, Fort Portal, Kasese, Masaka, Mbarara, Kabale) anchored at true WGS84 coordinates and connected by 80 directed road links modeled after Uganda's real trunk highways and known flood/landslide corridors (e.g., Bwaise, Nyamwamba/Kasese, Tirinyi, Bududa). Road distances equal $\text{Haversine\_km} \times \text{winding\_factor}$ ($1.14\text{–}1.35$), preserving A* admissibility.
2. **Scalable Synthetic Uganda Road Network Generator (`generate_synthetic_uganda_network(N, seed)`):** Generates connected, sparse planar-lattice road graphs embedded within Uganda's geographic bounding box ($\text{lat} \in [-1.4^\circ, 3.8^\circ]$, $\text{lon} \in [29.6^\circ, 34.8^\circ]$) with $\pm 28\%$ coordinate jitter, $20\%$ diagonal collectors, and $8\%$ medium-range trunk highway shortcuts (yielding realistic average degree $\bar{d} \approx 4.2\text{–}4.5$), Beta$(1.2, 5.0)$-distributed flood-risk indices, and stochastic incident/fleet generators across $N \in [50, 5{,}000]$.

---

## 4.2 Experiment 1: Shortest-Path Scalability, Graph Memory, and KD-Tree Indexing

**Setup:** Evaluated Dijkstra vs. A* over 30 random O–D pairs per network across $|V| \in \{50, 200, 500, 1{,}000, 2{,}500, 5{,}000\}$, measured Adjacency List vs. Adjacency Matrix peak RAM via `tracemalloc`, profiled KD-Tree build/query times, and timed Floyd–Warshall for $|V| \in \{50, 100, 150, 200, 250\}$.

| Nodes $|V|$ | Dir. Edges $|E|$ | Dijkstra Time (ms) | A* Time (ms) | Dijkstra Expanded | A* Expanded | Search Pruned (%) | Adj List RAM (MB) | Adj Matrix RAM (MB) | KD-Tree Build (ms) | KD-Tree 3-NN (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 186 | 0.200 | 0.259 | 25.6 | 17.5 | 31.6% | 0.076 | 0.027 | 0.293 | 0.111 |
| 200 | 844 | 0.435 | 0.451 | 95.8 | 54.7 | 42.9% | 0.315 | 0.342 | 0.978 | 0.075 |
| 500 | 2,188 | 1.122 | 1.149 | 237.6 | 146.5 | 38.3% | 0.769 | 2.005 | 1.975 | 0.122 |
| 1,000 | 4,400 | 2.441 | 2.173 | 496.8 | 273.6 | 44.9% | 1.558 | 7.841 | 4.530 | 0.117 |
| 2,500 | 11,164 | 7.362 | 7.674 | 1,300.0 | 824.9 | 36.5% | 3.896 | 48.223 | 14.442 | 0.144 |
| 5,000 | 22,396 | 16.515 | 13.841 | 2,117.1 | 1,201.0 | 43.3% | 7.818 | ~762.9* | 36.106 | 0.170 |

*\*Extrapolated lower bound at $|V|=5{,}000$ ($2.5\times 10^7$ Python float references).*  
**Floyd–Warshall Baseline ($\Theta(|V|^3)$):** $|V|=50 \rightarrow \mathbf{9.81\text{ ms}}$; $|V|=100 \rightarrow \mathbf{60.57\text{ ms}}$; $|V|=150 \rightarrow \mathbf{187.60\text{ ms}}$; $|V|=200 \rightarrow \mathbf{528.29\text{ ms}}$; $|V|=250 \rightarrow \mathbf{1{,}023.25\text{ ms}}$ (a $104\times$ runtime jump for a $5\times$ increase in $|V|$, closely tracking $5^3 = 125$).

![Experiment 1: Shortest-Path Engine and Memory Scalability](../figures/exp1_shortest_path.png)
*Figure 4: Experiment 1 results showing (a) point-to-point query latency, (b) A* search-space pruning relative to Dijkstra, and (c) logarithmic memory divergence between Adjacency Lists and Adjacency Matrices.*

**Interpretation & Theoretical Link:**
* **Search-Space Pruning vs. Constant Factors:** A* matched Dijkstra's optimal travel times to $10^{-5}$ precision across all 180 test queries while pruning **31.6%–44.9%** of node expansions (e.g., 1,201 vs. 2,117 at $|V|=5{,}000$). Crucially, wall-clock speedup ($1.12\times$ at $|V|=1{,}000$ and $1.19\times$ at $|V|=5{,}000$) is smaller than the node-reduction ratio because pure-Python Haversine trigonometry (`sin/cos/atan2`) has a higher per-node constant factor than Dijkstra's scalar float comparison—confirming that asymptotic analysis must be complemented by constant-factor profiling.
* **Memory Validation:** Adjacency Lists scaled strictly linearly ($7.818 / 0.769 = 10.17\times$ for a $10\times$ node jump from $500 \to 5{,}000$), whereas Adjacency Matrices grew quadratically ($48.223 / 2.005 = 24.05\times$ for a $5\times$ jump from $500 \to 2{,}500$, matching $5^2 = 25$), using **12.4× more RAM** at $|V|=2{,}500$.
* **KD-Tree Scaling:** Build time tracked $\Theta(n \log n)$ cleanly ($0.29\text{ ms} \to 36.11\text{ ms}$ across a $100\times$ node increase), while 3-nearest-facility queries stayed practically flat ($0.075\text{–}0.170\text{ ms}$, confirming $O(\log n)$ scaling).

---

## 4.3 Experiment 2: Dynamic Route Recomputation under Flood & Road Closures

**Setup:** On a $|V|=1{,}500$-node synthetic Uganda network with $M=120$ active emergency vehicle routes, we simulated sudden road-closure waves affecting $1\%$ to $20\%$ of all undirected road links, comparing **Full Recomputation Baseline (Dijkstra)** against **EROS Incremental Global A*** and **EROS Localized Prefix-Repair A***.

| Closure Rate (%) | Closed Roads | Affected Routes ($/120$) | Full Recompute Dijkstra (ms) | Incremental Global A* (ms) | Localized Repair A* (ms) | Speedup: Inc. A* | Speedup: Loc. Repair | Localized Cost Overhead (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0% | 33 | 26 (21.7%) | 728.23 | 145.34 | 47.86 | **5.01×** | **15.21×** | +1.18% |
| 3.0% | 100 | 59 (49.2%) | 698.52 | 389.23 | 229.91 | **1.79×** | **3.04×** | +1.27% |
| 5.0% | 167 | 61 (50.8%) | 676.35 | 258.71 | 174.58 | **2.61×** | **3.87×** | +2.08% |
| 10.0% | 334 | 97 (80.8%) | 595.55 | 562.39 | 334.15 | **1.06×** | **1.78×** | +1.79% |
| 15.0% | 501 | 110 (91.7%) | 537.38 | 536.28 | 351.61 | **1.00×** | **1.53×** | +2.86% |
| 20.0% | 668 | 116 (96.7%) | 601.58 | 532.16 | 422.95 | **1.13×** | **1.42×** | +3.34% |

![Experiment 2: Dynamic Route Recomputation Performance](../figures/exp2_dynamic_rerouting.png)
*Figure 5: Experiment 2 dynamic rerouting latency and speedup factors under 1%–20% sudden road closures.*

**Interpretation & Theoretical Link:**
* **Localized Storm Disruptions (1%–5% closures — most realistic operational regime):** Because only $21.7\%\text{–}50.8\%$ of active routes touch closed edges, the inverted edge-to-route index skips half to four-fifths of the fleet entirely. Localized Prefix-Repair A* achieves **15.21× speedup** at 1% closures ($47.86\text{ ms}$ vs. $728.23\text{ ms}$) and **3.87×** at 5% closures ($174.58\text{ ms}$ vs. $676.35\text{ ms}$) while sacrificing only **1.18%–2.08%** in average route travel time.
* **Catastrophic Network-Wide Failure (15%–20% closures):** When $>90\%$ of long-range routes cross at least one closed edge, Incremental Global A* converges toward Full Recomputation ($1.00\times\text{–}1.13\times$), exactly matching our worst-case bound $O(k_{\text{aff}}(V+E)\log V)$ as $k_{\text{aff}} \to M$. Even under 20% devastation, Localized Prefix-Repair still retains a **1.42× speedup** by preserving valid route prefixes.

---

## 4.4 Experiment 3: NP-Hard Multi-Stop Supply Routing & 0/1 Knapsack Supply Loading

**Setup:** Evaluated Held–Karp DP ($k \le 14$), Branch-and-Bound ($k \le 12$), NN+2-Opt ($k \le 35$), and Randomized Multi-Start 2-Opt ($15$ restarts, $k \le 35$) on a $|V|=400$ Uganda network (averaged across 3–4 trials per $k$), alongside 0/1 Knapsack DP vs. Greedy $1/2$-Approximation for $W=800\text{ kg}$ and $m \in \{15, 30, 60, 120\}$ supply kits.

| Stops $k$ | Held–Karp DP (ms) | Branch & Bound (ms) | NN + 2-Opt (ms) | Multi-Start 2-Opt (ms) | Exact Cost (min) | NN + 2-Opt Gap (%) | Multi-Start Gap (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.055 | 0.100 | 0.054 | 0.524 | 1,514.26 | 0.00% | 0.00% |
| 6 | 0.206 | 0.363 | 0.136 | 2.057 | 2,012.50 | 0.00% | 0.00% |
| 8 | 1.352 | 1.675 | 0.195 | 4.350 | 2,794.03 | 1.12% | 0.00% |
| 10 | 6.329 | 10.570 | 0.330 | 6.954 | 2,630.80 | 0.27% | 0.00% |
| 12 | 31.896 | 66.570 | 0.614 | 9.210 | 2,957.58 | 2.22% | 0.00% |
| 14 | 260.101 | — | 0.977 | 20.186 | 3,012.06 | 0.09% | 0.00% |
| 18 | — | — | 2.990 | 51.120 | *(heuristic)* | *(3,453.8m)* | *(3,405.1m)* |
| 25 | — | — | 7.670 | 121.782 | *(heuristic)* | *(4,023.2m)* | *(3,840.7m)* |
| 35 | — | — | 15.496 | 315.122 | *(heuristic)* | *(4,824.2m)* | *(4,644.6m)* |

**0/1 Knapsack Constrained Supply Loading ($W=800\text{ kg}$):**

| Supply Kits $m$ | 0/1 Knapsack DP (ms) | Greedy 1/2-Approx (ms) | DP Optimal Utility | Greedy Utility | Greedy Quality Loss (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15 | 2.893 | 0.067 | 1,892 | 1,833 | -3.12% |
| 30 | 5.588 | 0.046 | 2,130 | 2,123 | -0.33% |
| 60 | 13.683 | 0.081 | 3,169 | 3,124 | -1.42% |
| 120 | 26.844 | 0.158 | 4,291 | 4,291 | 0.00% |

![Experiment 3: Exact vs. Heuristic Trade-offs for NP-Hard Multi-Stop Routing](../figures/exp3_multistop_planning.png)
*Figure 6: Experiment 3 runtime explosion (log scale) of exact Held–Karp/Branch-and-Bound solvers vs. polynomial heuristics and corresponding optimality gaps.*

**Interpretation & Theoretical Link:**
* **Exponential Explosion Confirmed:** Increasing $k$ by $+2$ stops multiplies Held–Karp runtime by roughly $4\text{–}8\times$ ($6.33\text{ ms} \to 31.90\text{ ms} \to 260.10\text{ ms}$ from $k=10 \to 12 \to 14$), matching $\Theta(k^2 2^k)$ precisely and empirically validating EROS's exact-to-heuristic cutover at $k=13$.
* **Heuristic Excellence:** At $k=14$, NN+2-Opt is **266× faster** than Held–Karp ($0.977\text{ ms}$ vs. $260.10\text{ ms}$) with only **0.09% optimality gap** (maximum gap **2.22%** across all exact tests). Remarkably, **Randomized Multi-Start 2-Opt achieved 0.00% optimality gap** on every exact benchmark ($k=4..14$) and beat single-start NN+2-Opt by **182.5 minutes (4.5%)** at $k=25$ and **179.6 minutes (3.7%)** at $k=35$—demonstrating the practical power of randomized local search on NP-hard disaster routing.
* **Knapsack Linear Scaling in $m$:** At fixed $W=800$, DP time scaled cleanly linearly with $m$ ($2.89 \to 5.59 \to 13.68 \to 26.84\text{ ms}$ for $m=15 \to 120$), verifying $\Theta(mW)$ while recovering up to **+3.12% more life-saving cargo value** than Greedy.

---

## 4.5 Experiment 4: Incident Prioritization & Resource Allocation under Overload

**Setup:** Fixed regional fleet of 44 response units operating on a $|V|=400$ network under escalating simultaneous incident loads $|I| \in \{20, 40, 60, 80, 100, 120\}$ (15% of reports incomplete with missing severity/population). Compares **EROS Multi-Criteria Priority Queue** against an unprioritized **FIFO Baseline**.

| Concurrent Incidents $|I|$ | Critical Incidents ($\ge 7.5$) | EROS Critical Served (%) | FIFO Critical Served (%) | EROS High-Sev Mean ETA (min) | FIFO High-Sev Mean ETA (min) | EROS Priority Value Served | FIFO Priority Value Served | Priority Value Gain (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 9 | 100.0% | 100.0% | 218.28 | 250.13 | 1,141.7 | 1,141.7 | +0.0% |
| 40 | 18 | **83.3%** | 72.2% | **189.21** | 304.15 | 1,672.5 | 1,585.9 | **+5.5%** |
| 60 | 26 | **73.1%** | 50.0% | **155.89** | 265.45 | 1,862.0 | 1,617.5 | **+15.1%** |
| 80 | 41 | **61.0%** | 36.6% | **256.90** | 287.58 | 2,068.8 | 1,626.9 | **+27.2%** |
| 100 | 48 | **52.1%** | 27.1% | **244.52** | 253.53 | 2,122.4 | 1,993.4 | **+6.5%** |
| 120 | 55 | **43.6%** | 23.6% | **252.83** | 275.84 | 2,002.5 | 1,715.1 | **+16.8%** |

![Experiment 4: Triage Effectiveness under Fleet Saturation](../figures/exp4_allocation_fairness.png)
*Figure 7: Experiment 4 comparison of EROS multi-criteria priority allocation versus FIFO under increasing disaster overload.*

**Interpretation:** When fleet capacity exceeds demand ($|I|=20$), both methods serve 100% of incidents, yet EROS still cuts critical-incident mean ETA by **31.9 minutes** because urgent sites claim the geographically closest units first. Under severe crisis saturation ($|I|=60\text{–}120$), EROS preserves **+20.0 to +25.0 percentage points higher critical-incident coverage** (serving **nearly twice as many** severe emergencies at $|I|=100$ and $|I|=120$), trims mean critical ETA by up to **114.9 minutes** ($|I|=40$), and delivers up to **+27.2% greater total life-safety priority value**.

---

## 4.6 Experiment 5: Parallel Batch Scaling & Stochastic Monte Carlo Reliability

**Setup:** (a) Evaluated $Q=400$ concurrent A* route queries on a $|V|=2{,}000$ network across prewarmed `ProcessPoolExecutor` pools of $P \in \{1, 2, 4, 6, 8\}$ workers, plus cold-start spawn overhead at $P=4$. (b) Evaluated Deterministic A* vs. Risk-Aware A* ($\lambda=2.5$) across 6 real Ugandan corridors over $1{,}000$ stochastic storm Monte Carlo trials each (deadline $= 1.30 \times T_{\text{det}}$).

**Part A — Parallel Batch Routing Scaling ($|V|=2{,}000$, $Q=400$ Queries):**

| Workers $P$ | Prewarmed Batch Time (ms) | Throughput (queries/sec) | Measured Speedup ($T_1/T_P$) | Parallel Efficiency (%) |
| ---: | ---: | ---: | ---: | ---: |
| 1 (Sequential) | 2,199.09 | 181.9 | 1.00× | 100.0% |
| **2 (Prewarmed)** | **1,366.32** | **292.8** | **1.61×** | **80.5%** |
| 4 (Prewarmed) | 2,421.35 | 165.2 | 0.91× | 22.7% |
| 6 (Prewarmed) | 3,067.83 | 130.4 | 0.72× | 11.9% |
| 8 (Prewarmed) | 5,889.25 | 67.9 | 0.37× | 4.7% |
| *4 (Cold Spawn)* | *3,399.34* | *117.7* | *0.65×* | *16.2%* |

**Part B — Stochastic Storm Reliability Across Ugandan Corridors ($1{,}000$ Monte Carlo Trials):**

| Ugandan Corridor | Det. Nom (m) | Risk Nom (m) | Det. Mean (m) | Risk Mean (m) | Det. P95 (m) | Risk P95 (m) | Det. On-Time (%) | Risk On-Time (%) | Det. Washout Fail (%) | Risk Washout Fail (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Mulago $\rightarrow$ Kasese** | 305.7 | 314.9 | 409.8 | **391.9** | 617.7 | **574.5** | 37.3% | **49.9%** | 29.6% | **15.3%** |
| **Namanve $\rightarrow$ Bududa** | 240.8 | 246.6 | 348.6 | **331.6** | 522.7 | **464.0** | 30.7% | **33.7%** | 22.8% | 24.2% |
| **Jinja $\rightarrow$ Mbale** | 134.6 | 140.4 | 181.2 | **163.7** | 326.9 | **253.4** | 56.9% | **66.3%** | 8.0% | **7.6%** |
| Kampala $\rightarrow$ Bwaise | 11.9 | 11.9 | 18.5 | 18.5 | 29.8 | 29.8 | 30.3% | 30.3% | 14.4% | 14.4% |
| Nakawa $\rightarrow$ Masaka | 119.9 | 119.9 | 159.3 | 159.3 | 308.6 | 308.6 | 61.0% | 61.0% | 8.6% | 8.6% |
| Namanve $\rightarrow$ Gulu | 284.6 | 284.6 | 327.8 | 327.8 | 471.5 | 471.5 | 63.8% | 63.8% | 20.8% | 20.8% |

![Experiment 5: Parallel Batch Speedup and Monte Carlo Stochastic Reliability](../figures/exp5_parallel_and_uncertainty.png)
*Figure 8: Experiment 5 showing (a) prewarmed multi-core speedup vs. Amdahl's Law curves and (b) Deterministic vs. Risk-Aware A* storm on-time reliability across six Ugandan corridors.*

**Interpretation & Theoretical Link:**
* **Parallel Scaling & Universal Scalability Law:** Prewarmed multi-processing delivers a strong **1.61× speedup (80.5% efficiency; 292.8 qps)** at $P=2$ while cold-spawning 4 processes adds $+978\text{ ms}$ of pure startup overhead. Beyond $P=2$, however, speedup degrades sharply ($0.91\times$ at $P=4$, $0.37\times$ at $P=8$). This empirical curve is a textbook manifestation of **Gunther's Universal Scalability Law** ($\kappa > 0$): on Windows (which lacks POSIX copy-on-write `fork`), each worker runs a separate Python interpreter communicating via pickled `RouteResult` pipes over shared L3 cache/memory bandwidth; for fine-grained $5.5\text{ ms}$ queries, IPC serialization and SMT logical-core contention overwhelm computational savings above $P=2$.
* **Stochastic Robustness Gains:** Wherever an alternative flood-resilient corridor exists, Risk-Aware A* delivers dramatic real-world gains despite a tiny nominal penalty. On **Mulago $\rightarrow$ Kasese**, accepting a $+9.2\text{ min}$ nominal detour (via Masaka–Mbarara instead of flood-prone Fort Portal–Kasese) cuts expected storm travel time by **17.9 min**, lowers P95 tail latency by **43.2 min**, boosts on-time reliability by **+12.6 percentage points** ($37.3\% \to 49.9\%$), and slashes washout failure probability from **29.6% to 15.3%**. Similarly, on **Jinja $\rightarrow$ Mbale** (bypassing the flood-prone Tirinyi swamp corridor via Tororo), P95 travel time plunges by **73.5 min** ($326.9 \to 253.4\text{ min}$) and on-time arrival climbs from **56.9% to 66.3%**. Where no redundant detour exists (e.g., `Kampala -> Bwaise` or `Namanve -> Gulu`), both routes naturally coincide—confirming that Risk-Aware A* never introduces gratuitous detours.

## 4.7 Limitations, Threats to Validity, and Support for Design Choices

* **Internal Validity:** Timings on a shared Windows desktop OS are subject to background OS scheduling and garbage collection jitter; we mitigated this by averaging over 30 queries (Exp 1) and 3–4 trials (Exp 3) with deterministic seeds and explicit prewarmed worker barriers.
* **External Validity:** Our road networks are synthetic operational models rather than raw OpenStreetMap/UNRA GPS traces with turn restrictions, traffic-light delays, or dynamic hourly speed profiles. Nevertheless, planar-lattice-plus-highway graphs accurately preserve sparse road-graph topology ($\bar{d} \approx 4.2$) and Euclidean triangle-inequality properties.
* **Construct Validity:** Our Monte Carlo model assumes independent edge perturbations, whereas real Ugandan monsoons exhibit *spatially correlated* flooding across adjacent watershed edges—meaning real-world washout risks may cluster more tightly than independent Bernoulli trials predict.
* **Verdict on Design Choices:** Empirical evidence strongly validates EROS's core architectural choices—sparse adjacency lists, KD-Tree spatial indexing, inverted-index localized dynamic rerouting, adaptive $k=13$ Held–Karp/2-Opt switching, priority-aging triage, and risk-aware stochastic routing—while transparently revealing that pure-Python `ProcessPoolExecutor` is best restricted to coarse-grained tasks or replaced by compiled/free-threaded routing workers at $P > 2$.

---

# MILESTONE FIVE: Critical Reflection and Applications (10 Marks)

## 5.1 Strengths and Weaknesses of EROS

**Strengths:**
1. **Principled Multi-Paradigm Integration:** Rather than forcing one algorithm onto every problem, EROS pairs optimal polynomial algorithms (A*, Tarjan, DSU, KD-Tree) with exact NP-hard solvers inside tractable bounds (Held–Karp DP, 0/1 Knapsack DP) and sub-2.5%-gap heuristics (2-Opt, Multi-Start) at scale.
2. **Dynamic Resilience & Uncertainty Awareness:** Inverted-index localized rerouting handles real-time closures up to $15.2\times$ faster than full recomputation, while Bayesian prior shrinkage and Risk-Aware A* prevent paralysis when incident reports are incomplete or roads face storm washouts.
3. **Transparent, Auditable Triage:** Explicit priority weights and anti-starvation aging make every unit assignment explainable to emergency commanders and post-disaster auditors.

**Weaknesses:**
1. **Python Runtime & IPC Overhead:** Pure-Python trigonometric A* heuristics and Windows multiprocessing pickling restrict single-machine vertical scaling beyond $P=2$ workers.
2. **Myopic Greedy Allocation:** Sequential greedy unit assignment (`ResourceAllocator`) can be globally suboptimal when two simultaneous high-priority incidents compete for overlapping ambulances—a global minimum-cost bipartite matching or rolling-horizon re-optimization could further reduce fleet-wide ETA.
3. **Single-Vehicle Multi-Stop Scope:** The current multi-stop planner optimizes single-convoy tours (TSP) rather than joint multi-depot, multi-vehicle Capacitated VRP with strict time windows (VRPTW).

## 5.2 Practical Operational Challenges in Uganda

Deploying EROS in real Ugandan disaster management confronts structural realities beyond pure algorithmics:
* **Incomplete, Duplicate, and Conflicting Field Data:** During flash floods in Bwaise or landslides in Bududa, panicked citizens submit duplicate calls via 999, WhatsApp, and local FM radio with vague landmark descriptions ("near Kalerwe market") instead of GPS coordinates. Operationalizing EROS requires NLP/geoparsing deduplication and human dispatcher verification alongside Bayesian imputation.
* **Communication Delays and Rural Connectivity Gaps:** While Greater Kampala enjoys 4G/5G coverage, remote districts (Karamoja, West Nile, Mt. Elgon slopes, Rwenzori valleys) experience frequent cellular tower outages during storms. Real-time dynamic rerouting fails if ambulances lose data connectivity en route.
* **Chronic Infrastructure and Resource Shortages:** Uganda's National Ambulance Service operates far below WHO's recommended ambulance-to-population ratio, and rural murram feeder roads become impassable mud tracks during the March–May and September–November rainy seasons without automated IoT road sensors.
* **Hardware and Power Limitations:** District Emergency Operations Centres (DEOCs) often rely on modest desktop PCs or laptops with intermittent grid electricity. Heavyweight cloud-only or RAM-hungry matrix/exact solvers would fail offline during power blackouts.

## 5.3 Ethical, Legal, and Operational Considerations

* **Fairness and Geographic Equity in Triage:** A purely population-weighted priority formula would systematically funnel national assets to densely populated Kampala suburbs at the expense of sparsely populated rural districts (e.g., Bududa, Karamoja, Kasese). EROS mitigates this via logarithmic population compression ($\log_{10}(1 + \text{pop})$), explicit community vulnerability weighting ($\nu_i$), and anti-starvation aging—yet any numerical triage weights embody value judgments that must be co-governed by MoH clinicians and OPM ethics committees rather than hidden in code.
* **Algorithmic Transparency and Human-in-the-Loop Accountability:** Emergency commanders bear legal and moral responsibility for life-or-death dispatch decisions. EROS must never operate as an opaque black box; every recommendation must expose its priority breakdown, imputation confidence, unmet-demand warnings, and allow immediate manual commander override with immutable audit logging.
* **Data Protection and Privacy:** Incident logs contain sensitive personal health information, exact caller GPS coordinates, and disease-outbreak clusters (e.g., Ebola, Marburg, or cholera households) whose unauthorized disclosure risks community stigmatization, looting of evacuated homes, or security targeting. Operational deployment must strictly comply with Uganda's **Data Protection and Privacy Act, 2019** [12]—enforcing data minimization, AES-256 encryption in transit/at rest, role-based access control (RBAC), geographic aggregation/k-anonymity on public dashboards, and automated retention purging after disaster closure.

## 5.4 Recommendations for Efficiency, Scalability, Reliability, and Fault Tolerance

1. **Efficiency (10–50× Faster Routing Kernel):** Rewrite the hot-path A*/Dijkstra and Held–Karp routines in Rust/C++ (exposed to Python via PyO3/Cython) and adopt **Customizable Route Planning (CRP)** or **Contraction Hierarchies** [11] so dynamic edge weight updates take milliseconds while national shortest-path queries drop below $0.1\text{ ms}$ even at $|V| > 100{,}000$ OpenStreetMap intersections.
2. **Scalability (Horizontal Stateless Architecture):** Replace single-host Python multiprocessing with containerized stateless routing workers (e.g., Go/Rust gRPC services) sharing a regional road-graph partition over Redis/Kafka event streams, eliminating pickle serialization bottlenecks and unlocking near-linear horizontal scaling across $P \ge 16$ cores/nodes.
3. **Reliability & Offline-First Resilience:** Deploy lightweight edge instances of EROS at regional referral hubs (Gulu, Mbale, Mbarara, Arua) backed by local SQLite/tile caches, solar UPS power, and degraded-mode **SMS/USSD and VHF radio dispatch templates** so routing continues uninterrupted if national fiber links fail.
4. **Fault Tolerance & Algorithmic Upgrades:** Implement active-active multi-zone failover, extend multi-stop routing to multi-vehicle **Capacitated VRPTW** using Clarke–Wright Savings + Tabu Search/ALNS [4], incorporate **spatially correlated watershed flood models** in Monte Carlo trials, and add rolling-horizon **Hungarian / Min-Cost Max-Flow** fleet assignment to optimize multi-incident unit matching globally.

## 5.5 Potential Applications in Uganda and Extensions

* **OPM NECOC & Multi-Agency National Coordination:** Real-time dashboard fusing Uganda National Meteorological Authority (UNMA) rainfall forecasts, UNRA bridge alerts, and Tarjan critical-bridge vulnerability monitoring to pre-position rescue boats and earth-moving machinery *before* floods sever Bududa or Kasese.
* **Ministry of Health EMS & Outbreak Cold-Chain Logistics:** Integrating EROS's 0/1 Knapsack DP and Multi-Stop Planner with National Medical Stores (NMS) to optimize temperature-sensitive vaccine, PPE, and laboratory sample transport during viral hemorrhagic fever (Ebola/Marburg) or cholera outbreaks.
* **Humanitarian & Refugee Settlement Operations:** Supporting OPM, UNHCR, and Uganda Red Cross in multi-stop food, water, and shelter supply convoys across major refugee hosting districts (Adjumani, Yumbe/Bidibidi, Isingiro/Nakivale, Kyegegwa).
* **Regional & Cross-Border Extensions:** Because EROS's graph, spatial, and stochastic models are purely coordinate-driven, the platform extends seamlessly to **East African Community (EAC)** cross-border disaster corridors (Kenya, Rwanda, Tanzania, South Sudan, DRC)—coordinating regional ambulance transfers, locust-control logistics, and humanitarian air-road multimodal relief chains.

---

# GENERAL SUBMISSION CHECKLIST VERIFICATION

* **Project report with all five milestones clearly identified:** Provided in `report/EROS_Project_Report.md` and formatted Word submission `report/EROS_Project_Report.docx`.
* **System architecture diagram and relevant algorithm flowcharts/pseudocode:** Embedded as Figures 1–3 (`figures/fig1_eros_architecture.png`, `fig2_uganda_network_map.png`, `fig3_algorithm_flowchart.png`) plus formal Algorithms 1–3 in Milestone 2.
* **Source code with run instructions:** Modular Python package in `eros/`, entry point `main.py`, automated verification suite `tests/test_eros.py`, full instructions in `README.md`, and public repository at https://github.com/kisomose/Algorithms-Complexity-and-Data-Structures.
* **Experimental dataset & synthetic data-generation procedure:** Documented in Section 4.1, implemented in `eros/datasets.py`, and exported to `data/uganda_emergency_scenario.json`.
* **Experimental results, tables/graphs, and interpretation:** Recorded in `results/benchmark_results.json`, visualized in Figures 4–8 (`figures/exp1_*.png`–`exp5_*.png`), and analyzed across Sections 4.2–4.7.
* **References using IEEE style:** Provided below.

---

# References

[1] T. H. Cormen, C. E. Leiserson, R. L. Rivest, and C. Stein, *Introduction to Algorithms*, 4th ed. Cambridge, MA, USA: MIT Press, 2022.

[2] E. W. Dijkstra, "A note on two problems in connexion with graphs," *Numerische Mathematik*, vol. 1, no. 1, pp. 269–271, Dec. 1959.

[3] M. R. Garey and D. S. Johnson, *Computers and Intractability: A Guide to the Theory of NP-Completeness*. New York, NY, USA: W. H. Freeman, 1979.

[4] P. Toth and D. Vigo, Eds., *Vehicle Routing: Problems, Methods, and Applications*, 2nd ed. Philadelphia, PA, USA: SIAM, 2014.

[5] P. E. Hart, N. J. Nilsson, and B. Raphael, "A formal basis for the heuristic determination of minimum cost paths," *IEEE Transactions on Systems Science and Cybernetics*, vol. 4, no. 2, pp. 100–107, Jul. 1968.

[6] R. E. Tarjan, "A note on finding the bridges of a graph," *Information Processing Letters*, vol. 2, no. 6, pp. 160–161, Apr. 1974.

[7] R. E. Tarjan, "Efficiency of a good but not linear set union algorithm," *Journal of the ACM*, vol. 22, no. 2, pp. 215–225, Apr. 1975.

[8] M. Held and R. M. Karp, "A dynamic programming approach to sequencing problems," *Journal of the Society for Industrial and Applied Mathematics*, vol. 10, no. 1, pp. 196–210, Mar. 1962.

[9] G. M. Amdahl, "Validity of the single processor approach to achieving large scale computing capabilities," in *Proc. AFIPS Spring Joint Computer Conf.*, Atlantic City, NJ, USA, Apr. 1967, pp. 483–485.

[10] N. J. Gunther, *Guerrilla Capacity Planning: A Tactical Approach to Planning for Highly Scalable Applications and Services*. Berlin, Germany: Springer-Verlag, 2007.

[11] D. Delling, A. V. Goldberg, T. Pajor, and R. F. Werneck, "Customizable route planning in road networks," *Transportation Science*, vol. 51, no. 2, pp. 566–591, May 2017.

[12] Republic of Uganda, *The Data Protection and Privacy Act, 2019*, Acts Supplement No. 1, Uganda Gazette, vol. CXII, no. 10, Mar. 2019.

[13] J. L. Bentley, "Multidimensional binary search trees used for associative searching," *Communications of the ACM*, vol. 18, no. 9, pp. 509–517, Sep. 1975.

[14] S. Lin and B. W. Kernighan, "An effective heuristic algorithm for the traveling-salesman problem," *Operations Research*, vol. 21, no. 2, pp. 498–516, Apr. 1973.

[15] Office of the Prime Minister (Republic of Uganda), *The National Policy for Disaster Preparedness and Management*, Directorate of Relief, Disaster Preparedness and Refugees, Kampala, Uganda, Oct. 2010.
