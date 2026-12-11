"""
Parallel and Concurrent Processing Engine for EROS.

Handles high-volume concurrent incident intake and batch emergency route
computation during large-scale disasters (e.g., Kampala flash floods triggering
hundreds of simultaneous distress calls).

Architecture:
    1. Copy-on-Write / Versioned Network Snapshot Pattern:
       - Writers (road closure updates) acquire an exclusive lock, mutate the
         network, increment `network.version`, and publish a clean read-only
         snapshot so concurrent routing workers never observe torn edges.
    2. Multiprocessing Route Batch Engine (`ProcessPoolExecutor`):
       - Bypasses Python's Global Interpreter Lock (GIL) for true multi-core
         parallel speedup on CPU-bound A*/Dijkstra pathfinding batches.
       - Chunks Q route queries across P worker processes via divide-and-conquer
         static partitioning to minimize IPC/pickling overhead.
    3. Concurrent Thread-Pool Intake Pipeline (`ThreadPoolExecutor`):
       - Validates, scores, and ingests concurrent incident streams safely.

Parallel Complexity (Q queries, P processor cores, sequential fraction s):
    - Ideal Parallel Time: T_P = T_1 / P + O(IPC_overhead)
    - Amdahl's Law Speedup Upper Bound: S(P) <= 1 / (s + (1 - s) / P)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import List, Tuple
import threading
import time

from .graph import DynamicRoadNetwork
from .models import Incident, RouteResult
from .prioritization import compute_priority_score
from .routing import astar_shortest_path, dijkstra_shortest_path


# Global per-process network cache to avoid re-pickling the graph for every single query
_WORKER_NETWORK: DynamicRoadNetwork | None = None


def _init_route_worker(network: DynamicRoadNetwork) -> None:
    """Initializer run once per worker process to store the read-only graph snapshot."""
    global _WORKER_NETWORK
    _WORKER_NETWORK = network


def _worker_warmup_ping(delay_sec: float = 0.08) -> int:
    """Small blocking ping ensuring every process in the pool is spawned and initialized."""
    import os
    time.sleep(delay_sec)
    return os.getpid()


def warmup_worker_pool(executor: ProcessPoolExecutor, num_workers: int) -> int:
    """Force all `num_workers` processes to boot and finish `_init_route_worker`."""
    futs = [executor.submit(_worker_warmup_ping, 0.12) for _ in range(num_workers)]
    pids = {f.result() for f in futs}
    return len(pids)


def _execute_route_chunk(
    chunk: List[Tuple[str, str]], algorithm: str
) -> List[RouteResult]:
    """Worker function executing a chunk of (source, target) route queries."""
    assert _WORKER_NETWORK is not None, "Worker network not initialized"
    results: List[RouteResult] = []
    if algorithm == "dijkstra":
        for src, dst in chunk:
            results.append(dijkstra_shortest_path(_WORKER_NETWORK, src, dst))
    else:
        for src, dst in chunk:
            results.append(astar_shortest_path(_WORKER_NETWORK, src, dst))
    return results


@dataclass
class BatchExecutionReport:
    """Performance metrics for sequential vs parallel route batch processing."""
    num_queries: int
    num_workers: int
    algorithm: str
    elapsed_ms: float
    throughput_qps: float
    reachable_count: int
    results: List[RouteResult]


class ThreadSafeNetworkManager:
    """
    Provides thread-safe dynamic updates and consistent read-only snapshots
    for concurrent EROS request handlers.
    """

    def __init__(self, network: DynamicRoadNetwork) -> None:
        self._lock = threading.RLock()
        self._network = network
        self._cached_snapshot: DynamicRoadNetwork | None = None
        self._snapshot_version: int = -1

    def get_snapshot(self) -> DynamicRoadNetwork:
        """Return an immutable snapshot matching the latest network version."""
        with self._lock:
            if self._cached_snapshot is None or self._snapshot_version != self._network.version:
                self._cached_snapshot = self._network.snapshot()
                self._snapshot_version = self._network.version
            return self._cached_snapshot

    def apply_road_closure(self, u: str, v: str, closed: bool = True) -> None:
        """Atomically update road status under exclusive lock."""
        with self._lock:
            self._network.set_road_closure(u, v, closed=closed, bidirectional=True)

    def apply_congestion(self, u: str, v: str, factor: float) -> None:
        """Atomically update edge congestion under exclusive lock."""
        with self._lock:
            self._network.update_congestion(u, v, factor, bidirectional=True)


def process_route_batch_sequential(
    network: DynamicRoadNetwork,
    queries: List[Tuple[str, str]],
    algorithm: str = "astar",
) -> BatchExecutionReport:
    """
    Baseline single-core sequential route batch execution.
    Time Complexity: O(Q * (|V| + |E|) log |V|)
    """
    t0 = time.perf_counter()
    results: List[RouteResult] = []
    fn = dijkstra_shortest_path if algorithm == "dijkstra" else astar_shortest_path
    for src, dst in queries:
        results.append(fn(network, src, dst))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    qps = (len(queries) / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
    return BatchExecutionReport(
        num_queries=len(queries),
        num_workers=1,
        algorithm=algorithm,
        elapsed_ms=elapsed_ms,
        throughput_qps=qps,
        reachable_count=sum(1 for r in results if r.reachable),
        results=results,
    )


def process_route_batch_parallel(
    network: DynamicRoadNetwork,
    queries: List[Tuple[str, str]],
    num_workers: int = 4,
    algorithm: str = "astar",
    chunks_per_worker: int = 2,
) -> BatchExecutionReport:
    """
    Multi-process parallel batch route engine using `ProcessPoolExecutor`.

    Partitions Q queries into balanced chunks and distributes them across
    `num_workers` worker processes initialized once with a graph snapshot.

    Time Complexity: O((Q / P) * (|V| + |E|) log |V| + T_spawn + T_serialize(|V|+|E|))
    """
    if num_workers <= 1 or len(queries) < 4:
        return process_route_batch_sequential(network, queries, algorithm=algorithm)

    t0 = time.perf_counter()
    num_chunks = min(len(queries), max(num_workers, num_workers * chunks_per_worker))
    chunk_size = (len(queries) + num_chunks - 1) // num_chunks
    chunks = [queries[i : i + chunk_size] for i in range(0, len(queries), chunk_size)]

    results: List[RouteResult] = []
    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_route_worker,
        initargs=(network,),
    ) as executor:
        futures = [executor.submit(_execute_route_chunk, ch, algorithm) for ch in chunks]
        for fut in futures:
            results.extend(fut.result())

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    qps = (len(queries) / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
    return BatchExecutionReport(
        num_queries=len(queries),
        num_workers=num_workers,
        algorithm=algorithm,
        elapsed_ms=elapsed_ms,
        throughput_qps=qps,
        reachable_count=sum(1 for r in results if r.reachable),
        results=results,
    )


def process_route_batch_parallel_prewarmed(
    executor: ProcessPoolExecutor,
    queries: List[Tuple[str, str]],
    num_workers: int,
    algorithm: str = "astar",
) -> BatchExecutionReport:
    """
    Execute a batch of route queries against an ALREADY-INITIALIZED worker pool
    (models a persistent production EROS microservice where workers hold the
    network snapshot in RAM and pay zero process-spawn latency per request wave).
    """
    t0 = time.perf_counter()
    num_chunks = min(len(queries), num_workers * 4)
    chunk_size = max(1, (len(queries) + num_chunks - 1) // num_chunks)
    chunks = [queries[i : i + chunk_size] for i in range(0, len(queries), chunk_size)]

    results: List[RouteResult] = []
    futures = [executor.submit(_execute_route_chunk, ch, algorithm) for ch in chunks]
    for fut in futures:
        results.extend(fut.result())

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    qps = (len(queries) / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
    return BatchExecutionReport(
        num_queries=len(queries),
        num_workers=num_workers,
        algorithm=algorithm,
        elapsed_ms=elapsed_ms,
        throughput_qps=qps,
        reachable_count=sum(1 for r in results if r.reachable),
        results=results,
    )


def ingest_incidents_concurrently(
    incidents: List[Incident], current_time_min: float, max_threads: int = 4
) -> List[Tuple[Incident, float]]:
    """
    Concurrently validate and score incoming incident reports using a ThreadPool.
    Returns incidents sorted in descending priority order.

    Time Complexity: O((|I| / T) + |I| log |I|)
    """
    def _score(inc: Incident) -> Tuple[Incident, float]:
        return inc, compute_priority_score(inc, current_time_min)

    with ThreadPoolExecutor(max_workers=max_threads) as pool:
        scored = list(pool.map(_score, incidents))
    scored.sort(key=lambda pair: (-pair[1], pair[0].report_time_min))
    return scored
