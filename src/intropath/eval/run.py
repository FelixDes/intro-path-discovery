"""Evaluate the production search against CP2 unreranked search and hop-count BFS."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import deque
from datetime import date, timedelta
from pathlib import Path
from statistics import mean

import networkx as nx

from intropath.eval.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from intropath.graph.build import build_graph
from intropath.graph.paths import COMPANY_TARGET, company_graph
from intropath.graph.scoring import connection, messages
from intropath.models import ME, Edge, Education, Person, Position, Publication
from intropath.service import Network

type Route = tuple[str, ...]


def expected_routes(script: dict, kind: str, target: str) -> dict[Route, int]:
    """Enumerate eligible invitations using only the held-out script of offers."""
    grades = {}
    pending = [((ME,), 2)]
    while pending:
        path, grade = pending.pop()
        person = path[-1]
        if kind == "person" and person == target:
            grades[path] = grade
            continue
        if kind == "company" and (access := script["company_access"][target].get(person)):
            grades[(*path, COMPANY_TARGET)] = min(grade, access)
        if len(path) <= 3:
            for contact, offer in script["offers"].get(person, {}).items():
                if contact not in path:
                    pending.append(((*path, contact), min(grade, offer)))
    return grades


def bfs_routes(graph: nx.Graph, target: str, max_hops: int, k: int) -> list[Route]:
    """Enumerate simple paths by length, breaking ties by the tuple of node IDs."""
    if target not in graph or ME not in graph:
        return []
    found = []
    queue = deque([(ME,)])
    while queue and len(found) < k:
        path = queue.popleft()
        if path[-1] == target:
            found.append(path)
        elif len(path) <= max_hops:
            for node in sorted(graph[path[-1]]):
                if node not in path:
                    queue.append((*path, node))
    return found


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return ordered[idx]


def _evaluate_network(
    net: Network,
    script: dict,
    org_aliases: dict[str, str] | None = None,
) -> dict:
    results = []
    timings: dict[str, list[float]] = {"weighted": [], "weighted_raw": [], "bfs": []}

    for kind, targets in [("person", script["people"]), ("company", script["companies"])]:
        for target in targets:
            grades = expected_routes(script, kind, target)
            if kind == "person":
                t0 = time.perf_counter()
                paths = net.paths_to_person(target)
                timings["weighted"].append((time.perf_counter() - t0) * 1000)

                t0 = time.perf_counter()
                raw_paths = net.paths_to_person(target, filter_shortcuts=False)
                timings["weighted_raw"].append((time.perf_counter() - t0) * 1000)

                t0 = time.perf_counter()
                baseline = bfs_routes(net.graph, target, 3, 5)
                timings["bfs"].append((time.perf_counter() - t0) * 1000)
            else:
                t0 = time.perf_counter()
                paths = net.paths_to_company(target)
                timings["weighted"].append((time.perf_counter() - t0) * 1000)

                t0 = time.perf_counter()
                raw_paths = net.paths_to_company(target, filter_shortcuts=False)
                timings["weighted_raw"].append((time.perf_counter() - t0) * 1000)

                t0 = time.perf_counter()
                baseline = bfs_routes(
                    company_graph(net.graph, target, org_aliases=org_aliases),
                    COMPANY_TARGET,
                    4,
                    5,
                )
                timings["bfs"].append((time.perf_counter() - t0) * 1000)

            row = {
                "kind": kind,
                "target": target,
                "expected": [
                    {"nodes": path, "grade": grade} for path, grade in sorted(grades.items())
                ],
            }
            for name, ranked in [
                ("weighted", [tuple(p.nodes) for p in paths]),
                ("weighted_raw", [tuple(p.nodes) for p in raw_paths]),
                ("bfs", baseline),
            ]:
                row[name] = {
                    "top5": ranked,
                    "metrics": {
                        "nDCG@5": ndcg_at_k(ranked, grades, 5),
                        "Precision@3": precision_at_k(ranked, grades, 3),
                        "MRR@5": reciprocal_rank(ranked, grades),
                        "Recall@5": recall_at_k(ranked, grades, 5),
                    }
                    if grades
                    else None,
                }
            results.append(row)

    positive = [row for row in results if row["expected"]]
    negative = [row for row in results if not row["expected"]]
    summary = {}
    for name in ("weighted", "weighted_raw", "bfs"):
        if positive:
            summary[name] = {
                metric: mean(row[name]["metrics"][metric] for row in positive)
                for metric in positive[0][name]["metrics"]
            }
        else:
            summary[name] = {
                metric: 0.0 for metric in ("nDCG@5", "Precision@3", "MRR@5", "Recall@5")
            }
        summary[name]["correct_empty"] = sum(not row[name]["top5"] for row in negative)
        summary[name]["avg_ms"] = round(mean(timings[name]), 3)
        summary[name]["p50_ms"] = round(_percentile(timings[name], 0.50), 3)
        summary[name]["p95_ms"] = round(_percentile(timings[name], 0.95), 3)

    return {
        "version": script["version"],
        "as_of": script["as_of"],
        "nodes": len(net.graph),
        "edges": net.graph.number_of_edges(),
        "queries": len(results),
        "ranked_queries": len(positive),
        "empty_queries": len(negative),
        "summary": summary,
        "interpretation": "Макросредние по запросам с допустимыми "
        "цепочками условного знакомства. Переносимость на реальные сети не измерялась.",
        "details": results,
    }


def evaluate(directory: Path, org_aliases: dict[str, str] | None = None) -> dict:
    script = json.loads((directory / "scenarios.json").read_text("utf-8"))
    folder = directory / script["network"]
    aliases = org_aliases if org_aliases is not None else script.get("org_aliases")
    net = Network.from_export(
        folder,
        folder / "profiles.json",
        date.fromisoformat(script["as_of"]),
        org_aliases=aliases,
    )
    return _evaluate_network(net, script, org_aliases=aliases)


def evaluate_large_scale(n_nodes: int = 500, seed: int = 42) -> dict:
    """Benchmark ranking and latency on a deterministic synthetic 500-node graph."""
    rng = random.Random(seed)
    as_of = date(2026, 12, 7)
    person_count = n_nodes - 1
    # Reserve last node (p498) as isolated for negative queries.
    active_ids = [f"p{i:03d}" for i in range(person_count - 1)]
    people_ids = [*active_ids, f"p{person_count - 1:03d}"]

    people_positions: dict[str, list[Position]] = {pid: [] for pid in people_ids}
    people_edu: dict[str, list[Education]] = {pid: [] for pid in people_ids}
    people_pubs: dict[str, list[Publication]] = {pid: [] for pid in people_ids}
    edges: list[Edge] = []

    offers: dict[str, dict[str, int]] = {ME: {}}
    direct_count = 35
    warm_direct = active_ids[:15]
    cold_direct = active_ids[15:direct_count]

    for pid in warm_direct:
        edges.append(Edge(a=ME, b=pid, signal=connection(date(2023, 1, 1))))
        edges.append(
            Edge(
                a=ME,
                b=pid,
                signal=messages(
                    rng.randint(15, 35), as_of - timedelta(days=rng.randint(5, 60)), as_of
                ),
            )
        )
        offers[ME][pid] = 2

    for pid in cold_direct:
        edges.append(Edge(a=ME, b=pid, signal=connection(date(2019, 1, 1))))
        # Cold 1st-degree connections do not spontaneously offer warm intros.

    # Plant warm company/colleague clusters and school-only bridges.
    num_orgs = 60
    company_access: dict[str, dict[str, int]] = {}
    for org_idx in range(num_orgs):
        org_name = f"ScaleOrg-{org_idx:02d}"
        # Anchor warm orgs to at least one warm direct contact so 2-3 hop intros exist.
        if org_idx < 25:
            anchor = warm_direct[org_idx % len(warm_direct)]
            others = rng.sample([p for p in active_ids if p != anchor], rng.randint(5, 9))
            members = [anchor, *others]
        else:
            members = rng.sample(active_ids, rng.randint(5, 9))

        for m_idx, pid in enumerate(members):
            is_current = m_idx < max(2, len(members) // 2)
            start = date(2020 + (m_idx % 2), 1, 1)
            end = None if is_current else date(2024, 6, 1)
            people_positions[pid].append(
                Position(org=org_name, title="Engineer", start=start, end=end)
            )
            if is_current:
                company_access.setdefault(org_name, {})[pid] = 2
        if org_idx < 25:
            for u in members:
                for v in members:
                    if u != v:
                        offers.setdefault(u, {})[v] = 2

    for school_idx in range(20):
        school_name = f"ScaleUniv-{school_idx:02d}"
        alumni = rng.sample(active_ids, rng.randint(6, 10))
        for pid in alumni:
            people_edu[pid].append(Education(school=school_name, start_year=2016, end_year=2020))

    for pub_idx in range(15):
        coauthors = rng.sample(active_ids, 4)
        for pid in coauthors:
            people_pubs[pid].append(
                Publication(
                    work_id=f"doi:10.9999/scale-{pub_idx}", title=f"Paper {pub_idx}", year=2025
                )
            )
        for u in coauthors:
            for v in coauthors:
                if u != v:
                    offers.setdefault(u, {})[v] = 2

    people = [
        Person(
            id=pid,
            name=f"Person {pid}",
            positions=people_positions[pid],
            education=people_edu[pid],
            publications=people_pubs[pid],
        )
        for pid in people_ids
    ]
    net = Network(build_graph(people, edges, as_of))

    reachable_people = sorted(
        {
            dst
            for mid in offers[ME]
            for dst in offers.get(mid, {})
            if dst != ME and dst not in offers[ME]
        }
    )
    query_people = reachable_people[:18] + [f"p{person_count - 1:03d}", "unknown-scale-person"]
    reachable_companies = [
        f"ScaleOrg-{i:02d}"
        for i in range(25)
        if expected_routes(
            {"offers": offers, "company_access": company_access}, "company", f"ScaleOrg-{i:02d}"
        )
    ]
    query_companies = reachable_companies[:9] + ["MissingScaleCorp"]

    script = {
        "version": f"cp3-large-scale-{n_nodes}",
        "as_of": as_of.isoformat(),
        "offers": offers,
        "company_access": {**company_access, "MissingScaleCorp": {}},
        "people": query_people,
        "companies": query_companies,
    }
    return _evaluate_network(net, script)


def run_benchmarks(base_dir: Path = Path("data/eval")) -> dict:
    """Run all synthetic benchmarks including multi-graph ranking, aliases, and 500-node latency."""
    cp2 = evaluate(base_dir)
    startup = evaluate(base_dir / "benchmarks" / "startup_boards")
    bilingual_regex = evaluate(base_dir / "benchmarks" / "bilingual_aliases", org_aliases={})
    bilingual_resolved = evaluate(base_dir / "benchmarks" / "bilingual_aliases")
    large = evaluate_large_scale(n_nodes=500, seed=42)

    benchmarks = {
        "cp2_v1": cp2,
        "startup_boards": startup,
        "bilingual_aliases_regex": bilingual_regex,
        "bilingual_aliases_resolved": bilingual_resolved,
        "large_scale_500": large,
    }
    return {
        "benchmarks": {
            name: {k: v for k, v in res.items() if k != "details"}
            for name, res in benchmarks.items()
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/eval"))
    parser.add_argument("--output", type=Path, help="write the full per-query JSON report")
    parser.add_argument(
        "--suite",
        action="store_true",
        help="run the full multi-graph benchmark suite (cp2-v1, startup_boards, aliases, 500-node)",
    )
    args = parser.parse_args()
    if args.suite:
        result = run_benchmarks(args.data)
        if args.output:
            args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", "utf-8")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    result = evaluate(args.data)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "details"}, indent=2, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
