"""Evaluate the production search against a hop-count baseline on scripted offers."""

from __future__ import annotations

import argparse
import json
from collections import deque
from datetime import date
from pathlib import Path
from statistics import mean

import networkx as nx

from intropath.eval.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from intropath.graph.paths import COMPANY_TARGET, company_graph
from intropath.models import ME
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


def evaluate(directory: Path) -> dict:
    script = json.loads((directory / "scenarios.json").read_text("utf-8"))
    folder = directory / script["network"]
    net = Network.from_export(folder, folder / "profiles.json", date.fromisoformat(script["as_of"]))
    results = []
    for kind, targets in [("person", script["people"]), ("company", script["companies"])]:
        for target in targets:
            grades = expected_routes(script, kind, target)
            if kind == "person":
                paths = net.paths_to_person(target)
                baseline = bfs_routes(net.graph, target, 3, 5)
            else:
                paths = net.paths_to_company(target)
                baseline = bfs_routes(company_graph(net.graph, target), COMPANY_TARGET, 4, 5)
            row = {
                "kind": kind,
                "target": target,
                "expected": [
                    {"nodes": path, "grade": grade} for path, grade in sorted(grades.items())
                ],
            }
            for name, ranked in [("weighted", [tuple(p.nodes) for p in paths]), ("bfs", baseline)]:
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
    for name in ("weighted", "bfs"):
        summary[name] = {
            metric: mean(row[name]["metrics"][metric] for row in positive)
            for metric in positive[0][name]["metrics"]
        }
        summary[name]["correct_empty"] = sum(not row[name]["top5"] for row in negative)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/eval"))
    parser.add_argument("--output", type=Path, help="write the full per-query JSON report")
    args = parser.parse_args()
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
