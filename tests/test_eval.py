import json
from pathlib import Path

import networkx as nx

from intropath.eval.run import bfs_routes, evaluate, expected_routes
from intropath.graph.paths import find_company_paths, find_paths
from intropath.models import ME

EVAL = Path(__file__).resolve().parents[1] / "data/eval"


def test_offers_use_direction_and_weakest_consent():
    script = {
        "offers": {ME: {"b": 2, "c": 2}, "b": {"a": 1}, "a": {"c": 2}},
        "company_access": {"Demo": {"a": 2}},
    }
    assert expected_routes(script, "company", "Demo") == {("me", "b", "a", "target:company"): 1}


def test_bfs_ties_by_node_id_and_depth():
    graph = nx.Graph([("me", "c"), ("c", "a"), ("me", "b"), ("b", "a")])
    assert bfs_routes(graph, "a", 3, 5) == [("me", "b", "a"), ("me", "c", "a")]
    assert bfs_routes(graph, "a", 1, 5) == []


def test_empty_graph_and_invalid_k(sample_network):
    assert find_company_paths(nx.Graph(), "Demo") == []
    assert find_paths(nx.Graph(), "unknown") == []
    assert sample_network.paths_to_company(" ООО ") == []
    assert sample_network.paths_to_person("ivan-petrov-demo", k=0) == []


def test_evaluation_matches_saved_synthetic_results():
    result = json.loads(json.dumps(evaluate(EVAL)))
    saved = json.loads((EVAL / "results.json").read_text())
    assert result["details"] == saved["details"]
    assert result["queries"] == 26 and result["ranked_queries"] == 21
    for name in ("bfs", "weighted", "weighted_raw"):
        for key in ("nDCG@5", "Precision@3", "MRR@5", "Recall@5", "correct_empty"):
            assert result["summary"][name][key] == saved["summary"][name][key]
        assert result["summary"][name]["correct_empty"] == result["empty_queries"] == 5
        assert result["summary"][name]["avg_ms"] >= 0.0
    iris = next(row for row in result["details"] if row["target"] == "iris")
    assert iris["weighted"]["top5"][0] == ["me", "dia", "iris"]
    assert iris["bfs"]["top5"][0] == ["me", "ada", "iris"]
    assert (
        result["summary"]["weighted"]["Precision@3"]
        > result["summary"]["weighted_raw"]["Precision@3"]
    )
    assert result["summary"]["weighted"]["nDCG@5"] > result["summary"]["bfs"]["nDCG@5"]
