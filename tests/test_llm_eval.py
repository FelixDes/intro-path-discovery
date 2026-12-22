"""Tests for LLM evaluation datasets, offline baselines, and multi-graph benchmarks."""

from pathlib import Path

from intropath.enrich.profile_extract import ExtractedBoard, ExtractedPosition, ExtractedProfile
from intropath.eval.llm_eval import run_llm_eval
from intropath.eval.run import run_benchmarks
from intropath.explain import ExplanationJudgeScore, PathExplanation
from intropath.query import ParsedQuery
from intropath.resolve.orgs import OrgGroup, ResolvedOrgs

LLM_EVAL_DIR = Path("data/eval/llm")


def test_llm_eval_offline_baselines_and_dataset_sizes():
    import json

    org_pairs = json.loads((LLM_EVAL_DIR / "org_pairs.json").read_text("utf-8"))
    assert all(" vs " not in p["a"] and " vs " not in p["b"] for p in org_pairs)

    res = run_llm_eval(LLM_EVAL_DIR, llm=None)
    assert res["mode"] == "baseline_only"
    assert res["org_resolution"]["total_pairs"] == 120
    assert res["bilingual_graph_e2e"]["nodes"] == 11
    assert res["query_parsing"]["total_queries"] == 30
    assert res["profile_extraction"]["total_profiles"] == 25
    assert res["explanations"]["total_paths"] == 20
    assert res["org_resolution"]["regex_baseline"]["f1"] < 0.5


def test_llm_eval_with_fake_llm():
    class FakeLLM:
        def structured(self, system, user, schema, *, task):
            if task == "resolve_orgs":
                return ResolvedOrgs(
                    groups=[OrgGroup(canonical="Yandex", aliases=["ООО Яндекс", "Yandex"])]
                )
            if task == "parse_query":
                return ParsedQuery(kind="company", target="Acme")
            if task == "extract_profile":
                return ExtractedProfile(
                    name="Test",
                    positions=[ExtractedPosition(org="Acme", start="2020-04")],
                    education=[],
                    boards=[ExtractedBoard(org="BoardX", start="2021-01")],
                )
            if task == "explain_path":
                return PathExplanation(summary="Acme", intro_request="Hi")
            if task == "judge_explanation":
                return ExplanationJudgeScore(grounding=5, helpfulness=4, tone=5, comment="ok")
            raise AssertionError(f"unexpected task {task}")

    res = run_llm_eval(LLM_EVAL_DIR, llm=FakeLLM())
    assert res["mode"] == "live_llm"
    assert "llm_resolver" in res["org_resolution"]
    assert "llm_weighted" in res["bilingual_graph_e2e"]
    assert "llm_parser" in res["query_parsing"]
    assert "llm_extractor" in res["profile_extraction"]
    assert "llm_explainer" in res["explanations"]


def test_multi_graph_benchmarks_suite():
    suite = run_benchmarks(Path("data/eval"))["benchmarks"]
    assert set(suite) == {
        "cp2_v1",
        "startup_boards",
        "bilingual_aliases_regex",
        "bilingual_aliases_resolved",
        "large_scale_500",
    }
    assert (
        suite["bilingual_aliases_resolved"]["summary"]["weighted"]["Recall@5"]
        > (suite["bilingual_aliases_regex"]["summary"]["weighted"]["Recall@5"])
    )
    assert suite["large_scale_500"]["nodes"] == 500
    assert suite["large_scale_500"]["edges"] >= 1000
