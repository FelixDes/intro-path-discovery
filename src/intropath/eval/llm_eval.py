"""Offline baseline and live LLM evaluation suite for all LLM pipeline stages."""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import mean

from intropath.config import Settings
from intropath.enrich.profile_extract import extract_profile
from intropath.eval.run import evaluate as evaluate_graph
from intropath.explain import explain_path, judge_explanation, path_rationale, verify_explanation
from intropath.graph.paths import _matches_role
from intropath.llm.client import LLMClient, StructuredLLM
from intropath.models import ME, IntroPath, Person
from intropath.query import parse_query
from intropath.resolve.orgs import canonical_org, normalize_org, resolve_orgs_with_llm
from intropath.service import Network


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _score_org_pairs(
    pairs: list[dict],
    aliases: dict[str, str] | None = None,
) -> dict:
    tp = fp = fn = tn = 0
    by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
    errors: list[dict] = []

    for row in pairs:
        pred = canonical_org(row["a"], aliases) == canonical_org(row["b"], aliases)
        gold = bool(row["same"])
        cat = row.get("category", "other")
        by_cat[cat]["total"] += 1
        if pred == gold:
            by_cat[cat]["correct"] += 1
        if pred and gold:
            tp += 1
        elif pred and not gold:
            fp += 1
            if len(errors) < 10:
                errors.append({"type": "FP", **row})
        elif not pred and gold:
            fn += 1
            if len(errors) < 10:
                errors.append({"type": "FN", **row})
        else:
            tn += 1

    metrics = _prf(tp, fp, fn)
    metrics["accuracy"] = round((tp + tn) / len(pairs), 4) if pairs else 0.0
    metrics["by_category"] = {
        cat: round(counts["correct"] / counts["total"], 4) for cat, counts in sorted(by_cat.items())
    }
    metrics["errors_sample"] = errors
    return metrics


def eval_org_pairs(pairs: list[dict], llm: StructuredLLM | None = None) -> dict:
    out: dict = {
        "total_pairs": len(pairs),
        "positive_pairs": sum(bool(p["same"]) for p in pairs),
        "negative_pairs": sum(not p["same"] for p in pairs),
        "regex_baseline": _score_org_pairs(pairs, aliases=None),
    }
    if llm is not None:
        all_names = sorted({name for row in pairs for name in (row["a"], row["b"])})
        random.Random(42).shuffle(all_names)
        t0 = time.perf_counter()
        aliases = resolve_orgs_with_llm(llm, all_names, chunk_size=250)
        elapsed_s = round(time.perf_counter() - t0, 3)
        scored = _score_org_pairs(pairs, aliases=aliases)
        scored["elapsed_s"] = elapsed_s
        scored["resolved_alias_count"] = len(aliases)
        out["llm_resolver"] = scored
    return out


def _exact_query_baseline(
    query: str,
    companies: list[str],
    people: list[dict[str, str]],
) -> tuple[str, str | None, str | None, bool]:
    q = query.strip().casefold()
    for comp in companies:
        if comp.casefold() == q:
            return ("company", comp, None, True)
    for person in people:
        if person["id"].casefold() == q or person["name"].casefold() == q:
            return ("person", person["id"], None, True)
    return ("unknown", None, None, True)


def eval_queries(data: dict, llm: StructuredLLM | None = None) -> dict:
    companies: list[str] = data["companies"]
    people: list[dict[str, str]] = data["people"]
    cases: list[dict] = data["cases"]

    def _role_compatible(pred_role: str | None, gold_role: str | None) -> bool:
        p = (pred_role or "").strip().casefold()
        g = (gold_role or "").strip().casefold()
        if p == g:
            return True
        if not p or not g:
            return False
        # Align with production _matches_role semantics: predicted filter must match the gold role.
        return _matches_role(g, None, p)

    def score(preds: list[tuple[str, str | None, str | None, bool]]) -> dict:
        intent_ok = target_ok = role_ok = role_compat_ok = former_ok = all_ok = 0
        errors: list[dict] = []
        for case, (kind, target, role, inc_former) in zip(cases, preds, strict=True):
            g_kind = case["kind"]
            g_target = case["target"]
            g_role = case["role_filter"]
            g_former = case["include_former"]
            ok_i = kind == g_kind
            ok_t = (target or "").casefold() == (g_target or "").casefold()
            ok_r = (role or "").casefold() == (g_role or "").casefold()
            ok_rc = _role_compatible(role, g_role)
            ok_f = inc_former == g_former
            intent_ok += ok_i
            target_ok += ok_t
            role_ok += ok_r
            role_compat_ok += ok_rc
            former_ok += ok_f
            if ok_i and ok_t and ok_r and ok_f:
                all_ok += 1
            elif len(errors) < 10:
                errors.append(
                    {
                        "query": case["query"],
                        "expected": {
                            "kind": g_kind,
                            "target": g_target,
                            "role_filter": g_role,
                            "include_former": g_former,
                        },
                        "predicted": {
                            "kind": kind,
                            "target": target,
                            "role_filter": role,
                            "include_former": inc_former,
                        },
                    }
                )
        n = len(cases) or 1
        return {
            "intent_accuracy": round(intent_ok / n, 4),
            "target_accuracy": round(target_ok / n, 4),
            "role_accuracy": round(role_ok / n, 4),
            "role_compatible_accuracy": round(role_compat_ok / n, 4),
            "include_former_accuracy": round(former_ok / n, 4),
            "exact_match_all": round(all_ok / n, 4),
            "errors_sample": errors,
        }

    baseline_preds = [_exact_query_baseline(c["query"], companies, people) for c in cases]
    out: dict = {
        "total_queries": len(cases),
        "exact_match_baseline": score(baseline_preds),
    }

    if llm is not None:
        known_people = [(p["id"], p["name"]) for p in people]
        llm_preds = []
        t0 = time.perf_counter()
        for case in cases:
            parsed = parse_query(llm, case["query"], companies, known_people)
            llm_preds.append(
                (parsed.kind, parsed.target, parsed.role_filter, parsed.include_former)
            )
        llm_res = score(llm_preds)
        llm_res["elapsed_s"] = round(time.perf_counter() - t0, 3)
        out["llm_parser"] = llm_res
    return out


def _title_match(pred_title: str | None, gold_title: str | None) -> bool:
    if not gold_title:
        return True
    if not pred_title:
        return False
    p_toks = set(re.findall(r"[^\W_]+", pred_title.casefold()))
    g_toks = set(re.findall(r"[^\W_]+", gold_title.casefold()))
    if not g_toks:
        return True
    return len(p_toks & g_toks) / len(g_toks) >= 0.5


def _greedy_match_items(pred_items, gold_items, key_fn, tie_fn):
    """Greedily pair predicted and gold items with matching org/school keys."""
    used: set[int] = set()
    pairs = []
    unmatched_gold = []
    for g in gold_items:
        gk = key_fn(g)
        cands = [
            (idx, p) for idx, p in enumerate(pred_items) if idx not in used and key_fn(p) == gk
        ]
        if not cands:
            unmatched_gold.append(g)
            continue
        best_idx, best_p = max(cands, key=lambda item: tie_fn(item[1], g))
        used.add(best_idx)
        pairs.append((best_p, g))
    unmatched_pred = [p for idx, p in enumerate(pred_items) if idx not in used]
    return pairs, unmatched_pred, unmatched_gold


def eval_profiles(cases: list[dict], llm: StructuredLLM | None = None) -> dict:
    total_pos = sum(len(c["gold"]["positions"]) for c in cases)
    total_edu = sum(len(c["gold"]["education"]) for c in cases)
    total_boards = sum(len(c["gold"]["boards"]) for c in cases)
    out: dict = {
        "total_profiles": len(cases),
        "gold_positions": total_pos,
        "gold_education": total_edu,
        "gold_boards": total_boards,
    }
    if llm is None:
        return out

    pos_tp = pos_fp = pos_fn = 0
    edu_tp = edu_fp = edu_fn = 0
    brd_tp = brd_fp = brd_fn = 0
    start_year_hits = start_year_total = 0
    start_month_hits = start_month_total = 0
    end_year_hits = end_year_total = 0
    title_hits = title_total = 0
    edu_year_hits = edu_year_total = 0
    board_date_hits = board_date_total = 0
    errors: list[dict] = []

    t0 = time.perf_counter()
    for case in cases:
        gold = Person.model_validate(case["gold"])
        pred = extract_profile(llm, case["text"], case["id"])

        pos_pairs, pos_un_p, pos_un_g = _greedy_match_items(
            pred.positions,
            gold.positions,
            lambda p: normalize_org(p.org),
            lambda pp, gp: (
                int(
                    pp.start is not None and gp.start is not None and pp.start.year == gp.start.year
                ),
                int(_title_match(pp.title, gp.title)),
            ),
        )
        pos_tp += len(pos_pairs)
        pos_fp += len(pos_un_p)
        pos_fn += len(pos_un_g)

        edu_pairs, edu_un_p, edu_un_g = _greedy_match_items(
            pred.education,
            gold.education,
            lambda e: normalize_org(e.school),
            lambda pe, ge: (int(pe.start_year == ge.start_year),),
        )
        edu_tp += len(edu_pairs)
        edu_fp += len(edu_un_p)
        edu_fn += len(edu_un_g)

        brd_pairs, brd_un_p, brd_un_g = _greedy_match_items(
            pred.boards,
            gold.boards,
            lambda b: normalize_org(b.org),
            lambda pb, gb: (
                int(
                    pb.start is not None and gb.start is not None and pb.start.year == gb.start.year
                ),
            ),
        )
        brd_tp += len(brd_pairs)
        brd_fp += len(brd_un_p)
        brd_fn += len(brd_un_g)

        case_date_or_title_err = False
        for pp, gp in pos_pairs:
            if gp.title:
                title_total += 1
                if _title_match(pp.title, gp.title):
                    title_hits += 1
                else:
                    case_date_or_title_err = True
            if gp.start is not None:
                start_year_total += 1
                start_month_total += 1
                if pp.start is not None and pp.start.year == gp.start.year:
                    start_year_hits += 1
                else:
                    case_date_or_title_err = True
                if pp.start == gp.start:
                    start_month_hits += 1
                else:
                    case_date_or_title_err = True
            if gp.end is not None or gp.start is not None:
                end_year_total += 1
                if (pp.end is None and gp.end is None) or (
                    pp.end is not None and gp.end is not None and pp.end.year == gp.end.year
                ):
                    end_year_hits += 1
                else:
                    case_date_or_title_err = True

        for pe, ge in edu_pairs:
            if ge.start_year is not None or ge.end_year is not None:
                edu_year_total += 1
                if pe.start_year == ge.start_year and pe.end_year == ge.end_year:
                    edu_year_hits += 1
                else:
                    case_date_or_title_err = True

        for pb, gb in brd_pairs:
            if gb.start is not None:
                board_date_total += 1
                if pb.start == gb.start and (
                    (pb.end is None and gb.end is None)
                    or (pb.end is not None and gb.end is not None and pb.end.year == gb.end.year)
                ):
                    board_date_hits += 1
                else:
                    case_date_or_title_err = True

        if (
            pos_un_p
            or pos_un_g
            or edu_un_p
            or edu_un_g
            or brd_un_p
            or brd_un_g
            or case_date_or_title_err
        ) and len(errors) < 8:
            errors.append(
                {
                    "id": case["id"],
                    "pred_positions": [
                        {
                            "org": p.org,
                            "title": p.title,
                            "start": p.start.isoformat() if p.start else None,
                            "end": p.end.isoformat() if p.end else None,
                        }
                        for p in pred.positions
                    ],
                    "gold_positions": [
                        {
                            "org": p.org,
                            "title": p.title,
                            "start": p.start.isoformat() if p.start else None,
                            "end": p.end.isoformat() if p.end else None,
                        }
                        for p in gold.positions
                    ],
                    "pred_education": [e.model_dump(mode="json") for e in pred.education],
                    "gold_education": [e.model_dump(mode="json") for e in gold.education],
                    "pred_boards": [b.model_dump(mode="json") for b in pred.boards],
                    "gold_boards": [b.model_dump(mode="json") for b in gold.boards],
                }
            )

    out["llm_extractor"] = {
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "positions": _prf(pos_tp, pos_fp, pos_fn),
        "education": _prf(edu_tp, edu_fp, edu_fn),
        "boards": _prf(brd_tp, brd_fp, brd_fn),
        "title_accuracy": round(title_hits / title_total, 4) if title_total else 0.0,
        "start_year_accuracy": round(start_year_hits / start_year_total, 4)
        if start_year_total
        else 0.0,
        "start_month_accuracy": round(start_month_hits / start_month_total, 4)
        if start_month_total
        else 0.0,
        "end_year_accuracy": round(end_year_hits / end_year_total, 4) if end_year_total else 0.0,
        "education_year_accuracy": round(edu_year_hits / edu_year_total, 4)
        if edu_year_total
        else 0.0,
        "board_date_accuracy": round(board_date_hits / board_date_total, 4)
        if board_date_total
        else 0.0,
        "errors_sample": errors,
    }
    return out


def collect_sample_paths(
    limit: int = 20,
    data_root: Path | None = None,
) -> list[tuple[IntroPath, dict[str, str]]]:
    """Collect diverse paths from sample and cp2-v1 networks for explanation evaluation."""
    items: list[tuple[IntroPath, dict[str, str]]] = []
    as_of = date(2026, 12, 7)
    root = data_root or (Path(__file__).resolve().parents[3] / "data")

    sample_dir = root / "sample"
    sample_net = Network.from_export(sample_dir, sample_dir / "profiles.json", as_of)
    for company in sample_net.companies()[:3]:
        labels = sample_net.labels(company=company)
        for path in sample_net.paths_to_company(company, k=2):
            items.append((path, labels))
            if len(items) >= limit:
                return items

    eval_net_dir = root / "eval" / "network"
    eval_net = Network.from_export(eval_net_dir, eval_net_dir / "profiles.json", as_of)
    eval_labels = eval_net.labels()
    for person in eval_net.people():
        if person.id == ME:
            continue
        for path in eval_net.paths_to_person(person.id, k=2):
            items.append((path, eval_labels))
            if len(items) >= limit:
                return items
    return items[:limit]


def eval_explanations(llm: StructuredLLM | None = None, limit: int = 20) -> dict:
    paths = collect_sample_paths(limit=limit)
    out: dict = {
        "total_paths": len(paths),
        "template_rationale_nonempty": sum(bool(path_rationale(p, lbls)) for p, lbls in paths),
    }
    if llm is None:
        return out

    grounded_ok = 0
    ratios: list[float] = []
    judge_scores: list[tuple[int, int, int]] = []
    errors: list[dict] = []

    t0 = time.perf_counter()
    for idx, (path, labels) in enumerate(paths):
        explanation = explain_path(llm, path, labels)
        report = verify_explanation(explanation, path, labels)
        judge = judge_explanation(llm, explanation, path, labels)
        ratios.append(report.grounded_ratio)
        judge_scores.append((judge.grounding, judge.helpfulness, judge.tone))
        if report.is_grounded:
            grounded_ok += 1
        elif len(errors) < 8:
            errors.append(
                {
                    "path_index": idx,
                    "chain": [labels.get(n, n) for n in path.nodes],
                    "unsupported_claims": report.unsupported_claims,
                }
            )

    n = len(paths) or 1
    out["llm_explainer"] = {
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "grounded_paths_rate": round(grounded_ok / n, 4),
        "avg_grounded_ratio": round(mean(ratios), 4) if ratios else 0.0,
        "judge_avg_grounding": round(mean(s[0] for s in judge_scores), 3) if judge_scores else 0.0,
        "judge_avg_helpfulness": round(mean(s[1] for s in judge_scores), 3)
        if judge_scores
        else 0.0,
        "judge_avg_tone": round(mean(s[2] for s in judge_scores), 3) if judge_scores else 0.0,
        "judge_note": (
            "Self-judge (same model as generator); paired with deterministic verify_explanation."
        ),
        "errors_sample": errors,
    }
    return out


def eval_bilingual_graph_e2e(
    llm: StructuredLLM | None,
    benchmark_dir: Path = Path("data/eval/benchmarks/bilingual_aliases"),
) -> dict:
    """Measure real LLM org resolution end-to-end on the bilingual graph benchmark."""
    regex_res = evaluate_graph(benchmark_dir, org_aliases={})
    out: dict = {
        "nodes": regex_res["nodes"],
        "regex_edges": regex_res["edges"],
        "regex_weighted": regex_res["summary"]["weighted"],
    }
    if llm is None:
        return out

    script = json.loads((benchmark_dir / "scenarios.json").read_text("utf-8"))
    net_dir = benchmark_dir / script["network"]
    raw_net = Network.from_export(
        net_dir, net_dir / "profiles.json", date.fromisoformat(script["as_of"])
    )
    llm_aliases = resolve_orgs_with_llm(llm, raw_net.unique_orgs())
    resolved_res = evaluate_graph(benchmark_dir, org_aliases=llm_aliases)
    out["llm_edges"] = resolved_res["edges"]
    out["llm_alias_count"] = len(llm_aliases)
    out["llm_weighted"] = resolved_res["summary"]["weighted"]
    return out


def summarize_trace(trace_file: Path | None, start_line: int = 0) -> dict | None:
    if trace_file is None or not trace_file.exists():
        return None
    lines = [line for line in trace_file.read_text("utf-8").splitlines() if line]
    records = [json.loads(line) for line in lines[start_line:]]
    if not records:
        return None
    latencies = [float(r["latency_s"]) for r in records if "latency_s" in r]
    prompt_toks = sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in records)
    comp_toks = sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in records)
    return {
        "total_calls": len(records),
        "ok_calls": sum(r.get("status", "ok") == "ok" for r in records),
        "error_calls": sum(r.get("status") != "ok" for r in records),
        "avg_latency_s": round(mean(latencies), 3) if latencies else 0.0,
        "total_prompt_tokens": prompt_toks,
        "total_completion_tokens": comp_toks,
    }


def run_llm_eval(
    data_dir: Path = Path("data/eval/llm"),
    *,
    llm: StructuredLLM | None = None,
    trace_file: Path | None = None,
) -> dict:
    start_line = 0
    if trace_file is not None and trace_file.exists():
        start_line = sum(1 for line in trace_file.read_text("utf-8").splitlines() if line)

    profiles = json.loads((data_dir / "profiles.json").read_text("utf-8"))
    org_pairs = json.loads((data_dir / "org_pairs.json").read_text("utf-8"))
    queries = json.loads((data_dir / "queries.json").read_text("utf-8"))

    result = {
        "mode": "baseline_only" if llm is None else "live_llm",
        "model": getattr(llm, "model", None) if llm is not None else None,
        "org_resolution": eval_org_pairs(org_pairs, llm=llm),
        "bilingual_graph_e2e": eval_bilingual_graph_e2e(
            llm,
            benchmark_dir=data_dir.parent / "benchmarks" / "bilingual_aliases",
        ),
        "query_parsing": eval_queries(queries, llm=llm),
        "profile_extraction": eval_profiles(profiles, llm=llm),
        "explanations": eval_explanations(llm=llm, limit=20),
    }
    if trace_summary := summarize_trace(trace_file, start_line=start_line):
        result["trace_summary"] = trace_summary
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/eval/llm"))
    parser.add_argument("--baseline-only", action="store_true", help="run offline baselines only")
    parser.add_argument("--output", type=Path, help="write JSON evaluation report")
    args = parser.parse_args()

    settings = Settings()
    llm = None if args.baseline_only else LLMClient(settings)
    result = run_llm_eval(
        args.data,
        llm=llm,
        trace_file=None if args.baseline_only else settings.llm_trace_file,
    )
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
