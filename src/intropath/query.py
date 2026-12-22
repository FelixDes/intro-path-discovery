"""Parse free-form Russian/English introduction requests into structured search targets."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from intropath.explain import _translit
from intropath.llm.client import StructuredLLM
from intropath.resolve.orgs import normalize_org

SYSTEM = """You convert a user's free-form introduction search request (in Russian or \
English) into a structured query against their contact network.
You receive:
- `query`: the user's request, e.g. "нужен бэкенд-разработчик из Northwind" or "connect me with \
Jane Doe";
- `companies`: known company names in the network;
- `people`: known contacts as {id, name}.

Rules:
- Set `kind` to "company" if the user targets a company/organization (even with a role \
hint like "CFO in Contoso" or "разработчик из Vortex"), "person" if the user asks for a \
specific person, or "unknown" if no target company or person can be identified.
- For "person", put the matching `id` from `people` into `target` when available.
- For "company", prefer the matching name from `companies` (or the mentioned company name).
- Put the single shortest core domain or role keyword into `role_filter` (in English or \
matching language, e.g. "Backend", "Design", "Data"), dropping generic modifiers like \
"engineer", "developer", "specialist", "team", "инженер", "команда", "head of", "vp", "lead" \
whenever a more specific domain is present. Keep an executive title like "CFO" or "CEO" only \
when explicitly requested, or keep a generic role like "Engineer" only when no domain is \
given. Return null if no role is requested.
- Set `include_former` to false ONLY if the user explicitly asks for current employees only \
("только текущие", "currently working", "who works there now"). Default is true."""


class ParsedQuery(BaseModel):
    kind: Literal["company", "person", "unknown"]
    target: str | None = None
    role_filter: str | None = None
    include_former: bool = True
    reasoning: str = Field(default="")


def _resolve_person_id(target: str | None, known_people: Sequence[tuple[str, str]]) -> str | None:
    if not target:
        return None
    cleaned = target.strip()
    folded = cleaned.casefold()
    for pid, _ in known_people:
        if pid.casefold() == folded:
            return pid
    for pid, name in known_people:
        if name.strip().casefold() == folded:
            return pid
    return cleaned


def _resolve_company_name(target: str | None, known_companies: Sequence[str]) -> str | None:
    if not target:
        return None
    cleaned = target.strip()
    norm_target = normalize_org(cleaned)
    for company in known_companies:
        if company.strip().casefold() == cleaned.casefold():
            return company
    if norm_target:
        for company in known_companies:
            if normalize_org(company) == norm_target:
                return company
    return cleaned


def _top_relevant[T](items: Sequence[T], query: str, key_fn, limit: int = 200) -> list[T]:
    if len(items) <= limit:
        return list(items)
    raw_tokens = [tok for tok in re.findall(r"[^\W_]+", query.casefold()) if len(tok) >= 2]
    if not raw_tokens:
        return list(items)[:limit]
    q_tokens = [(tok, _translit(tok)) for tok in raw_tokens]

    def score(item: T) -> tuple[int, int]:
        hay = key_fn(item).casefold()
        hay_lat = _translit(hay)
        hits = 0
        for tok, tok_lat in q_tokens:
            prefix = tok[:3] if len(tok) >= 3 else tok
            prefix_lat = tok_lat[:3] if len(tok_lat) >= 3 else tok_lat
            if prefix in hay or prefix_lat in hay_lat:
                hits += 1
        return (-hits, len(hay))

    return sorted(items, key=score)[:limit]


def parse_query(
    llm: StructuredLLM,
    query: str,
    known_companies: Sequence[str],
    known_people: Sequence[tuple[str, str]],
) -> ParsedQuery:
    """Parse a free-form target request using the LLM and match IDs deterministically."""
    if not query.strip():
        return ParsedQuery(kind="unknown", reasoning="Пустой запрос.")

    companies = _top_relevant(known_companies, query, lambda c: c)
    people = _top_relevant(known_people, query, lambda p: f"{p[0]} {p[1]}")
    payload = {
        "query": query.strip(),
        "companies": companies,
        "people": [{"id": pid, "name": name} for pid, name in people],
    }
    parsed = llm.structured(
        SYSTEM,
        json.dumps(payload, ensure_ascii=False),
        ParsedQuery,
        task="parse_query",
    )
    if parsed.kind == "person":
        return parsed.model_copy(update={"target": _resolve_person_id(parsed.target, known_people)})
    if parsed.kind == "company":
        return parsed.model_copy(
            update={"target": _resolve_company_name(parsed.target, known_companies)}
        )
    return parsed
