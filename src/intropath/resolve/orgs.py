"""Organization name normalization and LLM-based entity resolution.

`normalize_org` is the deterministic rule-based baseline. `resolve_orgs_with_llm` groups
bilingual variants, abbreviations, legal forms, and subsidiaries (such as "Yandex",
"ООО Яндекс", and "Yandex Cloud") into a canonical organization key mapping.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping

from pydantic import BaseModel, Field

from intropath.llm.client import StructuredLLM

_LEGAL_FORMS = re.compile(
    r"\b(llc|inc|ltd|gmbh|corp|corporation|co|plc|ооо|оао|зао|пао|ао)\b\.?", re.IGNORECASE
)
_NON_WORD = re.compile(r"[^\w]+")

SYSTEM = """You normalize and deduplicate organization and university names from LinkedIn \
profiles and CVs (in Russian and English).
Given a JSON list of organization names, group names that refer to the same organization \
or university:
- bilingual Russian/English variants (e.g. "ООО Ромашка" and "Romashka", "КФУ" and \
"Kazan Federal University", "Райффайзенбанк" and "Raiffeisenbank", "Ланит" and "LANIT");
- abbreviations, legal forms, and clear business divisions/subsidiaries when used as \
employer names (e.g. "Northwind Cloud" -> "Northwind");
- do NOT merge distinct organizations (e.g. "Siemens" vs "Siemensstadt", "Meridian" vs \
"Meridian Health", "МГЮА" vs "МГИМО").
For each group with 2 or more variants, pick one short canonical name and list all variants \
from the input that belong to it."""


class OrgGroup(BaseModel):
    canonical: str
    aliases: list[str] = Field(default_factory=list)


class ResolvedOrgs(BaseModel):
    groups: list[OrgGroup] = Field(default_factory=list)


def normalize_org(name: str) -> str:
    key = _LEGAL_FORMS.sub(" ", name.casefold())
    return _NON_WORD.sub(" ", key).strip()


def canonical_org(name: str, aliases: Mapping[str, str] | None = None) -> str:
    """Return canonical organization key using optional resolved alias mapping."""
    key = normalize_org(name)
    if not key:
        return ""
    if aliases and key in aliases:
        return aliases[key]
    return key


def resolve_orgs_with_llm(
    llm: StructuredLLM,
    raw_names: Iterable[str],
    chunk_size: int = 200,
) -> dict[str, str]:
    """Resolve organization/university variants into a normalized-key alias map."""
    unique_by_key: dict[str, str] = {}
    for name in raw_names:
        key = normalize_org(name)
        if key and key not in unique_by_key:
            unique_by_key[key] = name.strip()

    names = list(unique_by_key.values())
    if len(names) < 2:
        return {}

    mapping: dict[str, str] = {}
    step = max(2, chunk_size)
    for start in range(0, len(names), step):
        batch = names[start : start + step]
        if len(batch) < 2:
            continue
        user_prompt = json.dumps(batch, ensure_ascii=False)
        result = llm.structured(SYSTEM, user_prompt, ResolvedOrgs, task="resolve_orgs")
        for group in result.groups:
            canonical_key = normalize_org(group.canonical)
            if not canonical_key:
                continue
            for alias in group.aliases:
                alias_key = normalize_org(alias)
                if alias_key and alias_key in unique_by_key and alias_key != canonical_key:
                    mapping[alias_key] = canonical_key
    # Resolve transitive chains (e.g. A -> B, B -> C => A -> C) with cycle protection.
    for key in list(mapping):
        seen = {key}
        cur = mapping[key]
        while cur in mapping and cur not in seen:
            seen.add(cur)
            cur = mapping[cur]
        mapping[key] = cur
    return mapping
