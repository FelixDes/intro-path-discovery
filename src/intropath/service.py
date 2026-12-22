"""Facade used by the UI and the CLI: build the network once, then answer path queries."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from datetime import date
from pathlib import Path

import networkx as nx
from pydantic import TypeAdapter

from intropath.graph.build import build_graph
from intropath.graph.paths import COMPANY_TARGET, find_company_paths, find_paths
from intropath.ingest import linkedin
from intropath.models import ME, Edge, IntroPath, Person
from intropath.resolve.orgs import canonical_org, normalize_org

log = logging.getLogger(__name__)

_profiles = TypeAdapter(Person | list[Person])


def parse_profiles(text: str) -> list[Person]:
    """Accept a JSON list or the single Person emitted by the extract command."""
    parsed = _profiles.validate_json(text)
    items = [parsed] if isinstance(parsed, Person) else parsed
    for person in items:
        if person.id != ME and not linkedin.is_valid_person_id(person.id):
            raise ValueError(f"Некорректный ID профиля: {person.id!r}")
    return items


def merge_people(base: Iterable[Person], enriched: Iterable[Person]) -> list[Person]:
    """Enriched data wins: its dated positions replace the bare "current company" rows."""
    merged = {p.id: p for p in base}
    for p in enriched:
        old = merged.get(p.id)
        if old is None:
            merged[p.id] = p
            continue

        merged[p.id] = old.model_copy(
            update={
                "headline": p.headline or old.headline,
                "positions": p.positions or old.positions,
                "education": p.education or old.education,
                "boards": p.boards or old.boards,
                "publications": (p.publications or old.publications),
            }
        )

    return list(merged.values())


def collect_unique_orgs(people: Iterable[Person]) -> list[str]:
    """Collect distinct raw organization, school, and board names for LLM resolution."""
    seen: dict[str, str] = {}
    for person in people:
        raw_names = [
            *(pos.org for pos in person.positions),
            *(edu.school for edu in person.education),
            *(board.org for board in person.boards),
        ]
        for raw in raw_names:
            key = normalize_org(raw)
            if key and key not in seen:
                seen[key] = raw.strip()
    return list(seen.values())


class Network:
    def __init__(self, graph: nx.Graph, org_aliases: Mapping[str, str] | None = None) -> None:
        self.graph = graph
        self.org_aliases: dict[str, str] = dict(org_aliases or {})

    @classmethod
    def build(
        cls,
        people: Iterable[Person],
        edges: Iterable[Edge],
        profiles: Iterable[Person] = (),
        as_of: date | None = None,
        org_aliases: Mapping[str, str] | None = None,
    ) -> Network:
        return cls(
            build_graph(
                merge_people(people, profiles),
                edges,
                as_of or date.today(),
                org_aliases=org_aliases,
            ),
            org_aliases=org_aliases,
        )

    @classmethod
    def from_export(
        cls,
        export_dir: Path,
        profiles_file: Path | None = None,
        as_of: date | None = None,
        org_aliases: Mapping[str, str] | None = None,
    ) -> Network:
        as_of = as_of or date.today()
        people, edges = linkedin.read_export(export_dir, as_of)
        profiles = parse_profiles(profiles_file.read_text("utf-8-sig")) if profiles_file else []
        return cls.build(people, edges, profiles, as_of, org_aliases=org_aliases)

    def labels(self, company: str | None = None) -> dict[str, str]:
        """Node id -> display name; pass the company to label a company query's target."""
        labels = {node: label or node for node, label in self.graph.nodes(data="label")}
        if company:
            labels[COMPANY_TARGET] = company
        return labels

    def people(self) -> list[Person]:
        return [p for _, p in self.graph.nodes(data="person") if p is not None]

    def unique_orgs(self) -> list[str]:
        """Collect distinct raw organization, school, and board names for LLM resolution."""
        return collect_unique_orgs(self.people())

    def companies(self) -> list[str]:
        """One display name per canonical organization, for the target picker."""
        names: dict[str, str] = {}
        for person in self.people():
            for pos in person.positions:
                if person.id != ME and (key := canonical_org(pos.org, self.org_aliases)):
                    names.setdefault(key, pos.org)
        return sorted(names.values())

    def paths_to_person(
        self, person_id: str, k: int = 5, *, filter_shortcuts: bool = True
    ) -> list[IntroPath]:
        paths = find_paths(self.graph, person_id, k=k, filter_shortcuts=filter_shortcuts)
        log.info("person query returned %d paths", len(paths))
        return paths

    def paths_to_company(
        self,
        company: str,
        k: int = 5,
        *,
        include_former: bool = True,
        role_filter: str | None = None,
        filter_shortcuts: bool = True,
    ) -> list[IntroPath]:
        paths = find_company_paths(
            self.graph,
            company,
            k=k,
            org_aliases=self.org_aliases,
            include_former=include_former,
            role_filter=role_filter,
            filter_shortcuts=filter_shortcuts,
        )
        log.info("company query returned %d paths", len(paths))
        return paths
