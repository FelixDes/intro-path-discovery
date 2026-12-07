"""Facade used by the UI and the CLI: build the network once, then answer path queries."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import date
from pathlib import Path

import networkx as nx
from pydantic import TypeAdapter

from intropath.graph.build import build_graph
from intropath.graph.paths import COMPANY_TARGET, find_company_paths, find_paths
from intropath.ingest import linkedin
from intropath.models import ME, Edge, IntroPath, Person
from intropath.resolve.orgs import normalize_org

log = logging.getLogger(__name__)

_profiles = TypeAdapter(Person | list[Person])


def parse_profiles(text: str) -> list[Person]:
    """Accept a JSON list or the single Person emitted by the extract command."""
    parsed = _profiles.validate_json(text)
    return [parsed] if isinstance(parsed, Person) else parsed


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


class Network:
    def __init__(self, graph: nx.Graph) -> None:
        self.graph = graph

    @classmethod
    def build(
        cls,
        people: Iterable[Person],
        edges: Iterable[Edge],
        profiles: Iterable[Person] = (),
        as_of: date | None = None,
    ) -> Network:
        return cls(build_graph(merge_people(people, profiles), edges, as_of or date.today()))

    @classmethod
    def from_export(
        cls, export_dir: Path, profiles_file: Path | None = None, as_of: date | None = None
    ) -> Network:
        as_of = as_of or date.today()
        people, edges = linkedin.read_export(export_dir, as_of)
        profiles = parse_profiles(profiles_file.read_text("utf-8")) if profiles_file else []
        return cls.build(people, edges, profiles, as_of)

    def labels(self, company: str | None = None) -> dict[str, str]:
        """Node id -> display name; pass the company to label a company query's target."""
        labels = {node: label or node for node, label in self.graph.nodes(data="label")}
        if company:
            labels[COMPANY_TARGET] = company
        return labels

    def people(self) -> list[Person]:
        return [p for _, p in self.graph.nodes(data="person") if p is not None]

    def companies(self) -> list[str]:
        """One display name per normalized organization, for the target picker."""
        names: dict[str, str] = {}
        for person in self.people():
            for pos in person.positions:
                if person.id != ME and (key := normalize_org(pos.org)):
                    names.setdefault(key, pos.org)
        return sorted(names.values())

    def paths_to_person(self, person_id: str, k: int = 5) -> list[IntroPath]:
        paths = find_paths(self.graph, person_id, k=k)
        log.info("person query returned %d paths", len(paths))
        return paths

    def paths_to_company(self, company: str, k: int = 5) -> list[IntroPath]:
        paths = find_company_paths(self.graph, company, k=k)
        log.info("company query returned %d paths", len(paths))
        return paths
