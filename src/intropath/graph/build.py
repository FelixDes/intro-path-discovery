"""Assemble the intro graph: people are nodes, edges carry the signals between them."""

from __future__ import annotations

import itertools
import logging
import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from datetime import date

import networkx as nx

from intropath.graph import scoring
from intropath.models import ME, Edge, Education, Person, Position, Signal
from intropath.resolve.orgs import normalize_org

log = logging.getLogger(__name__)


def add_signal(graph: nx.Graph, edge: Edge) -> None:
    if not graph.has_edge(edge.a, edge.b):
        graph.add_edge(edge.a, edge.b, signals=[])
    data = graph.edges[edge.a, edge.b]
    data["signals"].append(edge.signal)
    data["strength"] = scoring.combine(data["signals"])
    # Path strength is the product of edge strengths, so the strongest path is the
    # shortest one under cost = -log(strength).
    data["cost"] = -math.log(max(data["strength"], 1e-9))


def build_graph(people: Iterable[Person], edges: Iterable[Edge], as_of: date) -> nx.Graph:
    people = list(people)
    graph = nx.Graph()
    graph.add_node(ME, label="You")
    for p in people:
        # The user's own profile may come in with id ME; it keeps the "You" label.
        graph.add_node(p.id, label="You" if p.id == ME else p.name, person=p)
    for edge in itertools.chain(edges, colleague_edges(people, as_of), classmate_edges(people)):
        add_signal(graph, edge)
    log.info("graph built: %d nodes, %d edges", graph.number_of_nodes(), graph.number_of_edges())
    return graph


def overlap_months(p: Position, q: Position, as_of: date) -> int | None:
    """Months two positions overlapped; None when both are current but undated."""
    if p.start is None or q.start is None:
        return None if p.is_current and q.is_current else 0
    start = max(p.start, q.start)
    end = min(p.end or as_of, q.end or as_of)
    return max(0, (end.year - start.year) * 12 + end.month - start.month)


def colleague_edges(people: list[Person], as_of: date) -> Iterator[Edge]:
    by_org: dict[str, list[tuple[Person, Position]]] = defaultdict(list)
    for person in people:
        for pos in person.positions:
            by_org[normalize_org(pos.org)].append((person, pos))

    # One signal per pair and organization, even if someone held several positions there.
    best: dict[tuple[str, str, str], Signal] = {}
    for key, staff in by_org.items():
        for (a, pa), (b, pb) in itertools.combinations(staff, 2):
            months = overlap_months(pa, pb, as_of)
            if a.id == b.id or months == 0:
                continue
            signal = scoring.shared_employer(pa.org, months)
            pair = (*sorted((a.id, b.id)), key)
            if pair not in best or signal.weight > best[pair].weight:
                best[pair] = signal

    for (a_id, b_id, _), signal in best.items():
        yield Edge(a=a_id, b=b_id, signal=signal)


def classmate_edges(people: list[Person]) -> Iterator[Edge]:
    by_school: dict[str, list[tuple[Person, Education]]] = defaultdict(list)
    for person in people:
        for edu in person.education:
            if edu.start_year and edu.end_year:
                by_school[normalize_org(edu.school)].append((person, edu))

    for students in by_school.values():
        for (a, ea), (b, eb) in itertools.combinations(students, 2):
            years = min(ea.end_year, eb.end_year) - max(ea.start_year, eb.start_year)
            if a.id != b.id and years > 0:
                yield Edge(a=a.id, b=b.id, signal=scoring.shared_school(ea.school, years))
