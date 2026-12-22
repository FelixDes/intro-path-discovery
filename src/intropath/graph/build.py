"""Assemble the intro graph: people are nodes, edges carry the signals between them."""

from __future__ import annotations

import itertools
import logging
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from datetime import date

import networkx as nx

from intropath.graph import scoring
from intropath.models import (
    ME,
    BoardMembership,
    Edge,
    Education,
    Person,
    Position,
    Signal,
)
from intropath.resolve.orgs import canonical_org

log = logging.getLogger(__name__)

MAX_GROUP_SIZE = 300


def add_signal(graph: nx.Graph, edge: Edge) -> None:
    if not graph.has_edge(edge.a, edge.b):
        graph.add_edge(edge.a, edge.b, signals=[])
    data = graph.edges[edge.a, edge.b]
    data["signals"].append(edge.signal)
    data["strength"] = scoring.combine(data["signals"])


def build_graph(
    people: Iterable[Person],
    edges: Iterable[Edge],
    as_of: date,
    org_aliases: Mapping[str, str] | None = None,
) -> nx.Graph:
    people = list(people)
    graph = nx.Graph()

    graph.add_node(ME, label="You")

    for p in people:
        graph.add_node(
            p.id,
            label="You" if p.id == ME else p.name,
            person=p,
        )

    for edge in itertools.chain(
        edges,
        colleague_edges(people, as_of, org_aliases=org_aliases),
        classmate_edges(people, org_aliases=org_aliases),
        board_edges(people, as_of, org_aliases=org_aliases),
        coauthor_edges(people),
    ):
        add_signal(graph, edge)

    # Ensure message-only contacts have a minimal Person record for UI pickers.
    for node, attrs in graph.nodes(data=True):
        if node != ME and attrs.get("person") is None:
            attrs["person"] = Person(id=node, name=node)
            attrs.setdefault("label", node)

    log.info(
        "graph built: %d nodes, %d edges",
        graph.number_of_nodes(),
        graph.number_of_edges(),
    )

    return graph


def overlap_months(p: Position, q: Position, as_of: date) -> int | None:
    """Months two positions overlapped; None when both are current but undated."""
    if p.start is None or q.start is None:
        return None if p.is_current and q.is_current else 0
    start = max(p.start, q.start)
    end = min(p.end or as_of, q.end or as_of)
    if start > end:
        return 0
    months = (end.year - start.year) * 12 + end.month - start.month
    if months > 0:
        return months
    return 1 if start < end else 0


def colleague_edges(
    people: list[Person],
    as_of: date,
    org_aliases: Mapping[str, str] | None = None,
) -> Iterator[Edge]:
    by_org: dict[str, list[tuple[Person, Position]]] = defaultdict(list)
    for person in people:
        for pos in person.positions:
            if key := canonical_org(pos.org, org_aliases):
                by_org[key].append((person, pos))

    # One signal per pair and organization, even if someone held several positions there.
    best: dict[tuple[str, str, str], Signal] = {}
    for key, staff in by_org.items():
        if len(staff) > MAX_GROUP_SIZE:
            log.warning(
                "skipping oversized group key=%s size=%d (>%d)", key, len(staff), MAX_GROUP_SIZE
            )
            continue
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


def classmate_edges(
    people: list[Person],
    org_aliases: Mapping[str, str] | None = None,
) -> Iterator[Edge]:
    by_school: dict[str, list[tuple[Person, Education]]] = defaultdict(list)
    for person in people:
        for edu in person.education:
            if edu.start_year and edu.end_year and (key := canonical_org(edu.school, org_aliases)):
                by_school[key].append((person, edu))

    best: dict[tuple[str, str, str], Signal] = {}
    for school_key, students in by_school.items():
        if len(students) > MAX_GROUP_SIZE:
            log.warning(
                "skipping oversized group key=%s size=%d (>%d)",
                school_key,
                len(students),
                MAX_GROUP_SIZE,
            )
            continue
        for (a, ea), (b, eb) in itertools.combinations(students, 2):
            years = min(ea.end_year, eb.end_year) - max(ea.start_year, eb.start_year)
            if a.id == b.id or years <= 0:
                continue
            signal = scoring.shared_school(ea.school, years)
            pair = (*sorted((a.id, b.id)), school_key)
            if pair not in best or signal.weight > best[pair].weight:
                best[pair] = signal

    for (a_id, b_id, _), signal in best.items():
        yield Edge(a=a_id, b=b_id, signal=signal)


def board_edges(
    people: list[Person],
    as_of: date,
    org_aliases: Mapping[str, str] | None = None,
) -> Iterator[Edge]:
    """Link people with overlapping board memberships."""

    by_org: dict[str, list[tuple[Person, BoardMembership]]] = defaultdict(list)

    for person in people:
        for board in person.boards:
            key = canonical_org(board.org, org_aliases)

            # Do not infer overlap without start dates.
            if key and board.start is not None:
                by_org[key].append((person, board))

    best: dict[tuple[str, str, str], Signal] = {}

    for org_key, memberships in by_org.items():
        if len(memberships) > MAX_GROUP_SIZE:
            log.warning(
                "skipping oversized group key=%s size=%d (>%d)",
                org_key,
                len(memberships),
                MAX_GROUP_SIZE,
            )
            continue
        for (a, ba), (b, bb) in itertools.combinations(memberships, 2):
            if a.id == b.id:
                continue

            start = max(ba.start, bb.start)
            end = min(ba.end or as_of, bb.end or as_of)

            if start > end:
                continue

            months = max(
                1,
                (end.year - start.year) * 12 + end.month - start.month,
            )

            candidate = scoring.shared_board(ba.org, months)

            pair = (*sorted((a.id, b.id)), org_key)

            if pair not in best or candidate.weight > best[pair].weight:
                best[pair] = candidate

    for (a_id, b_id, _), signal in best.items():
        yield Edge(
            a=a_id,
            b=b_id,
            signal=signal,
        )


def publication_key(work_id: str) -> str:
    """Normalize DOI and OpenAlex identifiers."""

    key = work_id.strip().casefold().rstrip("/")

    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "doi:",
        "https://openalex.org/",
    ):
        if key.startswith(prefix):
            return key.removeprefix(prefix)

    return key


def coauthor_edges(
    people: list[Person],
) -> Iterator[Edge]:
    """Connect authors of the same publication."""

    by_work = defaultdict(list)

    for person in people:
        for publication in person.publications:
            key = publication_key(publication.doi or publication.work_id)

            if key:
                by_work[key].append((person, publication))

    unique: dict[tuple[str, str, str], Signal] = {}

    for work_key, authors in by_work.items():
        if len(authors) > MAX_GROUP_SIZE:
            log.warning(
                "skipping oversized group key=%s size=%d (>%d)",
                work_key,
                len(authors),
                MAX_GROUP_SIZE,
            )
            continue
        for (a, pa), (b, pb) in itertools.combinations(authors, 2):
            if a.id == b.id:
                continue

            pair = (
                *sorted((a.id, b.id)),
                work_key,
            )

            if pair not in unique:
                unique[pair] = scoring.coauthor(
                    pa.title,
                    pa.year or pb.year,
                    source=("openalex" if pa.source == pb.source == "openalex" else "profile"),
                )

    for (a_id, b_id, _), signal in unique.items():
        yield Edge(
            a=a_id,
            b=b_id,
            signal=signal,
        )
