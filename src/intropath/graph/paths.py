"""Ranked introduction paths from the user to a person or a company."""

from __future__ import annotations

import itertools
import math

import networkx as nx

from intropath.graph import scoring
from intropath.graph.build import add_signal
from intropath.models import ME, Edge, Hop, IntroPath
from intropath.resolve.orgs import normalize_org

COMPANY_TARGET = "target:company"

# shortest_simple_paths yields paths by cost, not by length, so paths longer than max_hops
# are skipped. The cap bounds that scan on dense graphs.
_MAX_CANDIDATES = 200


def find_paths(graph: nx.Graph, target: str, k: int = 5, max_hops: int = 3) -> list[IntroPath]:
    if k <= 0 or ME not in graph or target == ME or target not in graph:
        return []
    if not nx.has_path(graph, ME, target):
        return []
    found = []
    candidates = nx.shortest_simple_paths(graph, ME, target, weight="cost")
    for nodes in itertools.islice(candidates, _MAX_CANDIDATES):
        if len(nodes) - 1 > max_hops:
            continue
        found.append(_to_intro_path(graph, nodes))
        if len(found) == k:
            break
    return found


def find_company_paths(
    graph: nx.Graph, company: str, k: int = 5, max_hops: int = 3
) -> list[IntroPath]:
    """Paths that end at anyone who works or worked at the company.

    The company becomes a temporary sink node linked to its employees. It is added to a
    copy so that it can never be an intermediate hop and the shared graph stays untouched.
    """
    if not normalize_org(company):
        return []
    query_graph = company_graph(graph, company)
    return find_paths(query_graph, COMPANY_TARGET, k=k, max_hops=max_hops + 1)


def company_graph(graph: nx.Graph, company: str) -> nx.Graph:
    """Add the same company endpoint for both weighted and unweighted search."""
    key = normalize_org(company)
    query_graph = graph.copy()
    query_graph.add_node(COMPANY_TARGET, label=company)
    for node, person in graph.nodes(data="person"):
        if person is None or node == ME:
            continue
        roles = [
            scoring.works_at(pos.org, pos.title, pos.is_current)
            for pos in person.positions
            if normalize_org(pos.org) == key
        ]
        if roles:
            best = max(roles, key=lambda s: s.weight)
            add_signal(query_graph, Edge(a=node, b=COMPANY_TARGET, signal=best))
    return query_graph


def _to_intro_path(graph: nx.Graph, nodes: list[str]) -> IntroPath:
    hops = []
    for src, dst in itertools.pairwise(nodes):
        data = graph.edges[src, dst]
        hops.append(Hop(src=src, dst=dst, strength=data["strength"], signals=data["signals"]))
    return IntroPath(hops=hops, strength=math.prod(h.strength for h in hops))
