"""Ranked introduction paths from the user to a person or a company."""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Mapping

import networkx as nx

from intropath.graph import scoring
from intropath.graph.build import add_signal
from intropath.models import ME, Edge, Hop, IntroPath
from intropath.resolve.orgs import canonical_org

COMPANY_TARGET = "target:company"

_MAX_ENUMERATED = 10_000
_MAX_VISITS = 50_000
_ROLE_CLAUSE_SPLIT = re.compile(r"[,/|]|\b(?:или|or)\b", re.IGNORECASE)
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _has_direct_detour(graph: nx.Graph, nodes: list[str]) -> bool:
    """True if an intermediate node is already a stronger direct contact of ME."""
    for i in range(2, len(nodes) - 1):
        node = nodes[i]
        if not graph.has_edge(ME, node):
            continue
        prefix_strength = math.prod(
            graph.edges[nodes[j], nodes[j + 1]]["strength"] for j in range(i)
        )
        if graph.edges[ME, node]["strength"] >= prefix_strength:
            return True
    return False


def find_paths(
    graph: nx.Graph,
    target: str,
    k: int = 5,
    max_hops: int = 3,
    filter_shortcuts: bool = True,
) -> list[IntroPath]:
    """Exact top-k paths up to `max_hops` using distance-pruned branch-and-bound."""
    if k <= 0 or max_hops < 1 or ME not in graph or target == ME or target not in graph:
        return []
    dist = nx.single_source_shortest_path_length(graph, target, cutoff=max_hops)
    if ME not in dist:
        return []

    neighbors_cache: dict[str, list[tuple[str, float]]] = {}

    def ordered_neighbors(node: str) -> list[tuple[str, float]]:
        if node not in neighbors_cache:
            neighbors_cache[node] = sorted(
                ((nbr, graph.edges[node, nbr]["strength"]) for nbr in graph[node]),
                key=lambda item: (-item[1], item[0]),
            )
        return neighbors_cache[node]

    clean: list[tuple[float, tuple[str, ...]]] = []
    detours: list[tuple[float, tuple[str, ...]]] = []
    clean_cutoff = 0.0
    enumerated = 0
    visits = 0

    def dfs(node: str, depth: int, strength: float, path: list[str], visited: set[str]) -> None:
        nonlocal clean_cutoff, enumerated, visits
        visits += 1
        if visits > _MAX_VISITS or enumerated >= _MAX_ENUMERATED:
            return
        if depth > 0 and strength < clean_cutoff and len(clean) >= k:
            return
        remaining = max_hops - depth
        if remaining <= 0:
            return

        for nxt, edge_s in ordered_neighbors(node):
            if nxt in visited:
                continue
            if dist.get(nxt, max_hops + 1) > remaining - 1:
                continue
            next_strength = strength * edge_s
            if len(clean) >= k and next_strength < clean_cutoff:
                continue
            if nxt == target:
                enumerated += 1
                candidate = (*path, nxt)
                if filter_shortcuts and _has_direct_detour(graph, list(candidate)):
                    if len(clean) < k:
                        detours.append((next_strength, candidate))
                else:
                    clean.append((next_strength, candidate))
                    if len(clean) >= k:
                        clean.sort(key=lambda item: (-item[0], item[1]))
                        del clean[k:]
                        clean_cutoff = clean[-1][0]
                continue
            if remaining > 1:
                visited.add(nxt)
                path.append(nxt)
                dfs(nxt, depth + 1, next_strength, path, visited)
                path.pop()
                visited.remove(nxt)

    dfs(ME, 0, 1.0, [ME], {ME})
    clean.sort(key=lambda item: (-item[0], item[1]))
    detours.sort(key=lambda item: (-item[0], item[1]))
    top = [nodes for _, nodes in clean[:k]]
    if len(top) < k:
        top.extend(nodes for _, nodes in detours[: k - len(top)])
    return [_to_intro_path(graph, list(nodes)) for nodes in top]


def find_company_paths(
    graph: nx.Graph,
    company: str,
    k: int = 5,
    max_hops: int = 3,
    *,
    org_aliases: Mapping[str, str] | None = None,
    include_former: bool = True,
    role_filter: str | None = None,
    filter_shortcuts: bool = True,
) -> list[IntroPath]:
    """Paths that end at anyone who works or worked at the company.

    The company becomes a temporary sink node linked to its employees. It is added to a
    copy so that it can never be an intermediate hop and the shared graph stays untouched.
    """
    if not canonical_org(company, org_aliases):
        return []
    query_graph = company_graph(
        graph,
        company,
        org_aliases=org_aliases,
        include_former=include_former,
        role_filter=role_filter,
    )
    return find_paths(
        query_graph,
        COMPANY_TARGET,
        k=k,
        max_hops=max_hops + 1,
        filter_shortcuts=filter_shortcuts,
    )


def _matches_role(title: str | None, headline: str | None, role_filter: str | None) -> bool:
    if not role_filter or not role_filter.strip():
        return True
    raw_haystack = f"{title or ''} {headline or ''}".casefold()
    haystack_list = _WORD_RE.findall(raw_haystack)
    haystack_tokens = set(haystack_list)
    haystack_compact = "".join(haystack_list)

    clauses = [
        _WORD_RE.findall(clause.casefold()) for clause in _ROLE_CLAUSE_SPLIT.split(role_filter)
    ]
    non_empty = [tokens for tokens in clauses if tokens]
    if not non_empty:
        return True

    def token_matches(tok: str) -> bool:
        if tok in haystack_tokens:
            return True
        if len(tok) >= 4:
            return any(word.startswith(tok) for word in haystack_tokens) or tok in haystack_compact
        return False

    return any(all(token_matches(tok) for tok in tokens) for tokens in non_empty)


def company_graph(
    graph: nx.Graph,
    company: str,
    *,
    org_aliases: Mapping[str, str] | None = None,
    include_former: bool = True,
    role_filter: str | None = None,
) -> nx.Graph:
    """Add the same company endpoint for both weighted and unweighted search."""
    key = canonical_org(company, org_aliases)
    query_graph = graph.copy()
    query_graph.add_node(COMPANY_TARGET, label=company)
    for node, person in graph.nodes(data="person"):
        if person is None or node == ME:
            continue
        roles = [
            scoring.works_at(pos.org, pos.title, pos.is_current)
            for pos in person.positions
            if canonical_org(pos.org, org_aliases) == key
            and (include_former or pos.is_current)
            and _matches_role(
                pos.title,
                person.headline if (pos.is_current or not pos.title) else None,
                role_filter,
            )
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
