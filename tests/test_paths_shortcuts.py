"""Tests for detour demotion, former-employee, role filtering, and search bounds."""

from datetime import date

from intropath.graph.scoring import connection, messages
from intropath.models import ME, Edge, Person, Position
from intropath.service import Network


def test_detour_demoted_when_direct_contact_is_stronger():
    as_of = date(2026, 12, 7)
    people = [
        Person(
            id="alice",
            name="Alice",
            positions=[Position(org="TargetCo", start=date(2022, 1, 1), end=date(2024, 1, 1))],
        ),
        Person(
            id="bob",
            name="Bob",
            positions=[Position(org="TargetCo", start=date(2020, 1, 1), end=date(2024, 1, 1))],
        ),
        Person(
            id="target",
            name="Target",
            positions=[
                Position(org="TargetCo", start=date(2022, 1, 1), end=date(2024, 1, 1)),
                Position(org="OtherCo", start=date(2024, 2, 1)),
            ],
        ),
    ]
    # Direct me->bob is strong; me->alice->bob->target has detour me->alice->bob < me->bob.
    edges = [
        Edge(a=ME, b="alice", signal=connection(date(2024, 1, 1))),
        Edge(a=ME, b="bob", signal=connection(date(2024, 1, 1))),
        Edge(a=ME, b="bob", signal=messages(25, date(2026, 11, 1), as_of)),
    ]
    # Also add an extra contact path me->carol->target without detour.
    people.append(
        Person(
            id="carol",
            name="Carol",
            positions=[Position(org="OtherCo", start=date(2024, 2, 1))],
        )
    )
    edges.append(Edge(a=ME, b="carol", signal=connection(date(2024, 1, 1))))

    net = Network.build(people, edges, as_of=as_of)
    paths = net.paths_to_person("target", k=4)
    routes = [p.nodes for p in paths]
    assert routes[0] == [ME, "bob", "target"]
    # me -> carol -> target and me -> alice -> target have no detour and appear before any detour.
    detour_idx = (
        routes.index([ME, "alice", "bob", "target"])
        if [ME, "alice", "bob", "target"] in routes
        else len(routes)
    )
    assert routes.index([ME, "carol", "target"]) < detour_idx


def test_company_filters_current_only_and_role():
    as_of = date(2026, 12, 7)
    people = [
        Person(
            id="former-ml",
            name="Former ML",
            headline="Former ML Engineer",
            positions=[
                Position(
                    org="Acme",
                    title="ML Engineer",
                    start=date(2020, 1, 1),
                    end=date(2024, 1, 1),
                )
            ],
        ),
        Person(
            id="current-hr",
            name="Current HR",
            headline="HR Manager",
            positions=[Position(org="Acme", title="HR Manager", start=date(2023, 1, 1))],
        ),
        Person(
            id="current-ml",
            name="Current ML",
            headline="Staff ML Engineer",
            positions=[Position(org="Acme", title="Staff ML Engineer", start=date(2022, 1, 1))],
        ),
    ]
    edges = [
        Edge(a=ME, b="former-ml", signal=connection(date(2022, 1, 1))),
        Edge(a=ME, b="current-hr", signal=connection(date(2022, 1, 1))),
        Edge(a=ME, b="current-ml", signal=connection(date(2022, 1, 1))),
    ]
    net = Network.build(people, edges, as_of=as_of)

    all_paths = net.paths_to_company("Acme", k=5)
    assert {p.nodes[-2] for p in all_paths} == {"former-ml", "current-hr", "current-ml"}

    current_only = net.paths_to_company("Acme", k=5, include_former=False)
    assert {p.nodes[-2] for p in current_only} == {"current-hr", "current-ml"}

    ml_only = net.paths_to_company("Acme", k=5, role_filter="ML")
    assert {p.nodes[-2] for p in ml_only} == {"former-ml", "current-ml"}

    current_ml_only = net.paths_to_company("Acme", k=5, include_former=False, role_filter="ML")
    assert {p.nodes[-2] for p in current_ml_only} == {"current-ml"}


def test_role_filter_handles_commas_or_and_compound_words():
    from intropath.graph.paths import _matches_role

    assert _matches_role("VP Product", None, "Sales, Product") is True
    assert _matches_role("Sales Lead", None, "Sales, Product") is True
    assert _matches_role("HR Manager", None, "Sales, Product") is False
    assert _matches_role("ML Ops Lead", None, "MLOps") is True
    assert _matches_role("ML-инженер", None, "ML") is True
    # Prevent substring false positives on short acronyms.
    assert _matches_role("Sales Director", None, "CTO") is False
    assert _matches_role("Product Owner", None, "CTO") is False
    assert _matches_role("Team Lead", None, "ML") is False
    assert _matches_role("Data Infrastructure Engineer", None, "AI") is False


def test_headline_does_not_leak_onto_former_position_role_filter(sample_network):
    # Anna Smirnova is currently "ML Engineer at Globex" but was "Data Analyst" at Acme.
    paths = sample_network.paths_to_company("Acme", k=5, role_filter="ML")
    assert all(p.nodes[-2] != "anna-smirnova-demo" for p in paths)
    assert any(p.nodes[-2] == "ivan-petrov-demo" for p in paths)


def test_find_paths_respects_visit_limit(monkeypatch):
    from intropath.graph import paths as graph_paths

    monkeypatch.setattr(graph_paths, "_MAX_VISITS", 1)
    net = Network.build(
        [
            Person(id="a", name="A"),
            Person(id="b", name="B"),
        ],
        [
            Edge(a=ME, b="a", signal=connection(date(2024, 1, 1))),
            Edge(a="a", b="b", signal=connection(date(2024, 1, 1))),
        ],
        as_of=date(2026, 1, 1),
    )
    assert graph_paths.find_paths(net.graph, "b", k=5, max_hops=3) == []
