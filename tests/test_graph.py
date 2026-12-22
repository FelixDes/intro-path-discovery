from datetime import date

import pytest

from intropath.graph import scoring
from intropath.graph.build import build_graph, overlap_months
from intropath.graph.paths import COMPANY_TARGET
from intropath.models import BoardMembership, Person, Position, Publication, Signal, SignalType


def signal(weight: float) -> Signal:
    return Signal(type=SignalType.CONNECTION, weight=weight, evidence="", source="test")


def test_combine_is_noisy_or():
    assert scoring.combine([]) == 0.0
    assert scoring.combine([signal(0.5), signal(0.5)]) == pytest.approx(0.75)


def test_overlap_months():
    as_of = date(2026, 1, 1)
    a = Position(org="X", start=date(2020, 1, 1), end=date(2022, 1, 1))
    b = Position(org="X", start=date(2021, 1, 1))
    c = Position(org="X", start=date(2023, 1, 1))
    undated = Position(org="X")

    assert overlap_months(a, b, as_of) == 12
    assert overlap_months(a, c, as_of) == 0
    assert overlap_months(undated, Position(org="X"), as_of) is None  # both current
    assert overlap_months(undated, a, as_of) == 0  # a ended, undated is current


def test_company_paths_are_ranked_by_strength(sample_network):
    paths = sample_network.paths_to_company("Acme", k=5)

    strengths = [p.strength for p in paths]
    assert strengths == sorted(strengths, reverse=True)
    # A strong tie to Anna, who worked with Ivan, beats the weak direct contact at Acme.
    assert paths[0].nodes == ["me", "anna-smirnova-demo", "ivan-petrov-demo", COMPANY_TARGET]
    # The company is always the last hop, never an intermediate one.
    assert all(COMPANY_TARGET not in p.nodes[:-1] for p in paths)


def test_company_name_variants_match(sample_network):
    # Dmitry's position is "Acme Inc.", the query is "acme".
    firsts = {p.nodes[1] for p in sample_network.paths_to_company("acme", k=10)}
    assert "dmitry-orlov-demo" in firsts


def test_person_paths_respect_max_hops(sample_network):
    paths = sample_network.paths_to_person("ivan-petrov-demo", k=10)

    assert paths
    assert all(len(p.hops) <= 3 for p in paths)
    assert paths[0].hops[-1].signals[0].type == SignalType.SHARED_EMPLOYER


def test_unknown_target_gives_no_paths(sample_network):
    assert sample_network.paths_to_person("nobody") == []
    assert sample_network.paths_to_company("No Such Company") == []


def test_board_requires_overlapping_dated_memberships():
    people = [
        Person(
            id="a",
            name="A",
            boards=[
                BoardMembership(
                    org="Example Inc.",
                    start=date(2020, 1, 1),
                    end=date(2022, 1, 1),
                )
            ],
        ),
        Person(
            id="b",
            name="B",
            boards=[
                BoardMembership(
                    org="Example",
                    start=date(2021, 1, 1),
                    end=date(2023, 1, 1),
                )
            ],
        ),
        Person(
            id="c",
            name="C",
            boards=[
                BoardMembership(
                    org="Example",
                    start=date(2023, 2, 1),
                )
            ],
        ),
        Person(
            id="d",
            name="D",
            boards=[BoardMembership(org="Example")],
        ),
    ]

    graph = build_graph(people, [], as_of=date(2026, 1, 1))

    assert graph.has_edge("a", "b")

    types = {s.type for s in graph["a"]["b"]["signals"]}
    assert types == {SignalType.SHARED_BOARD}

    assert not graph.has_edge("a", "c")
    assert not graph.has_edge("a", "d")


def test_coauthor_matches_publication_id_but_not_title():
    title = "An Example Study"

    people = [
        Person(
            id="a",
            name="A",
            publications=[
                Publication(
                    work_id="10.5555/Test",
                    title=title,
                    year=2024,
                )
            ],
        ),
        Person(
            id="b",
            name="B",
            publications=[
                Publication(
                    work_id="https://doi.org/10.5555/test",
                    title=title,
                )
            ],
        ),
        Person(
            id="c",
            name="C",
            publications=[
                Publication(
                    work_id="10.5555/other",
                    title=title,
                )
            ],
        ),
    ]

    graph = build_graph(people, [], as_of=date(2026, 1, 1))

    assert graph.has_edge("a", "b")
    assert len(graph["a"]["b"]["signals"]) == 1
    assert graph["a"]["b"]["signals"][0].type == SignalType.COAUTHOR
    assert not graph.has_edge("a", "c")


def test_demo_new_signals_survive_profile_merge(
    sample_network,
):
    graph = sample_network.graph

    board_types = {s.type for s in graph["anna-smirnova-demo"]["elena-petrova-demo"]["signals"]}

    coauthor_types = {s.type for s in graph["dmitry-orlov-demo"]["elena-petrova-demo"]["signals"]}

    assert SignalType.SHARED_BOARD in board_types
    assert SignalType.COAUTHOR in coauthor_types


def test_classmate_edges_deduplicate_multiple_degrees():
    from intropath.models import Education

    people = [
        Person(
            id="a",
            name="A",
            education=[
                Education(school="ITMO University", degree="BSc", start_year=2014, end_year=2018),
                Education(school="ITMO University", degree="MSc", start_year=2018, end_year=2020),
            ],
        ),
        Person(
            id="b",
            name="B",
            education=[
                Education(school="ITMO University", degree="BSc", start_year=2015, end_year=2019),
                Education(school="ITMO University", degree="MSc", start_year=2019, end_year=2021),
            ],
        ),
    ]
    graph = build_graph(people, [], as_of=date(2026, 1, 1))
    signals = graph["a"]["b"]["signals"]
    assert len(signals) == 1
    assert signals[0].type == SignalType.SHARED_SCHOOL
    assert "3 years overlap" in signals[0].evidence


def test_oversized_org_group_is_skipped_without_quadratic_blowup(monkeypatch):
    from intropath.graph import build as graph_build

    monkeypatch.setattr(graph_build, "MAX_GROUP_SIZE", 5)
    people = [
        Person(
            id=f"p{i}",
            name=f"Person {i}",
            positions=[Position(org="MegaCorp", title="Eng", start=date(2022, 1, 1))],
        )
        for i in range(6)
    ]
    graph = build_graph(people, [], as_of=date(2026, 1, 1))
    assert graph.number_of_edges() == 0


def test_parse_profiles_rejects_reserved_and_whitespace_ids():
    import pytest

    from intropath.service import parse_profiles

    assert len(parse_profiles('[{"id": "me", "name": "Owner"}]')) == 1
    with pytest.raises(ValueError):
        parse_profiles('[{"id": "target:company", "name": "Evil"}]')
    with pytest.raises(ValueError):
        parse_profiles('[{"id": "bad id", "name": "Space"}]')


def test_network_from_export_reads_profiles_with_utf8_bom(tmp_path):
    from intropath.service import Network

    (tmp_path / "Connections.csv").write_text(
        "First Name,Last Name,URL\nJane,Doe,https://www.linkedin.com/in/jane-doe\n",
        encoding="utf-8",
    )
    profiles = tmp_path / "profiles.json"
    profiles.write_text(
        '[{"id": "jane-doe", "name": "Jane Doe", "positions": [{"org": "Acme"}]}]',
        encoding="utf-8-sig",
    )
    net = Network.from_export(tmp_path, profiles_file=profiles, as_of=date(2026, 1, 1))
    assert "Acme" in net.companies()


def test_ratelimit_registry_prunes_idle_entries():
    from intropath import ratelimit

    ratelimit.reset_all()
    try:
        for i in range(300):
            ratelimit.get_limiter(f"auth_fail:s{i}", 5, 60.0)
        assert len(ratelimit._LIMITERS) < 300
    finally:
        ratelimit.reset_all()
