"""Tests for LLM-assisted organization resolution and bilingual graph linking."""

from datetime import date

from intropath.graph.scoring import connection
from intropath.models import ME, Edge, Education, Person, Position
from intropath.resolve.orgs import (
    OrgGroup,
    ResolvedOrgs,
    canonical_org,
    normalize_org,
    resolve_orgs_with_llm,
)
from intropath.service import Network


class FakeOrgLLM:
    def __init__(self, groups: list[OrgGroup]) -> None:
        self.calls = 0
        self._groups = groups

    def structured(self, system, user, schema, *, task):
        self.calls += 1
        assert task == "resolve_orgs"
        return ResolvedOrgs(groups=self._groups)


def test_resolve_orgs_skips_llm_for_single_org():
    llm = FakeOrgLLM([])
    assert resolve_orgs_with_llm(llm, ["Yandex", "Yandex LLC"]) == {}
    assert llm.calls == 0


def test_resolve_orgs_and_graph_linking():
    llm = FakeOrgLLM(
        [
            OrgGroup(canonical="Yandex", aliases=["ООО Яндекс", "Yandex Cloud", "Yandex"]),
            OrgGroup(canonical="ITMO", aliases=["Университет ИТМО", "ITMO University"]),
        ]
    )
    aliases = resolve_orgs_with_llm(
        llm,
        ["ООО Яндекс", "Yandex Cloud", "Университет ИТМО", "ITMO University", "Acme"],
    )
    assert canonical_org("ООО Яндекс", aliases) == "yandex"
    assert canonical_org("Yandex Cloud", aliases) == "yandex"
    assert canonical_org("Acme", aliases) == normalize_org("Acme")

    people = [
        Person(
            id="alice",
            name="Alice",
            positions=[Position(org="ООО Яндекс", start=date(2021, 1, 1))],
            education=[Education(school="Университет ИТМО", start_year=2015, end_year=2019)],
        ),
        Person(
            id="bob",
            name="Bob",
            positions=[Position(org="Yandex Cloud", start=date(2022, 1, 1))],
            education=[Education(school="ITMO University", start_year=2016, end_year=2020)],
        ),
    ]
    edges = [Edge(a=ME, b="alice", signal=connection(date(2024, 1, 1)))]

    net_regex = Network.build(people, edges, as_of=date(2026, 12, 7))
    assert net_regex.paths_to_person("bob") == []

    net_resolved = Network.build(people, edges, as_of=date(2026, 12, 7), org_aliases=aliases)
    paths = net_resolved.paths_to_person("bob")
    assert len(paths) == 1
    assert paths[0].nodes == [ME, "alice", "bob"]
    assert net_resolved.paths_to_company("Yandex") != []
