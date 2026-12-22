"""Tests for free-form query parsing and deterministic ID resolution."""

from intropath.query import ParsedQuery, parse_query


class FakeQueryLLM:
    def __init__(self, reply: ParsedQuery) -> None:
        self.reply = reply
        self.calls = 0

    def structured(self, system, user, schema, *, task):
        self.calls += 1
        assert task == "parse_query"
        return self.reply


def test_parse_query_resolves_person_name_to_id():
    llm = FakeQueryLLM(ParsedQuery(kind="person", target="Ivan Petrov"))
    res = parse_query(
        llm,
        "познакомь с Ivan Petrov",
        ["Acme"],
        [("ivan-petrov-demo", "Ivan Petrov")],
    )
    assert res.kind == "person"
    assert res.target == "ivan-petrov-demo"


def test_parse_query_company_with_role_and_current_only():
    llm = FakeQueryLLM(
        ParsedQuery(kind="company", target="acme", role_filter="ML", include_former=False)
    )
    res = parse_query(
        llm,
        "текущие ML-инженеры в Acme",
        ["Acme", "Globex"],
        [("ivan-petrov-demo", "Ivan Petrov")],
    )
    assert res.kind == "company"
    assert res.target == "Acme"
    assert res.role_filter == "ML"
    assert res.include_former is False


def test_parse_query_empty_skips_llm():
    llm = FakeQueryLLM(ParsedQuery(kind="unknown"))
    res = parse_query(llm, "   ", ["Acme"], [])
    assert res.kind == "unknown"
    assert llm.calls == 0
