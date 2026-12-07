"""LLM stages with a fake client: checks the wiring, not the model."""

from datetime import date

from intropath.enrich.profile_extract import ExtractedProfile, extract_profile, parse_month
from intropath.explain import PathExplanation, describe_path, explain_path


class FakeLLM:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def structured(self, system, user, schema, *, task):
        self.calls.append({"system": system, "user": user, "schema": schema, "task": task})
        return schema.model_validate(self.answer)


def test_parse_month():
    assert parse_month("2019-03") == date(2019, 3, 1)
    assert parse_month("2019") == date(2019, 1, 1)
    assert parse_month("0000") is None
    assert parse_month("Present") is None
    assert parse_month("2019-13") is None


def test_extract_profile_converts_dates():
    llm = FakeLLM(
        {
            "name": "Jane Doe",
            "positions": [{"org": "Acme", "title": "CTO", "start": "2020-02", "end": None}],
        }
    )
    person = extract_profile(llm, "Jane Doe, CTO at Acme since Feb 2020", person_id="jane")

    assert llm.calls[0]["schema"] is ExtractedProfile
    assert person.id == "jane"
    assert person.positions[0].start == date(2020, 2, 1)
    assert person.positions[0].is_current


def test_explainer_gets_only_path_evidence(sample_network):
    path = sample_network.paths_to_company("Acme", k=1)[0]
    labels = sample_network.labels(company="Acme")
    llm = FakeLLM({"summary": "s", "intro_request": "r"})

    result = explain_path(llm, path, labels)

    assert isinstance(result, PathExplanation)
    assert llm.calls[0]["user"] == describe_path(path, labels)
    assert "Anna Smirnova -> Ivan Petrov" in llm.calls[0]["user"]
