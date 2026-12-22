import io
import json
from datetime import date
from urllib.parse import parse_qs, urlparse

import pytest

from intropath.enrich import openalex
from intropath.graph.build import build_graph
from intropath.models import Person, SignalType


def test_author_id_validation():
    assert openalex.normalize_author_id("https://openalex.org/a5023888391") == "A5023888391"

    with pytest.raises(openalex.OpenAlexError):
        openalex.normalize_author_id("Anna Smirnova")


def test_fetch_works_and_coauthor_signal(monkeypatch):

    def fake_urlopen(request, timeout):
        assert timeout == 15

        url = urlparse(request.full_url)

        if url.path == "/authors/A111":
            result = {
                "id": "https://openalex.org/A111",
                "display_name": "Researcher One",
            }

        elif url.path == "/authors/A222":
            result = {
                "id": "https://openalex.org/A222",
                "display_name": "Researcher Two",
            }

        elif url.path == "/works":
            params = parse_qs(url.query)

            assert "authorships.author.id:" in (params["filter"][0])

            assert "api_key" not in params
            assert request.get_header("Authorization") == "Bearer test-key"

            result = {
                "meta": {"count": 1},
                "results": [
                    {
                        "id": "https://openalex.org/W555",
                        "display_name": "Joint Research",
                        "publication_year": 2025,
                        "doi": "https://doi.org/10.5555/test",
                    }
                ],
            }
        else:
            raise AssertionError(url.path)

        return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(openalex, "urlopen", fake_urlopen)

    first = openalex.fetch_author_works("A111", "test-key")

    second = openalex.fetch_author_works("A222", "test-key")

    assert first.author_name == "Researcher One"
    assert first.publications[0].source == "openalex"

    graph = build_graph(
        [
            Person(
                id="a",
                name=first.author_name,
                publications=first.publications,
            ),
            Person(
                id="b",
                name=second.author_name,
                publications=second.publications,
            ),
        ],
        [],
        as_of=date(2026, 11, 13),
    )

    assert graph.has_edge("a", "b")

    signal = graph["a"]["b"]["signals"][0]

    assert signal.type == SignalType.COAUTHOR
    assert signal.source == "openalex"


def test_fetch_works_handles_malformed_json_and_missing_fields(monkeypatch):
    def bad_payload(_request, timeout):
        return io.BytesIO(json.dumps({"id": "https://openalex.org/A111"}).encode())

    monkeypatch.setattr(openalex, "urlopen", bad_payload)
    with pytest.raises(openalex.OpenAlexError, match="Неожиданный формат"):
        openalex.fetch_author_works("A111")

    def bad_count(_request, timeout):
        url = urlparse(_request.full_url)
        if url.path == "/authors/A111":
            return io.BytesIO(
                json.dumps({"id": "https://openalex.org/A111", "display_name": "X"}).encode()
            )
        return io.BytesIO(json.dumps({"meta": {"count": "oops"}, "results": []}).encode())

    monkeypatch.setattr(openalex, "urlopen", bad_count)
    with pytest.raises(openalex.OpenAlexError, match="Неожиданный формат"):
        openalex.fetch_author_works("A111")
