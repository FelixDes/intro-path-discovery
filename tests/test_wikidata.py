import io
import json
from urllib.parse import parse_qs, urlsplit

from intropath.enrich import wikidata


def test_query_and_dated_board_import(monkeypatch):
    def respond(request, timeout):
        query = parse_qs(urlsplit(request.full_url).query)["query"][0]
        assert "wd:Q111" in query and "p:P3320" in query
        row = {
            "org": {"value": "http://www.wikidata.org/entity/Q222"},
            "orgLabel": {"value": "Demo Board"},
            "start": {"value": "2021-01-01T00:00:00Z"},
        }
        dated = {**row, "end": {"value": "2024-06-30T00:00:00Z"}}
        payload = {"results": {"bindings": [row, dated, dated]}}
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(wikidata, "urlopen", respond)
    result = wikidata.fetch_board_memberships("https://www.wikidata.org/wiki/Q111")
    assert [b.has_verified_interval for b in result.memberships] == [False, True]
    assert result.memberships[1].end.isoformat() == "2024-06-30"
