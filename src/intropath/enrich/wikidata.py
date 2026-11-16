"""Retrieve board-director memberships from Wikidata (P3320).

The query is intentionally narrowly scoped to one confirmed Wikidata person ID.
An undated membership is displayed for review but is not eligible for graph
import: the existing graph treats a missing end date as ongoing membership.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

WIKIDATA_QUERY_URL = "https://query.wikidata.org/sparql"
USER_AGENT = (
    "IntroPathDiscovery/0.1 "
    "(educational project; https://github.com/FelixDes/intro-path-discovery)"
)


class WikidataError(Exception):
    """The Wikidata lookup could not be completed."""


@dataclass(frozen=True)
class BoardRecord:
    org_id: str
    org_name: str
    start: date | None
    end: date | None

    @property
    def has_verified_interval(self) -> bool:
        """Only explicitly dated start AND end are usable in the graph."""
        return self.start is not None and self.end is not None and self.start <= self.end


@dataclass(frozen=True)
class WikidataBoards:
    person_id: str
    person_name: str
    memberships: list[BoardRecord]


def normalize_person_id(value: str) -> str:
    """Accept Q42 or a Wikidata entity/page URL, reject other input."""
    raw = value.strip()
    match = re.fullmatch(
        r"(?:https?://(?:www\.)?wikidata\.org/(?:wiki/|entity/))?(Q\d+)/?",
        raw,
        flags=re.IGNORECASE,
    )
    if not match:
        raise WikidataError("Введите Wikidata ID человека, например Q42.")
    return match.group(1).upper()


def _entity_id(uri: str) -> str | None:
    match = re.fullmatch(r"https?://www\.wikidata\.org/entity/(Q\d+)", uri)
    return match.group(1) if match else None


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        # Some Wikidata dates do not have day precision or are BCE dates.
        return None


def _query_for_person(person_id: str) -> str:
    """P3320 points from the organization to the board member."""
    return f"""
SELECT DISTINCT ?personLabel ?org ?orgLabel ?start ?end WHERE {{
    VALUES ?person {{ wd:{person_id} }}
    OPTIONAL {{
        ?org p:P3320 ?statement .
        ?statement ps:P3320 ?person .
        FILTER NOT EXISTS {{
            ?statement wikibase:rank wikibase:DeprecatedRank .
        }}
        OPTIONAL {{ ?statement pq:P580 ?start . }}
        OPTIONAL {{ ?statement pq:P582 ?end . }}
    }}
    SERVICE wikibase:label {{
        bd:serviceParam wikibase:language "ru,en" .
    }}
}}
LIMIT 101
"""


def fetch_board_memberships(person_id: str) -> WikidataBoards:
    """Look up a confirmed person by Wikidata ID; do not match by name."""
    person_id = normalize_person_id(person_id)
    params = urlencode({"query": _query_for_person(person_id), "format": "json"})
    req = Request(
        f"{WIKIDATA_QUERY_URL}?{params}",
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/sparql-results+json",
        },
    )

    try:
        with urlopen(req, timeout=20) as response:
            payload = json.load(response)
    except HTTPError as exc:
        if exc.code == 429:
            raise WikidataError("Wikidata временно ограничила запросы. Повторите позже.") from exc
        raise WikidataError(f"Wikidata вернула ошибку HTTP {exc.code}.") from exc
    except (URLError, TimeoutError) as exc:
        raise WikidataError("Не удалось связаться с Wikidata.") from exc
    except (ValueError, UnicodeDecodeError) as exc:
        raise WikidataError("Wikidata вернула некорректный ответ.") from exc

    try:
        rows = payload["results"]["bindings"]
        if not isinstance(rows, list):
            raise TypeError("Invalid bindings")
    except (TypeError, KeyError) as exc:
        raise WikidataError("Неожиданный формат ответа Wikidata.") from exc

    person_name = person_id
    boards: dict[tuple[str, date | None, date | None], BoardRecord] = {}

    for row in rows:
        person_name = row.get("personLabel", {}).get("value", person_name)
        org_uri = row.get("org", {}).get("value", "")
        org_id = _entity_id(org_uri)
        if not org_id:
            continue

        org_name = row.get("orgLabel", {}).get("value", org_id)
        start = _parse_date(row.get("start", {}).get("value"))
        end = _parse_date(row.get("end", {}).get("value"))
        boards[(org_id, start, end)] = BoardRecord(
            org_id=org_id,
            org_name=org_name,
            start=start,
            end=end,
        )

    return WikidataBoards(
        person_id=person_id,
        person_name=person_name,
        memberships=list(boards.values()),
    )
