"""Fetch publications from the OpenAlex API."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from pydantic import ValidationError

from intropath.models import Publication

API_ROOT = "https://api.openalex.org"

_AUTHOR_ID = re.compile(
    r"(?:https?://openalex\.org/)?(A\d+)/?",
    re.IGNORECASE,
)


class OpenAlexError(Exception):
    """OpenAlex lookup failed."""


@dataclass(frozen=True)
class AuthorWorks:
    author_id: str
    author_name: str
    total_works: int
    publications: list[Publication]


def normalize_author_id(value: str) -> str:
    match = _AUTHOR_ID.fullmatch(value.strip())

    if not match:
        raise OpenAlexError("Введите OpenAlex Author ID вида A5023888391.")

    return match.group(1).upper()


def _get_json(
    path: str,
    params: dict[str, str | int],
    api_key: str | None,
) -> dict:
    url = f"{API_ROOT}/{path}?{urlencode(params)}"

    headers = {"User-Agent": "IntroPathDiscovery/0.1"}

    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = Request(url, headers=headers)

    try:
        with urlopen(request, timeout=15) as response:
            payload = json.load(response)

    except HTTPError as exc:
        if exc.code == 404:
            raise OpenAlexError("Автор не найден. Проверьте Author ID.") from exc

        if exc.code == 429:
            raise OpenAlexError("Лимит OpenAlex исчерпан. Повторите позже.") from exc

        if exc.code in (401, 403):
            raise OpenAlexError("Проверьте API-ключ и его активацию.") from exc

        raise OpenAlexError(f"Ошибка OpenAlex: HTTP {exc.code}") from exc

    except (URLError, TimeoutError) as exc:
        raise OpenAlexError("Нет соединения с OpenAlex.") from exc

    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise OpenAlexError("OpenAlex вернул некорректный JSON.") from exc

    if not isinstance(payload, dict):
        raise OpenAlexError("Неожиданный формат ответа OpenAlex.")

    return payload


def fetch_author_works(
    author_id: str,
    api_key: str | None = None,
) -> AuthorWorks:
    """Fetch up to 100 latest works of an author."""

    author_id = normalize_author_id(author_id)

    author = _get_json(
        f"authors/{author_id}",
        {"select": "id,display_name"},
        api_key,
    )

    try:
        canonical_id = normalize_author_id(str(author["id"]))
        author_name = str(author["display_name"])
    except (KeyError, TypeError, ValueError) as exc:
        raise OpenAlexError("Неожиданный формат ответа OpenAlex.") from exc

    response = _get_json(
        "works",
        {
            "filter": (f"authorships.author.id:{canonical_id}"),
            "sort": "publication_date:desc",
            "per_page": 100,
            "select": ("id,display_name,publication_year,doi"),
        },
        api_key,
    )

    publications = []
    results = response.get("results", [])
    if not isinstance(results, list):
        raise OpenAlexError("Неожиданный формат ответа OpenAlex.")

    try:
        for item in results:
            if not isinstance(item, dict) or not item.get("id") or not item.get("display_name"):
                continue

            publication = Publication(
                work_id=item["id"],
                title=item["display_name"],
                year=item.get("publication_year"),
                doi=item.get("doi"),
                source="openalex",
            )

            publications.append(publication)

        meta = response.get("meta")
        raw_count = meta.get("count") if isinstance(meta, dict) else None
        total = int(raw_count) if raw_count is not None else len(publications)
    except (TypeError, ValueError, ValidationError) as exc:
        raise OpenAlexError("Неожиданный формат ответа OpenAlex.") from exc

    return AuthorWorks(
        author_id=canonical_id,
        author_name=author_name,
        total_works=total,
        publications=publications,
    )
