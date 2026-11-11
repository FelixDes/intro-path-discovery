"""Parse the LinkedIn data export (Settings -> Data privacy -> Get a copy of your data).

Only the files needed for 1st-degree signals are read: Connections.csv (required) and
messages.csv (optional). Parsers take file text, not paths, so the UI can pass uploads.
"""

from __future__ import annotations

import csv
import io
import logging
import re
from collections import Counter
from datetime import date, datetime
from pathlib import Path

from intropath.graph import scoring
from intropath.models import ME, Edge, Person, Position

log = logging.getLogger(__name__)

CONNECTIONS_FILE = "Connections.csv"
MESSAGES_FILE = "messages.csv"


class ExportFormatError(ValueError):
    """The file does not look like the expected LinkedIn export file."""


def profile_id(url: str) -> str:
    """https://www.linkedin.com/in/jane-doe-1a2b/ -> jane-doe-1a2b"""
    return url.strip().rstrip("/").rsplit("/", 1)[-1].lower()


def _rows(text: str, first_column: str) -> list[dict[str, str]]:
    # Connections.csv starts with a free-text "Notes:" block before the real header.
    match = re.search(rf"^{re.escape(first_column)},", text, re.MULTILINE)
    if match is None:
        raise ExportFormatError(f"no header row starting with {first_column!r}")
    return list(csv.DictReader(io.StringIO(text[match.start() :])))


def parse_connections(text: str) -> tuple[list[Person], list[Edge]]:
    people, edges = [], []
    for row in _rows(text, "First Name"):
        url = (row.get("URL") or "").strip()
        name = f"{row.get('First Name') or ''} {row.get('Last Name') or ''}".strip()
        if not url or not name:
            log.warning("skipping connection without URL or name")
            continue
        company = (row.get("Company") or "").strip()
        title = (row.get("Position") or "").strip() or None
        person = Person(
            id=profile_id(url),
            name=name,
            linkedin_url=url,
            headline=title,
            positions=[Position(org=company, title=title)] if company else [],
        )
        people.append(person)
        connected_on = _parse_date(row.get("Connected On"), "%d %b %Y")
        edges.append(Edge(a=ME, b=person.id, signal=scoring.connection(connected_on)))
    log.info("parsed %d connections", len(people))
    return people, edges


def parse_messages(text: str, as_of: date) -> list[Edge]:
    """One MESSAGES signal per counterpart, from message count and recency."""
    rows = _rows(text, "CONVERSATION ID")
    participants = [_participants(row) for row in rows]
    # The export owner takes part in every conversation, so they are the most frequent URL.
    seen = Counter(url for urls in participants for url in urls)
    if not seen:
        return []
    owner = seen.most_common(1)[0][0]

    counts: Counter[str] = Counter()
    last: dict[str, date] = {}
    for row, urls in zip(rows, participants, strict=True):
        sent = _parse_date((row.get("DATE") or "")[:10], "%Y-%m-%d")
        for url in urls - {owner}:
            pid = profile_id(url)
            counts[pid] += 1
            if sent and (pid not in last or sent > last[pid]):
                last[pid] = sent

    edges = [
        Edge(a=ME, b=pid, signal=scoring.messages(n, last[pid], as_of))
        for pid, n in counts.items()
        if pid in last
    ]
    log.info("parsed %d messages with %d people", len(rows), len(edges))
    return edges


def read_export(export_dir: Path, as_of: date) -> tuple[list[Person], list[Edge]]:
    """Read an unpacked export directory."""
    people, edges = parse_connections(_read(export_dir / CONNECTIONS_FILE))
    messages = export_dir / MESSAGES_FILE
    if messages.exists():
        edges += parse_messages(_read(messages), as_of)
    return people, edges


def _participants(row: dict[str, str]) -> set[str]:
    raw = f"{row.get('SENDER PROFILE URL') or ''} {row.get('RECIPIENT PROFILE URLS') or ''}"
    return {url for url in re.split(r"[\s,]+", raw) if url}


def _parse_date(value: str | None, fmt: str) -> date | None:
    if not value or not value.strip():
        return None
    try:
        return datetime.strptime(value.strip(), fmt).date()
    except ValueError:
        log.warning("unparseable date %r", value)
        return None


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")
