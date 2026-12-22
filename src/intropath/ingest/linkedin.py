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
from urllib.parse import unquote, urlsplit

from intropath.graph import scoring
from intropath.models import ME, Edge, Person, Position

log = logging.getLogger(__name__)

CONNECTIONS_FILE = "Connections.csv"
MESSAGES_FILE = "messages.csv"
RESERVED_IDS = frozenset({ME, "target:company"})
_MONTHS_EN = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


class ExportFormatError(ValueError):
    """The file does not look like the expected LinkedIn export file."""


def is_valid_person_id(pid: str) -> bool:
    """True for non-empty, whitespace-free IDs that do not collide with reserved nodes."""
    cleaned = pid.strip()
    return (
        bool(cleaned)
        and not any(char.isspace() for char in cleaned)
        and cleaned.casefold() not in RESERVED_IDS
    )


def profile_id(url: str) -> str:
    """https://www.linkedin.com/in/jane-doe-1a2b/en -> jane-doe-1a2b"""
    raw = url.strip()
    if not raw:
        return ""
    if "://" not in raw and raw.casefold().startswith(("linkedin.com/", "www.linkedin.com/")):
        raw = f"https://{raw}"
    try:
        parsed = urlsplit(raw)
        host = (parsed.hostname or "").casefold()
        path = parsed.path.rstrip("/")
    except ValueError:
        return ""
    if host != "linkedin.com" and not host.endswith(".linkedin.com"):
        return ""
    segments = [seg for seg in path.split("/") if seg]
    slug = ""
    for marker in ("in", "pub"):
        if marker in segments:
            idx = segments.index(marker)
            if idx + 1 < len(segments):
                slug = segments[idx + 1]
            break
    if not slug:
        return ""
    decoded = unquote(slug).strip()
    if not decoded or any(char.isspace() for char in decoded):
        return ""
    return decoded.casefold()


def _rows(text: str, required: tuple[str, ...]) -> list[dict[str, str]]:
    # LinkedIn can prefix the CSV with free-text (possibly multi-line quoted) notes.
    stream = io.StringIO(text.lstrip("\ufeff"), newline="")
    try:
        reader = csv.reader(stream)
        for columns in reader:
            if required[0] in columns:
                break
        else:
            raise ExportFormatError(f"Не найден заголовок CSV с полем {required[0]}.")
        missing = [field for field in required if field not in columns]
        if missing:
            raise ExportFormatError("В CSV отсутствуют столбцы: " + ", ".join(missing))
        if len(set(columns)) != len(columns):
            raise ExportFormatError("В заголовке CSV повторяется столбец.")
        rows = list(csv.DictReader(stream, fieldnames=columns, strict=True))
        if any(None in row for row in rows):
            raise ExportFormatError("В строке CSV больше значений, чем столбцов.")
        return rows
    except csv.Error as err:
        raise ExportFormatError("Некорректные кавычки или структура CSV.") from err


def parse_connections(text: str) -> tuple[list[Person], list[Edge]]:
    people, edges = [], []
    seen = set()
    rows = _rows(text, ("First Name", "Last Name", "URL"))
    for row in rows:
        url = (row.get("URL") or "").strip()
        name = " ".join((f"{row['First Name'] or ''} {row['Last Name'] or ''}").split())
        pid = profile_id(url)
        if not name or not is_valid_person_id(pid) or pid in seen:
            continue
        seen.add(pid)
        company = (row.get("Company") or "").strip()
        title = (row.get("Position") or "").strip() or None
        person = Person(
            id=pid,
            name=name,
            linkedin_url=url,
            headline=title,
            positions=[Position(org=company, title=title)] if company else [],
        )
        people.append(person)
        connected_on = _parse_date(row.get("Connected On"), "%d %b %Y")
        edges.append(Edge(a=ME, b=person.id, signal=scoring.connection(connected_on)))
    if rows and not people:
        raise ExportFormatError("В CSV нет контактов с именем и URL профиля.")
    log.info("parsed %d connections", len(people))
    return people, edges


def parse_messages(text: str, as_of: date, contacts: set[str] | None = None) -> list[Edge]:
    """One MESSAGES signal per counterpart, from message count and recency."""
    rows = _rows(text, ("CONVERSATION ID", "SENDER PROFILE URL", "RECIPIENT PROFILE URLS", "DATE"))
    participants = [_participants(row) for row in rows]
    # The export owner takes part in every conversation, so they are the most frequent URL.
    seen = Counter(url for urls in participants for url in urls)
    if not seen:
        return []
    most_rows = max(seen.values())
    owners = {pid for pid, count in seen.items() if count == most_rows}
    if contacts:
        owners -= contacts
    if len(owners) != 1:
        log.warning("Не удалось однозначно определить владельца переписки. Сигнал пропущен.")
        return []
    owner = owners.pop()

    counts: Counter[str] = Counter()
    last: dict[str, date] = {}
    for row, urls in zip(rows, participants, strict=True):
        sent = _parse_date((row.get("DATE") or "")[:10], "%Y-%m-%d")
        if owner not in urls:
            continue
        for pid in sorted(urls - {owner}):
            if not is_valid_person_id(pid):
                continue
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
        edges += parse_messages(_read(messages), as_of, {p.id for p in people})
    return people, edges


def _participants(row: dict[str, str]) -> set[str]:
    raw = f"{row.get('SENDER PROFILE URL') or ''} {row.get('RECIPIENT PROFILE URLS') or ''}"
    return {profile_id(url) for url in re.split(r"[\s,]+", raw) if url} - {""}


def _parse_date(value: str | None, fmt: str) -> date | None:
    if not value or not value.strip():
        return None
    cleaned = value.strip()
    if fmt == "%d %b %Y":
        match = re.fullmatch(r"(\d{1,2})\s+([A-Za-z]{3})\s+(\d{4})", cleaned)
        if not match or match[2].casefold() not in _MONTHS_EN:
            log.warning("Пропущена некорректная дата в CSV.")
            return None
        try:
            return date(int(match[3]), _MONTHS_EN[match[2].casefold()], int(match[1]))
        except ValueError:
            log.warning("Пропущена некорректная дата в CSV.")
            return None
    try:
        return datetime.strptime(cleaned, fmt).date()
    except ValueError:
        log.warning("Пропущена некорректная дата в CSV.")
        return None


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")
