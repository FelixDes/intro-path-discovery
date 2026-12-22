"""LLM extraction of career history from unstructured profile text or PDF.

Connections.csv has only the current company and title. Positions with dates,
education, and board memberships come from text or PDF files the user supplies:
a LinkedIn profile saved as PDF, a CV or a bio.
"""

from __future__ import annotations

import io
import re
from datetime import date

from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import DependencyError, PdfReadError, PyPdfError

from intropath.llm.client import StructuredLLM
from intropath.models import BoardMembership, Education, Person, Position

MAX_PROFILE_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 20
MAX_PROFILE_CHARS = 30_000

SYSTEM = """You extract structured career data from a person's profile text (a LinkedIn \
profile, a CV or a bio). Copy organization and school names exactly as written. Extract \
board of directors memberships into `boards` when explicitly stated. Use null for anything \
the text does not state; never guess dates."""


class ExtractedPosition(BaseModel):
    org: str
    title: str | None = None
    start: str | None = Field(None, description="YYYY-MM, or YYYY if only the year is given")
    end: str | None = Field(None, description="YYYY-MM or YYYY; null if this is a current job")


class ExtractedBoard(BaseModel):
    org: str
    start: str | None = Field(None, description="YYYY-MM, or YYYY if only the year is given")
    end: str | None = Field(None, description="YYYY-MM or YYYY; null if current board member")


class ExtractedProfile(BaseModel):
    name: str
    headline: str | None = None
    positions: list[ExtractedPosition] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)
    boards: list[ExtractedBoard] = Field(default_factory=list)


def read_profile_bytes(
    filename: str,
    data: bytes,
    *,
    max_bytes: int = MAX_PROFILE_BYTES,
    max_pages: int = MAX_PDF_PAGES,
    max_chars: int = MAX_PROFILE_CHARS,
) -> str:
    """Read profile text from a UTF-8 text/markdown file or a PDF file."""
    if len(data) > max_bytes:
        limit_mb = max_bytes // (1024 * 1024) or 1
        raise ValueError(f"Файл слишком большой (максимум {limit_mb} МБ).")
    if filename.casefold().endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(data))
            page_count = len(reader.pages)
        except (DependencyError, PdfReadError, PyPdfError, OSError, ValueError) as err:
            raise ValueError("Не удалось извлечь текст из PDF.") from err
        if page_count > max_pages:
            raise ValueError(f"PDF содержит слишком много страниц (максимум {max_pages}).")
        try:
            pages = [page.extract_text() or "" for page in reader.pages]
        except (DependencyError, PdfReadError, PyPdfError, OSError, ValueError) as err:
            raise ValueError("Не удалось извлечь текст из PDF.") from err
        text = "\n".join(part.strip() for part in pages if part.strip()).strip()
        if not text:
            raise ValueError("Не удалось извлечь текст из PDF.")
        if len(text) > max_chars:
            raise ValueError(f"Текст профиля слишком длинный (максимум {max_chars} символов).")
        return text

    text = data.decode("utf-8-sig").strip()
    if not text:
        raise ValueError("Файл профиля пуст.")
    if len(text) > max_chars:
        raise ValueError(f"Текст профиля слишком длинный (максимум {max_chars} символов).")
    return text


def extract_profile(llm: StructuredLLM, text: str, person_id: str) -> Person:
    if len(text) > MAX_PROFILE_CHARS:
        raise ValueError(f"Текст профиля слишком длинный (максимум {MAX_PROFILE_CHARS} символов).")
    raw = llm.structured(SYSTEM, text, ExtractedProfile, task="extract_profile")
    return Person(
        id=person_id,
        name=raw.name,
        headline=raw.headline,
        positions=[
            Position(org=p.org, title=p.title, start=parse_month(p.start), end=parse_month(p.end))
            for p in raw.positions
        ],
        education=raw.education,
        boards=[
            BoardMembership(org=b.org, start=parse_month(b.start), end=parse_month(b.end))
            for b in raw.boards
        ],
    )


def parse_month(value: str | None) -> date | None:
    """'2019-03-15' or '2019-03' -> 2019-03-01, '2019' -> 2019-01-01, else -> None."""
    match = re.fullmatch(r"(\d{4})(?:-(\d{1,2})(?:-\d{1,2})?)?", (value or "").strip())
    if match is None:
        return None
    year, month = int(match[1]), int(match[2] or 1)
    return date(year, month, 1) if year > 0 and 1 <= month <= 12 else None
