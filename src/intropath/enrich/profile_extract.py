"""LLM extraction of career history from unstructured profile text.

Connections.csv has only the current company and title. Positions with dates and
education come from text the user supplies: a LinkedIn profile saved as PDF, a CV or a
bio. This stage turns that text into a Person that the graph builder can use.
"""

from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel, Field

from intropath.llm.client import StructuredLLM
from intropath.models import Education, Person, Position

SYSTEM = """You extract structured career data from a person's profile text (a LinkedIn \
profile, a CV or a bio). Copy organization and school names exactly as written. Use null \
for anything the text does not state; never guess dates."""


class ExtractedPosition(BaseModel):
    org: str
    title: str | None = None
    start: str | None = Field(None, description="YYYY-MM, or YYYY if only the year is given")
    end: str | None = Field(None, description="YYYY-MM or YYYY; null if this is a current job")


class ExtractedProfile(BaseModel):
    name: str
    headline: str | None = None
    positions: list[ExtractedPosition] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)


def extract_profile(llm: StructuredLLM, text: str, person_id: str) -> Person:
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
    )


def parse_month(value: str | None) -> date | None:
    """'2019-03' -> 2019-03-01, '2019' -> 2019-01-01, anything else -> None."""
    match = re.fullmatch(r"(\d{4})(?:-(\d{1,2}))?", (value or "").strip())
    if match is None:
        return None
    year, month = int(match[1]), int(match[2] or 1)
    return date(year, month, 1) if year > 0 and 1 <= month <= 12 else None
