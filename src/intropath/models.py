"""Domain models shared by every pipeline stage."""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field

ME = "me"
"""Graph node id of the user who uploaded the contacts."""


class Position(BaseModel):
    org: str
    title: str | None = None
    start: date | None = None
    end: date | None = None  # None: still works there

    @property
    def is_current(self) -> bool:
        return self.end is None


class Education(BaseModel):
    school: str
    degree: str | None = None
    start_year: int | None = None
    end_year: int | None = None


class BoardMembership(BaseModel):
    """Membership of a board of directors."""

    org: str
    start: date | None = None
    end: date | None = None  # None: current membership



class Publication(BaseModel):
    """Publication identified by DOI or OpenAlex ID."""

    work_id: str
    title: str
    year: int | None = None
    doi: str | None = None
    source: str = "profile"




class Person(BaseModel):
    id: str
    name: str
    linkedin_url: str | None = None
    headline: str | None = None

    positions: list[Position] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)

    boards: list[BoardMembership] = Field(default_factory=list)
    publications: list[Publication] = Field(default_factory=list)



class SignalType(StrEnum):
    CONNECTION = "connection"  # 1st-degree LinkedIn connection
    MESSAGES = "messages"  # LinkedIn messages exchanged
    RECOMMENDATION = "recommendation"
    ENDORSEMENT = "endorsement"
    SHARED_EMPLOYER = "shared_employer"
    SHARED_SCHOOL = "shared_school"
    SHARED_BOARD = "shared_board"
    COAUTHOR = "coauthor"
    WORKS_AT = "works_at"  # last hop when the target is a company


class Signal(BaseModel):
    """One piece of evidence that two people know each other."""

    type: SignalType
    weight: float = Field(ge=0.0, le=1.0)
    evidence: str  # human-readable, shown in the UI and passed to the explainer
    source: str  # linkedin_export, profile, openalex, ...


class Edge(BaseModel):
    a: str
    b: str
    signal: Signal


class Hop(BaseModel):
    src: str
    dst: str
    strength: float
    signals: list[Signal]


class IntroPath(BaseModel):
    hops: list[Hop]
    strength: float

    @property
    def nodes(self) -> list[str]:
        return [self.hops[0].src, *(h.dst for h in self.hops)]
