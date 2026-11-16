"""Signal weights and how they combine into edge strength.

A signal weight reads as "the probability that this evidence alone means the two people
know each other well enough for an introduction". The numbers below are starting
heuristics: they are meant to be fitted on the validation set, not trusted as is.
"""

from __future__ import annotations

import math
from datetime import date

from intropath.models import Signal, SignalType

LINKEDIN = "linkedin_export"
PROFILE = "profile"


def recency(last: date | None, as_of: date, half_life_years: float = 2.0) -> float:
    """1.0 for today, 0.5 after one half-life, 0.5 when the date is unknown."""
    if last is None:
        return 0.5
    years = max((as_of - last).days, 0) / 365.25
    return 0.5 ** (years / half_life_years)


def connection(connected_on: date | None) -> Signal:
    evidence = "LinkedIn connection"
    if connected_on:
        evidence += f" since {connected_on:%Y-%m}"
    return Signal(type=SignalType.CONNECTION, weight=0.3, evidence=evidence, source=LINKEDIN)


def messages(count: int, last: date, as_of: date) -> Signal:
    volume = min(1.0, math.log2(1 + count) / 5)  # saturates at ~30 messages
    weight = 0.85 * volume * recency(last, as_of)
    return Signal(
        type=SignalType.MESSAGES,
        weight=round(weight, 3),
        evidence=f"{count} LinkedIn messages, last one {last:%Y-%m}",
        source=LINKEDIN,
    )


def shared_employer(org: str, overlap_months: int | None) -> Signal:
    if overlap_months is None:  # both work there now, start dates unknown
        weight, evidence = 0.25, f"both currently at {org}"
    else:
        weight = 0.6 * min(1.0, overlap_months / 24)
        evidence = f"worked together at {org} for {overlap_months} months"
    return Signal(
        type=SignalType.SHARED_EMPLOYER, weight=round(weight, 3), evidence=evidence, source=PROFILE
    )


def shared_school(school: str, overlap_years: int) -> Signal:
    weight = 0.35 * min(1.0, overlap_years / 3)
    return Signal(
        type=SignalType.SHARED_SCHOOL,
        weight=round(weight, 3),
        evidence=f"studied at {school} at the same time ({overlap_years} years overlap)",
        source=PROFILE,
    )


def shared_board(org: str, overlap_months: int) -> Signal:
    """Score overlapping board memberships."""

    weight = 0.45 + 0.15 * min(1.0, overlap_months / 24)

    return Signal(
        type=SignalType.SHARED_BOARD,
        weight=round(weight, 3),
        evidence=(
            f"served together on the board of {org} "
            f"({overlap_months} months overlap)"
        ),
        source=PROFILE,
    )



def coauthor(
    title: str,
    year: int | None,
    source: str = PROFILE,
) -> Signal:
    when = f" ({year})" if year else ""

    return Signal(
        type=SignalType.COAUTHOR,
        weight=0.6,
        evidence=f"co-authored '{title}'{when}",
        source=source,
    )


def works_at(org: str, title: str | None, current: bool) -> Signal:
    role = f"{title} at {org}" if title else org
    return Signal(
        type=SignalType.WORKS_AT,
        weight=0.9 if current else 0.4,
        evidence=f"works as {role}" if current else f"used to work as {role}",
        source=PROFILE,
    )


def combine(signals: list[Signal]) -> float:
    """Noisy-OR: every signal is an independent chance that the two people know each other."""
    p_none = 1.0
    for s in signals:
        p_none *= 1.0 - s.weight
    return 1.0 - p_none
