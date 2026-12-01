"""Candidate generation: every money amount and date in a document becomes a candidate that the
ML rankers score for the fields total / subtotal / tax and issue_date / due_date."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from docuscan.extraction.parsing import find_amounts, find_dates


@dataclass
class MoneyCandidate:
    line: int
    value: float
    raw: str
    start: int
    end: int
    has_currency: bool
    index_in_line: int
    n_in_line: int


@dataclass
class DateCandidate:
    line: int
    value: date
    raw: str
    start: int
    end: int
    index_in_line: int
    n_in_line: int
    ambiguous: bool


def money_candidates(lines: list[str]) -> list[MoneyCandidate]:
    out: list[MoneyCandidate] = []
    for i, text in enumerate(lines):
        amounts = find_amounts(text)
        for j, a in enumerate(amounts):
            out.append(MoneyCandidate(i, a.value, a.raw, a.start, a.end, a.has_currency, j, len(amounts)))
    return out


def date_candidates(lines: list[str], order: str = "auto") -> list[DateCandidate]:
    out: list[DateCandidate] = []
    for i, text in enumerate(lines):
        dates = find_dates(text, order)
        for j, d in enumerate(dates):
            out.append(DateCandidate(i, d.value, d.raw, d.start, d.end, j, len(dates), d.ambiguous))
    return out
