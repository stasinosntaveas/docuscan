"""Learning-to-rank field extraction with gradient-boosted decision trees.

A document usually contains many amounts (line items, subtotal, tax, shipping, cash tendered,
change, card charge ...) and several dates. Instead of brittle "take the number after the word
TOTAL" rules, every candidate is described by layout / keyword / arithmetic features and a
gradient-boosted tree ensemble estimates P(field | candidate). A small joint decoder then picks
the most probable *consistent* assignment (e.g. subtotal + tax ≈ total).
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from docuscan.extraction.candidates import DateCandidate, MoneyCandidate, date_candidates, money_candidates

MONEY_LABELS = ["none", "total", "subtotal", "tax"]
DATE_LABELS = ["none", "issue_date", "due_date"]

MONEY_KW = {
    "total": r"\btota[l1]\b|tota[l1]$",
    "grand": r"grand",
    "due": r"\bdue\b",
    "balance": r"balance",
    "amount": r"amount",
    "subtotal": r"sub[\s-]?tota[l1]|net amount|excl",
    "tax": r"\b(tax|vat|gst|hst|mwst|iva|tva)\b",
    "incl": r"incl",
    "discount": r"discount",
    "shipping": r"shipping|delivery|freight",
    "change": r"change",
    "cash": r"cash|tender",
    "card": r"visa|master|amex|debit|card|\*{3}",
    "tip": r"\btip\b",
    "paid": r"paid",
    "remaining": r"remaining|outstanding",
    "percent": r"%",
    "qty": r"\d\s?x\s?\d",
    "credit": r"credit",
    "invoice": r"invoice",
}
DATE_KW = {
    "date": r"date|dated",
    "invoice": r"invoice|issue|issued",
    "due": r"\bdue\b|pay by|payment",
    "order": r"order",
    "delivery": r"deliver|required|ship",
    "period": r"period|from|to\b|-",
    "time": r"\d{1,2}:\d{2}",
    "valid": r"valid|expir",
}
_MONEY_RX = {k: re.compile(v, re.I) for k, v in MONEY_KW.items()}
_DATE_RX = {k: re.compile(v, re.I) for k, v in DATE_KW.items()}


def _kw(rx: dict[str, re.Pattern], text: str) -> list[float]:
    return [1.0 if r.search(text) else 0.0 for r in rx.values()]


def money_features(lines: list[str], cands: list[MoneyCandidate]) -> np.ndarray:
    if not cands:
        return np.zeros((0, 0))
    n = max(1, len(lines))
    values = [abs(c.value) for c in cands]
    vmax = max(values) or 1.0
    uniq = sorted(set(values), reverse=True)
    money_lines = sorted({c.line for c in cands})
    rows = []
    cents = {round(x * 100) for x in values}  # O(n) set lookups instead of O(n^3) scans
    for c in cands:
        v = abs(c.value)
        text = lines[c.line]
        label_part = text[: c.start]
        prev = lines[c.line - 1] if c.line > 0 else ""
        # arithmetic relations between amounts are a strong signal: total = subtotal + tax
        vc = round(v * 100)
        is_sum = any(a != vc and (vc - a) != vc and (vc - a) != a and (vc - a) in cents for a in cents if a)
        is_part = any(b and (vc + b) in cents and (vc + b) != vc for b in cents if b != vc)
        dup = sum(1 for x in values if abs(x - v) < 0.005)
        ml_idx = money_lines.index(c.line)
        rows.append(
            _kw(_MONEY_RX, label_part)
            + _kw(_MONEY_RX, prev)[:8]
            + [
                c.line / n,
                (n - c.line) / n,
                ml_idx / max(1, len(money_lines)),
                (len(money_lines) - ml_idx) / max(1, len(money_lines)),
                float(len(money_lines) - ml_idx),
                uniq.index(v) / max(1, len(uniq)),
                float(uniq.index(v)),
                1.0 if v == vmax else 0.0,
                v / vmax,
                math.log10(v + 1),
                1.0 if c.value < 0 else 0.0,
                1.0 if c.has_currency else 0.0,
                float(c.index_in_line),
                float(c.n_in_line),
                1.0 if c.index_in_line == c.n_in_line - 1 else 0.0,
                float(len(re.findall(r"[A-Za-z]{2,}", label_part))),
                1.0 if is_sum else 0.0,
                1.0 if is_part else 0.0,
                float(dup),
                1.0 if text.strip().isupper() else 0.0,
            ]
        )
    return np.array(rows, dtype=np.float32)


def date_features(lines: list[str], cands: list[DateCandidate]) -> np.ndarray:
    if not cands:
        return np.zeros((0, 0))
    n = max(1, len(lines))
    ords = sorted({c.value.toordinal() for c in cands})
    rows = []
    for c in cands:
        text = lines[c.line]
        prev = lines[c.line - 1] if c.line > 0 else ""
        o = c.value.toordinal()
        rank = ords.index(o)
        rows.append(
            _kw(_DATE_RX, text[: c.start])
            + _kw(_DATE_RX, text[c.end :])
            + _kw(_DATE_RX, prev)[:4]
            + [
                c.line / n,
                float(c.line),
                rank / max(1, len(ords) - 1) if len(ords) > 1 else 0.0,
                1.0 if rank == 0 else 0.0,
                1.0 if rank == len(ords) - 1 else 0.0,
                float(len(cands)),
                float(len(ords)),
                float(c.index_in_line),
                float(c.n_in_line),
                (o - ords[0]) / 30.0,
                (ords[-1] - o) / 30.0,
                float(sum(1 for x in cands if x.line < c.line)),
            ]
        )
    return np.array(rows, dtype=np.float32)


@dataclass
class RankedField:
    value: object
    confidence: float
    line: int
    raw: str


class FieldRanker:
    """Gradient-boosted trees that score candidates for money and date fields."""

    def __init__(self) -> None:
        params = dict(max_iter=250, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
        self.money_model = HistGradientBoostingClassifier(**params)
        self.date_model = HistGradientBoostingClassifier(**params)

    # ------------------------------------------------------------------ training
    @staticmethod
    def money_training_rows(lines: list[str], truth: dict, truth_lines: dict[str, int]):
        cands = money_candidates(lines)
        X = money_features(lines, cands)
        y = []
        for c in cands:
            label = 0
            for k, name in enumerate(MONEY_LABELS[1:], start=1):
                if name in truth and truth_lines.get(name) == c.line and abs(abs(c.value) - abs(truth[name])) < 0.005:
                    label = k
            y.append(label)
        return X, y

    @staticmethod
    def date_training_rows(lines: list[str], truth: dict, truth_lines: dict[str, int], order: str = "auto"):
        cands = date_candidates(lines, order)
        X = date_features(lines, cands)
        y = []
        for c in cands:
            label = 0
            for k, name in enumerate(DATE_LABELS[1:], start=1):
                if name in truth and truth_lines.get(name) == c.line and c.value.isoformat() == truth[name]:
                    label = k
            y.append(label)
        return X, y

    def fit(self, docs) -> FieldRanker:
        from docuscan.extraction.parsing import resolve_date_order

        Xm, ym, Xd, yd = [], [], [], []
        for d in docs:
            if d.doc_type in ("bank_statement", "other"):
                continue
            lines = d.text_lines
            X, y = self.money_training_rows(lines, d.truth, d.truth_lines)
            if len(y):
                Xm.append(X)
                ym += y
            X, y = self.date_training_rows(lines, d.truth, d.truth_lines, resolve_date_order(d.text))
            if len(y):
                Xd.append(X)
                yd += y
        self.money_model.fit(np.vstack(Xm), np.array(ym))
        self.date_model.fit(np.vstack(Xd), np.array(yd))
        return self

    # ------------------------------------------------------------------ inference
    @staticmethod
    def _proba(model, X: np.ndarray, n_labels: int) -> np.ndarray:
        p = np.zeros((X.shape[0], n_labels))
        p[:, model.classes_] = model.predict_proba(X)
        return p

    def rank_money(self, lines: list[str]) -> dict[str, RankedField]:
        cands = money_candidates(lines)
        if not cands:
            return {}
        P = self._proba(self.money_model, money_features(lines, cands), len(MONEY_LABELS))
        return self._decode_money(cands, P)

    @staticmethod
    def _decode_money(cands: list[MoneyCandidate], P: np.ndarray, k: int = 4) -> dict[str, RankedField]:
        """Joint decoding: choose total/subtotal/tax maximising probability + arithmetic consistency."""
        options: dict[str, list[int | None]] = {}
        for li, name in enumerate(MONEY_LABELS[1:], start=1):
            order = list(np.argsort(-P[:, li])[:k])
            options[name] = [None] + [int(i) for i in order if P[i, li] > 0.05]
        best, best_score = None, -1e9
        for t, s, x in itertools.product(options["total"], options["subtotal"], options["tax"]):
            chosen = [i for i in (t, s, x) if i is not None]
            if len(set(chosen)) != len(chosen):
                continue
            score = 0.0
            for idx, li in ((t, 1), (s, 2), (x, 3)):
                pmax = P[:, li].max()
                score += math.log(P[idx, li] + 1e-6) if idx is not None else math.log(max(1e-6, 1 - pmax))
            if t is not None and s is not None and x is not None:
                tv, sv, xv = abs(cands[t].value), abs(cands[s].value), abs(cands[x].value)
                if abs(sv + xv - tv) < 0.015 or abs(sv - tv) < 0.015:
                    score += 1.5
            if t is not None and s is not None and abs(cands[s].value) > abs(cands[t].value) + 0.01:
                score -= 2.0
            if t is not None and x is not None and abs(cands[x].value) >= abs(cands[t].value):
                score -= 3.0
            if score > best_score:
                best, best_score = (t, s, x), score
        out: dict[str, RankedField] = {}
        for name, idx, li in zip(("total", "subtotal", "tax"), best or (None, None, None), (1, 2, 3)):
            if idx is not None and P[idx, li] >= 0.2:
                c = cands[idx]
                out[name] = RankedField(abs(c.value), float(P[idx, li]), c.line, c.raw)
        return out

    def rank_dates(self, lines: list[str], order: str = "auto") -> dict[str, RankedField]:
        cands = date_candidates(lines, order)
        if not cands:
            return {}
        P = self._proba(self.date_model, date_features(lines, cands), len(DATE_LABELS))
        out: dict[str, RankedField] = {}
        used: set[int] = set()
        for li, name in enumerate(DATE_LABELS[1:], start=1):
            for i in np.argsort(-P[:, li]):
                if int(i) in used:
                    continue
                if P[i, li] >= 0.3:
                    c = cands[int(i)]
                    out[name] = RankedField(c.value.isoformat(), float(P[i, li]) * (0.85 if c.ambiguous else 1.0),
                                            c.line, c.raw)
                    used.add(int(i))
                break
        return out
