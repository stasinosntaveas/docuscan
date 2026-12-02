"""Unsupervised anomaly detection on extracted documents (Isolation Forest).

Flags documents whose numbers look unlike normal business documents: odd tax rates, a single
round-number line item worth the whole invoice, payment terms of 300 days, weekend issue dates
combined with huge totals ... It complements the deterministic validation rules and is a cheap
first line of defence against invoice fraud and extraction mistakes.
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
from sklearn.ensemble import IsolationForest

FEATURES = ["log_total", "tax_rate", "n_items", "days_to_due", "round_total", "weekend", "max_item_share",
            "items_vs_subtotal"]


def anomaly_features(fields: dict, line_items: list[dict]) -> list[float] | None:
    total = fields.get("total")
    if total is None:
        return None
    total = abs(float(total))
    tax = fields.get("tax")
    sub = fields.get("subtotal")
    if tax is not None and sub:
        rate = float(tax) / float(sub)
    elif tax is not None and total > float(tax):
        rate = float(tax) / (total - float(tax))
    else:
        rate = 0.0
    issue, due = fields.get("issue_date"), fields.get("due_date")
    days = -1.0
    weekend = 0.0
    if issue:
        try:
            di = date.fromisoformat(issue)
            weekend = 1.0 if di.weekday() >= 5 else 0.0
            if due:
                days = float((date.fromisoformat(due) - di).days)
        except ValueError:
            pass
    amounts = [abs(float(i["amount"])) for i in line_items if i.get("amount") is not None]
    base = float(sub) if sub else total
    return [
        math.log10(total + 1),
        min(rate, 1.0),
        float(len(amounts)),
        days,
        1.0 if total >= 100 and total % 100 == 0 else 0.0,
        weekend,
        max(amounts) / base if amounts and base else 0.0,
        sum(amounts) / base if amounts and base else 1.0,
    ]


class AnomalyDetector:
    def __init__(self, contamination: float = 0.01) -> None:
        self.model = IsolationForest(n_estimators=200, contamination=contamination, random_state=0)
        self._train_scores: np.ndarray | None = None

    def fit(self, rows: list[list[float]]) -> AnomalyDetector:
        X = np.array(rows, dtype=float)
        self.model.fit(X)
        self._train_scores = np.sort(-self.model.score_samples(X))
        return self

    def score(self, fields: dict, line_items: list[dict]) -> float | None:
        """0..1 — the share of normal training documents that look *less* unusual than this one."""
        feats = anomaly_features(fields, line_items)
        if feats is None or self._train_scores is None:
            return None
        s = -self.model.score_samples(np.array([feats]))[0]
        return float(np.searchsorted(self._train_scores, s) / len(self._train_scores))
