"""Document-type classifier.

A two-model ensemble:

* **Linear model on TF-IDF** (word uni/bigrams + character n-grams, the latter make it robust to
  OCR errors such as ``INV0ICE``): strong on vocabulary.
* **Random forest on structural features** (how many amounts, dates, line items, IBANs, percent
  signs, the vertical layout ...): strong on document *shape*, and interpretable through feature
  importances.

Probabilities are averaged (soft voting). ``explain`` returns the terms that pushed the decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from docuscan.extraction.parsing import IBAN_RE, find_amounts, find_dates
from docuscan.schemas import DOC_TYPES, Classification

KEYWORDS = {
    "kw_invoice": r"invoice|inv\.?\s?no|bill to",
    "kw_receipt": r"receipt|cashier|change|cash|thank you|visa|mastercard|auth code|trans\b",
    "kw_po": r"purchase order|p\.?o\.?\s?(no|number|#)|order date|deliver|ship to|authori[sz]ed",
    "kw_credit": r"credit (note|memo)|credited|refund|original invoice",
    "kw_statement": r"statement|opening balance|closing balance|account holder|withdrawal|deposit",
    "kw_total": r"\btotal\b",
    "kw_tax": r"\b(tax|vat|gst|hst|mwst)\b",
    "kw_due": r"\bdue\b|payment terms|net \d+",
    "kw_letter": r"dear|regards|sincerely|agenda|attendees|agreement|certif|tracking|newsletter",
}
STRUCT_FEATURES = list(KEYWORDS) + [
    "n_lines", "n_amounts", "n_dates", "amount_line_ratio", "date_line_ratio", "has_iban", "n_percent",
    "n_neg_amounts", "upper_ratio", "digit_ratio", "avg_line_len", "n_qty_x", "money_in_bottom_third",
]


def structural_features(text: str) -> list[float]:
    low = text.lower()
    lines = [line for line in text.splitlines() if line.strip()] or [""]
    n = len(lines)
    amounts_per_line = [find_amounts(line) for line in lines]
    n_amounts = sum(len(a) for a in amounts_per_line)
    dates_per_line = [len(find_dates(line)) for line in lines]
    letters = [c for c in text if c.isalpha()]
    feats = [float(len(re.findall(p, low))) for p in KEYWORDS.values()]
    feats += [
        float(n),
        float(n_amounts),
        float(sum(dates_per_line)),
        sum(1 for a in amounts_per_line if a) / n,
        sum(1 for d in dates_per_line if d) / n,
        1.0 if IBAN_RE.search(text.upper()) else 0.0,
        float(text.count("%")),
        float(sum(1 for a in amounts_per_line for x in a if x.value < 0)),
        sum(1 for c in letters if c.isupper()) / max(1, len(letters)),
        sum(1 for c in text if c.isdigit()) / max(1, len(text)),
        float(np.mean([len(line) for line in lines])),
        float(len(re.findall(r"\b\d+\s?x\s?\d", low))),
        sum(len(a) for a in amounts_per_line[int(n * 2 / 3) :]) / max(1, n_amounts),
    ]
    return feats


@dataclass
class DocumentClassifier:
    classes: list[str] = field(default_factory=lambda: list(DOC_TYPES))
    linear_weight: float = 0.6

    def __post_init__(self) -> None:
        self.vectorizer = FeatureUnion([
            ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=30000,
                                      token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b", lowercase=True)),
            ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True, min_df=3,
                                      max_features=30000, lowercase=True)),
        ])
        self.linear = LogisticRegression(C=4.0, max_iter=2000)
        self.forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=0, n_jobs=-1)

    def fit(self, texts: list[str], labels: list[str]) -> DocumentClassifier:
        X = self.vectorizer.fit_transform(texts)
        self.linear.fit(X, labels)
        self.forest.fit(np.array([structural_features(t) for t in texts]), labels)
        self.classes = list(self.linear.classes_)
        assert list(self.forest.classes_) == self.classes
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        X = self.vectorizer.transform(texts)
        p_lin = self.linear.predict_proba(X)
        p_rf = self.forest.predict_proba(np.array([structural_features(t) for t in texts]))
        return self.linear_weight * p_lin + (1 - self.linear_weight) * p_rf

    def predict(self, texts: list[str]) -> list[str]:
        return [self.classes[i] for i in self.predict_proba(texts).argmax(axis=1)]

    def explain(self, text: str, label: str, k: int = 6) -> list[str]:
        """Terms with the largest positive contribution to ``label`` in the linear model."""
        x = self.vectorizer.transform([text])
        ci = self.classes.index(label)
        contrib = x.multiply(self.linear.coef_[ci]).tocsr()
        names = self.vectorizer.get_feature_names_out()
        idx = contrib.indices[np.argsort(contrib.data)[::-1]]
        terms: list[str] = []
        for i in idx:
            name = names[i].split("__", 1)[-1]
            if names[i].startswith("words__") and name not in terms:
                terms.append(name)
            if len(terms) >= k:
                break
        return terms

    def classify(self, text: str) -> Classification:
        if not text.strip():
            probs = {c: (1.0 if c == "other" else 0.0) for c in self.classes}
            return Classification(doc_type="other", confidence=0.0, probabilities=probs, explanation=["empty document"])
        p = self.predict_proba([text])[0]
        best = int(p.argmax())
        label = self.classes[best]
        return Classification(
            doc_type=label,
            confidence=float(p[best]),
            probabilities={c: round(float(v), 4) for c, v in zip(self.classes, p)},
            explanation=self.explain(text, label),
        )

    def feature_importances(self) -> dict[str, float]:
        return dict(sorted(zip(STRUCT_FEATURES, self.forest.feature_importances_), key=lambda kv: -kv[1]))
