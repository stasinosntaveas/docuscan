"""Training, persistence and loading of the model bundle."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import sklearn

from docuscan import synth
from docuscan.ml.anomaly import AnomalyDetector, anomaly_features
from docuscan.ml.classifier import DocumentClassifier
from docuscan.ml.ranker import FieldRanker

log = logging.getLogger(__name__)

MODEL_FORMAT = 2  # bump when features change so stale caches are retrained
BUNDLE_FILE = "bundle.joblib"
META_FILE = "meta.json"


@dataclass
class ModelBundle:
    classifier: DocumentClassifier
    ranker: FieldRanker
    anomaly: AnomalyDetector
    meta: dict = field(default_factory=dict)

    def save(self, model_dir: str | Path) -> Path:
        path = Path(model_dir)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump({"classifier": self.classifier, "ranker": self.ranker, "anomaly": self.anomaly},
                    path / BUNDLE_FILE, compress=3)
        (path / META_FILE).write_text(json.dumps(self.meta, indent=2))
        return path


def _split(docs, ratio: float = 0.85):
    k = int(len(docs) * ratio)
    return docs[:k], docs[k:]


def train(n_docs: int = 4000, seed: int = 7, extra_examples: list[tuple[str, str]] | None = None,
          noise: float = 0.015) -> ModelBundle:
    """Train every model on a synthetic corpus (+ optional labelled customer feedback)."""
    t0 = time.time()
    docs = synth.corpus(n_docs, seed=seed, noise=noise)
    train_docs, test_docs = _split(docs)

    texts = [d.text for d in train_docs]
    labels = [d.doc_type for d in train_docs]
    if extra_examples:
        texts += [t for t, _ in extra_examples]
        labels += [lbl for _, lbl in extra_examples]
    clf = DocumentClassifier().fit(texts, labels)
    preds = clf.predict([d.text for d in test_docs])
    clf_acc = sum(p == d.doc_type for p, d in zip(preds, test_docs)) / max(1, len(test_docs))

    ranker = FieldRanker().fit(train_docs)
    hits = {"total": [0, 0], "subtotal": [0, 0], "tax": [0, 0], "issue_date": [0, 0], "due_date": [0, 0]}
    from docuscan.extraction.parsing import resolve_date_order

    for d in test_docs:
        if d.doc_type in ("bank_statement", "other"):
            continue
        got = ranker.rank_money(d.text_lines)
        got.update(ranker.rank_dates(d.text_lines, resolve_date_order(d.text)))
        for name in hits:
            if name in d.truth:
                hits[name][1] += 1
                g = got.get(name)
                if g is not None and (g.value == d.truth[name] or (isinstance(g.value, float) and abs(g.value - d.truth[name]) < 0.005)):
                    hits[name][0] += 1

    rows = []
    for d in train_docs:
        if d.doc_type in ("invoice", "receipt", "purchase_order", "credit_note"):
            f = anomaly_features(d.truth, d.line_items)
            if f is not None:
                rows.append(f)
    anomaly = AnomalyDetector().fit(rows)

    meta = {
        "format": MODEL_FORMAT,
        "sklearn": sklearn.__version__,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_docs": n_docs,
        "n_feedback_examples": len(extra_examples or []),
        "seconds": round(time.time() - t0, 1),
        "metrics": {
            "classifier_accuracy": round(clf_acc, 4),
            **{f"{k}_accuracy": round(ok / n, 4) for k, (ok, n) in hits.items() if n},
        },
    }
    log.info("trained models in %.1fs: %s", meta["seconds"], meta["metrics"])
    return ModelBundle(clf, ranker, anomaly, meta)


_lock = threading.Lock()
_cache: dict[str, ModelBundle] = {}


def load(model_dir: str | Path, auto_train: bool = True) -> ModelBundle:
    """Load the bundle from ``model_dir``; train and save it on first use (or after an upgrade)."""
    key = str(Path(model_dir).resolve())
    with _lock:
        if key in _cache:
            return _cache[key]
        path = Path(model_dir)
        bundle = None
        meta_path = path / META_FILE
        if meta_path.exists() and (path / BUNDLE_FILE).exists():
            meta = json.loads(meta_path.read_text())
            if meta.get("format") == MODEL_FORMAT and meta.get("sklearn") == sklearn.__version__:
                parts = joblib.load(path / BUNDLE_FILE)
                bundle = ModelBundle(parts["classifier"], parts["ranker"], parts["anomaly"], meta)
            else:
                log.warning("model cache in %s is stale (%s); retraining", path, meta)
        if bundle is None:
            if not auto_train:
                raise FileNotFoundError(f"no trained models in {path}; run `docuscan train`")
            log.info("no trained models found in %s; training on synthetic data (one-off)", path)
            bundle = train()
            try:
                bundle.save(path)
            except OSError as exc:  # read-only filesystem: keep the in-memory models
                log.warning("could not save models to %s: %s", path, exc)
        _cache[key] = bundle
        return bundle


def clear_cache() -> None:
    with _lock:
        _cache.clear()
