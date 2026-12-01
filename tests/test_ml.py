from docuscan import synth
from docuscan.ml.classifier import DocumentClassifier


def test_synthetic_docs_are_consistent():
    for t in synth.GENERATORS:
        for seed in range(20):
            d = synth.generate(t, seed=seed)
            assert d.doc_type == t and d.lines
            if t in ("invoice", "purchase_order", "credit_note") and "subtotal" in d.truth and "tax" in d.truth:
                assert 0 <= d.truth["tax"] <= d.truth["total"]
            if "iban" in d.truth:
                from docuscan.extraction.parsing import iban_is_valid
                assert iban_is_valid(d.truth["iban"])


def test_model_metrics_are_high(models):
    m = models.meta["metrics"]
    assert m["classifier_accuracy"] > 0.95
    assert m["total_accuracy"] > 0.95
    assert m["tax_accuracy"] > 0.9
    assert m["issue_date_accuracy"] > 0.9


def test_classifier_on_unseen_wording(models):
    clf = models.classifier
    assert clf.classify("TAX INVOICE\nInvoice No 77\nBill to: ACME\nTotal due 120.00").doc_type == "invoice"
    receipt = "CORNER SHOP\n12/01/2024 10:31\nMILK 1.20\nBREAD 2.10\nTOTAL 3.30\nCASH 5.00\nCHANGE 1.70"
    assert clf.classify(receipt).doc_type == "receipt"
    assert clf.classify("Dear Ms Smith,\nThank you for your letter.\nKind regards").doc_type == "other"
    c = clf.classify(receipt)
    assert abs(sum(c.probabilities.values()) - 1) < 1e-3 and c.explanation


def test_classifier_can_learn_new_examples():
    docs = synth.corpus(300, seed=1)
    clf = DocumentClassifier().fit([d.text for d in docs], [d.doc_type for d in docs])
    assert clf.feature_importances()


def test_ranker_prefers_total_over_cash_tendered(models):
    lines = ["SHOP", "01/02/2024", "APPLES 3.00", "SUBTOTAL 3.00", "TAX 0.24", "TOTAL 3.24", "CASH 20.00", "CHANGE 16.76"]
    got = models.ranker.rank_money(lines)
    assert got["total"].value == 3.24
    assert got["subtotal"].value == 3.00
    assert got["tax"].value == 0.24


def test_anomaly_detector_flags_strange_invoice(models):
    normal = {"total": 1180.0, "subtotal": 1000.0, "tax": 180.0, "issue_date": "2024-03-04", "due_date": "2024-04-03"}
    items = [{"amount": 600.0}, {"amount": 400.0}]
    weird = {"total": 990000.0, "subtotal": 500000.0, "tax": 490000.0, "issue_date": "2024-03-09", "due_date": "2025-12-01"}
    assert models.anomaly.score(weird, [{"amount": 500000.0}]) > models.anomaly.score(normal, items)
    assert models.anomaly.score(weird, [{"amount": 500000.0}]) > 0.98
