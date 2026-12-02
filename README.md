# DocuScan

**AI document scanner for invoices, receipts, purchase orders, credit notes and bank statements.**
Send a PDF, a scan or a phone photo; get back clean, validated JSON or CSV with the vendor, dates,
totals, tax, line items, IBAN and more, plus a confidence score that tells you when a human should look.

DocuScan ships as three things built on one engine:

| | |
|---|---|
| **CLI** | `docuscan scan invoices/ -f csv -o out.csv`: batch-process folders locally, no server needed |
| **HTTP API** | Multi-tenant SaaS service: accounts, API keys, scopes, plans and quotas, usage metering, webhooks, audit log |
| **Web app** | Drag-and-drop upload, results with per-field confidence, inline corrections, CSV export |

## The AI inside

DocuScan combines several AI techniques, each where it genuinely earns its place:

| Concept | Where | What it does |
|---|---|---|
| **Computer vision** (OpenCV) | `vision/preprocess.py` | Finds the page in a photo (edges + contours), undoes the perspective with a homography, detects 90/180° orientation, deskews with a projection-profile search, removes shadows by background division, scores blur/brightness/contrast |
| **OCR** (Tesseract LSTM) | `vision/ocr.py` | Word boxes + confidences, regrouped into visual rows so labels and right-aligned amounts stay together; checksum- and pattern-guided repair of common OCR mistakes |
| **Text classification** (TF-IDF + logistic regression) | `ml/classifier.py` | Word and character n-grams (robust to `INV0ICE`-style OCR noise) |
| **Decision-tree ensembles** (random forest) | `ml/classifier.py` | Classifies document *shape* (amount density, date count, layout); soft-voted with the linear model and explainable through feature importances |
| **Learning to rank** (gradient-boosted trees) | `ml/ranker.py` | Scores every amount and date on the page as total / subtotal / tax / issue date / due date using keyword, layout and arithmetic features |
| **Constrained joint decoding** | `ml/ranker.py` | Picks the most probable *consistent* assignment (subtotal + tax ≈ total, tax < total) instead of independent argmaxes |
| **Anomaly detection** (Isolation Forest) | `ml/anomaly.py` | Flags documents whose numbers look unlike normal business documents: a first line of defence against fraud and extraction errors |
| **Synthetic data generation** | `synth.py` | Generates realistic labelled documents in 6 currencies and many layouts, then renders and "photographs" them, so models train without any customer data |
| **Human-in-the-loop learning** | API `PATCH /v1/documents/{id}` + `docuscan train --feedback` | Reviewer corrections are stored and can be fed back into training |

Deterministic layers sit around the models: robust parsers for international number and date formats,
IBAN mod-97 validation, VAT ID patterns, arithmetic and date-logic checks, and duplicate detection.

## Accuracy

Measured with `docuscan eval` on held-out synthetic documents (a different random seed from training):

| Input | Docs | Doc type | Total | Subtotal | Tax | Issue date | Due date | Doc number | Vendor | IBAN |
|---|---|---|---|---|---|---|---|---|---|---|
| Text / digital PDF | 300 | 100% | 100% | 100% | 100% | 98.7% | 100% | 100% | 100% | 100% |
| Clean scan → OCR | 80 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Simulated phone photo → CV → OCR | 80 | 100% | 98.5% | 100% | 98.4% | 98.5% | 100% | 95.4% | 95.8% | 100% |

Photos take about 2 seconds per page on one CPU core (preprocessing ~1 s, OCR ~1 s); digital PDFs and text take milliseconds.
The remaining date errors are genuinely ambiguous dates such as 03/04/2024 on documents with no other clue.

Synthetic benchmarks are optimistic: real documents are more varied. Collect corrections through the
review flow and retrain with `docuscan train --feedback $DOCUSCAN_DATABASE_URL` to adapt to your customers.

## Quick start

```bash
# System dependency: Tesseract OCR (only needed for images and scanned PDFs)
sudo apt install tesseract-ocr        # macOS: brew install tesseract

pip install -e ".[dev]"
docuscan train                         # optional; otherwise models train automatically on first use (~20 s)

docuscan synth --out samples --n 6 --format photo   # make some demo documents
docuscan scan samples/                              # pretty table
docuscan scan samples/ -f csv -o results.csv        # spreadsheet
docuscan scan invoice.pdf -f json                   # full JSON
docuscan classify samples/                          # type + the terms that decided it
docuscan eval --n 100 --mode photo                  # measure accuracy
```

Python API:

```python
import docuscan

result = docuscan.scan("invoice.pdf")
result.doc_type             # "invoice"
result.value("total")       # 1542.6
result.fields["issue_date"] # FieldValue(value="2024-03-14", confidence=0.97, method="ml", ...)
result.needs_review         # False
result.issues               # [Issue(code="totals_mismatch", ...)] when something does not add up
```

## Running the SaaS service

```bash
export DOCUSCAN_SECRET_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(48))")
export DOCUSCAN_ADMIN_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(24))")
docuscan serve                        # http://localhost:8000 (web app), /docs (OpenAPI)
```

Or with Docker and PostgreSQL:

```bash
cp .env.example .env                  # set the secrets
docker compose up -d --build
```

Using the API:

```bash
# Sign up: creates a tenant, its owner and a first API key
curl -s localhost:8000/v1/auth/signup -H 'content-type: application/json' \
  -d '{"company":"Acme","email":"me@acme.com","password":"a-long-password"}'

# Scan a document
curl -s localhost:8000/v1/documents -H "Authorization: Bearer $KEY" -F file=@invoice.pdf

# Asynchronous mode for large files (poll GET /v1/documents/{id} or configure a webhook)
curl -s "localhost:8000/v1/documents?mode=async" -H "Authorization: Bearer $KEY" -F file=@statement.pdf

# Export everything as CSV
curl -s "localhost:8000/v1/documents/export?format=csv" -H "Authorization: Bearer $KEY" -o export.csv
```

Or from the CLI against a server: `DOCUSCAN_API_URL=... DOCUSCAN_API_KEY=... docuscan remote scan invoices/`.

See [docs/api.md](docs/api.md) for every endpoint, [docs/architecture.md](docs/architecture.md) for how the
pipeline and models work, and [docs/deployment.md](docs/deployment.md) for production setup.

## SaaS features

* **Multi-tenancy**: every row is scoped to a tenant; cross-tenant access returns 404.
* **Auth**: email + password (scrypt) with JWT sessions for people; hashed, revocable, scoped API keys
  (`documents:read`, `documents:write`, `admin`) for machines.
* **Roles**: owner, admin, member.
* **Plans and quotas**: free / starter / pro / enterprise with monthly page quotas (HTTP 402 when exceeded)
  and per-plan rate limits (HTTP 429 with `Retry-After`). Plans are defined in `api/deps.py`.
* **Usage metering**: per page, per key, per day, per document type (`GET /v1/usage`), ready to feed billing.
* **Webhooks**: `document.done` / `document.failed`, HMAC-SHA256 signed with retries.
* **Review workflow**: `needs_review` flag, field corrections with full before/after history.
* **Duplicate detection**: same file or same document number + total.
* **Data retention**: per-plan or per-tenant retention with `docuscan admin retention` (run from cron).
* **Audit log**: key creation and revocation, member changes, corrections, deletions.
* **Ops**: `/healthz`, `/readyz`, Prometheus-style `/metrics`, request IDs, structured logs.
* **Operator tools**: `/v1/admin/*` endpoints and `docuscan admin ...` commands to manage tenants and plans.

## Project layout

```
src/docuscan/
  pipeline.py        ingest → CV → OCR → classify → extract → validate
  ingest.py          PDF (text layer or rendered), images (multi-page TIFF, EXIF rotation), text
  vision/            OpenCV preprocessing, Tesseract OCR + row grouping
  ml/                classifier, field rankers, anomaly detector, training registry
  extraction/        parsers (money, dates, IBAN, VAT...), candidates, field extractor
  validation.py      business rules, confidence, needs_review
  synth.py           synthetic document generator + renderer + photo simulator
  evaluation.py      accuracy benchmark
  api/               FastAPI app, SQLAlchemy models, auth, routes, web UI
  cli/main.py        Typer CLI
tests/               parsers, ML, CV, pipeline (text, image, photo, PDF), API, CLI
```

## Limitations and roadmap

* OCR languages: English by default; set `DOCUSCAN_OCR_LANG=eng+deu+fra` and install the Tesseract packs.
* The models are trained on synthetic layouts; retrain with real corrected documents for best results.
* Billing is metered but not connected to a payment provider (Stripe would plug into `UsageEvent`).
* Database migrations use `create_all`; add Alembic before the first schema change in production.
* The rate limiter is in-process; use a shared store such as Redis when running several API replicas.
* Handwriting and complex multi-column tables are out of scope for v0.1.
