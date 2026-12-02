# Architecture

```
            ┌──────────────────────── DocuScanner.scan_bytes ────────────────────────┐
bytes ──▶ ingest ──▶ page images ──▶ CV preprocess ──▶ Tesseract OCR ──▶ row grouping ─┐
            │                                                                          │
            └──▶ text layer (digital PDF / .txt) ──────────────────────────────────────┤
                                                                                       ▼
                                                                    lines + confidences
                                                                                       │
      ┌───────────────────────────── DocuScanner.analyze ───────────────────────────┐  │
      │ classifier (TF-IDF+LR ⊕ random forest) ──▶ doc_type                         │◀─┘
      │ field extractor: GBDT rankers (amounts, dates) + joint decoding + parsers   │
      │ validation rules + Isolation Forest anomaly score ──▶ confidence, review    │
      └──────────────────────────────────────────────────────────────────────────────┘
                                         │
                                   ScanResult (pydantic) ──▶ CLI / API / Python
```

## 1. Ingestion (`ingest.py`)

* Content sniffing by magic bytes (PDF, PNG, JPEG, TIFF, WEBP, BMP, GIF, UTF-8 text).
* PDFs: each page's text layer is used when it has text (digital invoices: fast and exact); otherwise
  the page is rendered at `DOCUSCAN_OCR_DPI` with PDFium and OCR'd.
* Images: multi-frame TIFFs become pages; EXIF orientation is applied.

## 2. Computer vision (`vision/preprocess.py`)

| Step | Technique | Why |
|---|---|---|
| Quality | Laplacian variance (blur), mean (brightness), std (contrast) | Warn users early; feed into confidence |
| Page detection | Otsu + morphological closing, and Canny edges → largest convex 4-gon contour | Phone photos include the table and background |
| Perspective | `getPerspectiveTransform` homography to a rectangle | Text rows become horizontal and evenly sized |
| Illumination | Divide by a morphologically closed + blurred background | Removes shadows and lighting gradients |
| Orientation | Tesseract OSD (0/90/180/270°) | Sideways scans |
| Deskew | Rotate a binarised thumbnail through candidate angles; maximise the variance of the row-profile gradient (coarse 1°, fine 0.1°) | Robust for documents with tables and logos, where Hough or `minAreaRect` fail |
| Upscale | Cubic resize so the long side is ≥ 1400 px | Tesseract needs about 20-30 px character height |

## 3. OCR (`vision/ocr.py`)

Tesseract 5 (LSTM) with `--psm 6`. Words are clustered into visual rows by vertical overlap, so
"Total Due ........ £1,542.60" stays one line even when Tesseract splits the columns. `fix_ocr_line`
repairs number artefacts (`69 .83`, `1O0.00`), and IBANs are repaired under checksum control (`1E95…` → `IE95…`).

## 4. Document classification (`ml/classifier.py`)

Soft-voting ensemble:

* **Logistic regression on TF-IDF** of word 1-2-grams and character 3-4-grams. Character n-grams
  make it tolerant to OCR noise.
* **Random forest** on 22 structural features: keyword-family counts, amount and date density,
  IBAN presence, percent signs, negative amounts, upper-case ratio, `2 x 3.99` patterns, where the
  money sits on the page.

`explain()` lists the terms with the largest positive contribution, shown in the API and CLI.

## 5. Field extraction (`ml/ranker.py`, `extraction/`)

Every money amount and every date becomes a *candidate*. Each candidate gets ~45 features:

* keywords left of it on the same line and on the line above (total, subtotal, tax/VAT/GST/MwSt,
  change, cash, card, tip, discount, shipping, paid, balance…),
* position: line ratio, rank among money lines from the bottom, position within its line,
* value: rank among distinct amounts, share of the maximum, log value, currency marker,
* **arithmetic relations**: is this amount the sum of two others? Is it part of such a sum?

Two `HistGradientBoostingClassifier` models (money: none/total/subtotal/tax; dates:
none/issue/due) estimate probabilities. The **joint decoder** evaluates the top-k combinations and
adds a consistency bonus when subtotal + tax ≈ total and penalties when subtotal > total or
tax ≥ total. This is how the system learns, for example, that on a receipt `CASH 20.00` is not the
total even though it is the largest amount near the bottom.

Rule-based extractors handle what rules do best: document numbers, vendor (top-of-page heuristics),
customer (after "Bill to"/"Customer"), VAT/EIN IDs, IBAN (mod-97), email, phone, payment terms,
card last four digits, tax rate, line items (table region between the header and the totals block,
quantity/unit/amount reconciliation, multi-line receipt items) and bank-statement transactions.

Date order (DMY vs MDY) is resolved per document: explicit setting → any unambiguous date on the page
→ currency hint (USD/CAD → MDY, otherwise DMY).

## 6. Validation and confidence (`validation.py`, `ml/anomaly.py`)

Rules: required fields per type, subtotal + tax = total, line items sum, quantity × unit price,
tax rate plausibility, future or very old dates, due date before issue date, payment term length,
IBAN checksum, opening balance + transactions = closing balance.

The **Isolation Forest** is trained on the numeric profile of normal documents (log total, tax rate,
item count, payment term, round totals, weekend issue, largest-item share, items vs subtotal). Its
score is calibrated to a percentile of the training distribution; ≥ 0.985 raises an `anomaly` issue.

`confidence` = 0.3 × classifier confidence + 0.7 × mean key-field confidence − issue penalties,
scaled down when OCR confidence is low. `needs_review` is set below 0.6 or on blocking issues.

## 7. Training (`ml/registry.py`, `synth.py`)

`docuscan train` generates 4,000 synthetic documents (6 types, 6 currency/locale styles, dozens of
label variants, discounts, shipping, tips, tax-inclusive receipts, cash and card payments, light OCR
noise), trains everything in about 20 seconds and stores a versioned bundle (`bundle.joblib` +
`meta.json` with metrics). Bundles are retrained automatically if the model format or the
scikit-learn version changes. The Docker image bakes the models in at build time.

`--feedback DATABASE_URL` adds reviewed documents (with corrected types) from the SaaS database.

## 8. SaaS layer (`api/`)

* FastAPI + SQLAlchemy 2 (SQLite for dev, PostgreSQL in production).
* Tables: tenants, users, api_keys (SHA-256 hashed), documents (result JSON, corrections JSON),
  usage_events, audit_events.
* Auth: JWT (HS256) for users; `dsk_…` API keys with scopes. Both through `Authorization: Bearer`.
* Processing: synchronous by default, or `mode=async` with background tasks and signed webhooks.
  For high volume, move `process_in_background` onto a queue worker (RQ, Celery, Arq); the function
  is already self-contained.
