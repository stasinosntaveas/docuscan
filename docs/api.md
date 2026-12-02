# HTTP API

Interactive OpenAPI docs are served at `/docs` (Swagger) and `/redoc`.

**Authentication**: `Authorization: Bearer <API key or access token>` (or `X-API-Key: <key>`).
API keys start with `dsk_`, are shown once, and are stored hashed.

## Auth

| Method | Path | Body | Notes |
|---|---|---|---|
| POST | `/v1/auth/signup` | `{company, email, password}` | Creates tenant + owner + first API key. Disable with `DOCUSCAN_ALLOW_SIGNUP=false` |
| POST | `/v1/auth/login` | `{email, password}` | Returns a JWT `access_token` |

## Documents (scopes `documents:read` / `documents:write`)

| Method | Path | Notes |
|---|---|---|
| POST | `/v1/documents?mode=sync\|async` | multipart `file`, optional form field `external_ref`. Sync returns the result; async returns `status: queued` |
| GET | `/v1/documents` | filters: `doc_type`, `status`, `needs_review`, `since`, `limit`, `offset` |
| GET | `/v1/documents/{id}` | full result |
| GET | `/v1/documents/{id}/file` | original file (needs `DOCUSCAN_STORAGE_DIR`) |
| PATCH | `/v1/documents/{id}` | `{doc_type?, fields: {name: value or null}, reviewed: true}`: human corrections |
| DELETE | `/v1/documents/{id}` | deletes record and file |
| GET | `/v1/documents/export?format=csv\|json\|jsonl` | corrected values win in CSV |

### Result shape

```json
{
  "id": "doc_…", "status": "done", "doc_type": "invoice", "confidence": 0.93, "needs_review": false,
  "result": {
    "doc_type": "invoice",
    "classification": {"doc_type": "invoice", "confidence": 0.97, "probabilities": {"invoice": 0.97, "...": 0.01},
                       "explanation": ["invoice", "bill to", "due date"]},
    "currency": "GBP",
    "fields": {
      "total": {"value": 1542.6, "confidence": 0.99, "raw": "£1,542.60", "line": 18, "method": "ml"},
      "issue_date": {"value": "2024-03-14", "confidence": 0.98, "method": "ml"},
      "iban": {"value": "GB82WEST12345698765432", "confidence": 0.99, "method": "rule+checksum"}
    },
    "line_items": [{"description": "Consulting services", "quantity": 10, "unit_price": 120.0, "amount": 1200.0}],
    "issues": [{"code": "totals_mismatch", "severity": "warning", "message": "…", "field": "total"}],
    "anomaly_score": 0.41,
    "quality": [{"blur_score": 812.4, "skew_angle": -2.1, "perspective_corrected": true, "warnings": []}],
    "lines": [{"text": "…", "confidence": 0.96, "bbox": {"x": 0.04, "y": 0.03, "w": 0.4, "h": 0.01}}],
    "timings_ms": {"preprocess": 310.2, "ocr": 1650.4, "classify": 6.1, "extract": 9.8}
  }
}
```

Fields by type: `vendor_name`, `customer_name`, `document_number`, `issue_date`, `due_date`,
`subtotal`, `tax`, `tax_rate`, `total`, `currency`, `payment_terms`, `iban`, `vendor_tax_id`, `email`,
`phone`, `website`, `card_last4` (receipts), `opening_balance`, `closing_balance`, `period_start`,
`period_end`, `account_number` (bank statements), `date` (other).

Issue codes: `missing_field`, `totals_mismatch`, `tax_exceeds_total`, `unusual_tax_rate`,
`line_items_mismatch`, `line_item_arithmetic`, `balance_mismatch`, `future_date`, `old_date`,
`due_before_issue`, `long_payment_term`, `invalid_iban`, `anomaly`, `possible_duplicate`,
`uncertain_type`, `image_quality`.

## Account (owner/admin users, or keys with the `admin` scope)

| Method | Path | Notes |
|---|---|---|
| GET | `/v1/me` | tenant, plan, user, usage (any principal) |
| GET | `/v1/plans` | plan catalogue |
| GET/POST/DELETE | `/v1/api-keys[/{id}]` | `{name, scopes}`; plaintext key returned once |
| GET/POST/DELETE | `/v1/members[/{id}]` | `{email, password, role: admin\|member}` |
| PUT/DELETE | `/v1/webhook` | `{url}` → returns signing secret |
| PUT | `/v1/retention` | `{retention_days}` |
| GET | `/v1/usage?month=YYYY-MM` | pages, documents, daily breakdown, by type (any principal) |
| GET | `/v1/audit-log` | latest events |

## Webhooks

`POST <your url>` with JSON `{"event": "document.done", "data": <document>}` and headers
`X-DocuScan-Event`, `X-DocuScan-Timestamp`, `X-DocuScan-Signature: sha256=<hex>`, where the signature is
`HMAC_SHA256(secret, timestamp + "." + raw_body)`. Verify in Python:

```python
import hmac, hashlib
expected = hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
assert hmac.compare_digest("sha256=" + expected, signature_header)
```

Up to three attempts with backoff are made.

## Platform admin (`X-Admin-Token: $DOCUSCAN_ADMIN_TOKEN`)

| Method | Path | Notes |
|---|---|---|
| GET | `/v1/admin/tenants` | all tenants with usage |
| PATCH | `/v1/admin/tenants/{id}` | `{plan?, is_active?}` |
| POST | `/v1/admin/retention/run` | apply retention now |

## Errors

| Status | Meaning |
|---|---|
| 401 | missing/invalid credentials |
| 402 | monthly page quota reached |
| 403 | missing scope, suspended tenant or non-admin |
| 404 | not found (also for other tenants' documents) |
| 413 | file larger than `DOCUSCAN_MAX_UPLOAD_MB` |
| 422 | unsupported or unreadable file, validation error |
| 429 | rate limit; see `Retry-After` |

## Ops

`GET /healthz`, `GET /readyz` (database + models), `GET /metrics` (Prometheus text), `GET /model`
(model metadata and training metrics). Every response carries `X-Request-ID`.
