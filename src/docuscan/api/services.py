"""Document processing service used by the API (sync and background), plus webhooks and retention."""

from __future__ import annotations

import json
import logging
import time
from datetime import timedelta
from pathlib import Path

import httpx
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from docuscan.api.db import Document, Tenant, UsageEvent, utcnow
from docuscan.api.deps import PLANS
from docuscan.api.security import sign_webhook
from docuscan.ingest import UnsupportedDocument
from docuscan.schemas import Issue, ScanResult
from docuscan.validation import needs_review

log = logging.getLogger("docuscan.api")

METRICS = {"documents_processed_total": 0, "documents_failed_total": 0, "pages_processed_total": 0,
           "processing_seconds_sum": 0.0, "webhooks_sent_total": 0, "webhooks_failed_total": 0}


def store_original(storage_dir: str | None, tenant_id: str, doc_id: str, filename: str | None, data: bytes) -> str | None:
    if not storage_dir:
        return None
    suffix = Path(filename or "").suffix.lower()[:8] or ".bin"
    path = Path(storage_dir) / tenant_id / f"{doc_id}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


def _duplicates(db: Session, doc: Document, result: ScanResult) -> list[Issue]:
    issues = []
    same_file = db.scalar(select(Document.id).where(Document.tenant_id == doc.tenant_id, Document.sha256 == doc.sha256,
                                                    Document.id != doc.id).limit(1))
    if same_file:
        issues.append(Issue(code="possible_duplicate", severity="warning",
                            message=f"The same file was already uploaded as {same_file}."))
        return issues
    number, total = result.value("document_number"), result.value("total")
    if number and total is not None:
        for other in db.scalars(select(Document).where(Document.tenant_id == doc.tenant_id, Document.id != doc.id,
                                                       Document.status == "done", Document.doc_type == result.doc_type)
                                .order_by(Document.created_at.desc()).limit(500)):
            fields = (other.result or {}).get("fields", {})
            if (fields.get("document_number", {}).get("value") == number
                    and abs((fields.get("total", {}).get("value") or -1) - total) < 0.01):
                issues.append(Issue(code="possible_duplicate", severity="warning",
                                    message=f"Document number {number} with the same total was already processed as {other.id}."))
                break
    return issues


def process(db: Session, scanner, doc: Document, data: bytes, api_key_id: str | None, user_id: str | None) -> Document:
    doc.status = "processing"
    db.commit()
    t0 = time.perf_counter()
    try:
        result = scanner.scan_bytes(data, filename=doc.filename, content_type=doc.content_type)
    except UnsupportedDocument as exc:
        doc.status, doc.error = "failed", str(exc)
    except Exception as exc:  # noqa: BLE001 - never leave a document stuck in "processing"
        log.exception("processing %s failed", doc.id)
        doc.status, doc.error = "failed", f"Processing error: {exc.__class__.__name__}"
    else:
        dup = _duplicates(db, doc, result)
        if dup:
            result.issues.extend(dup)
            result.needs_review = needs_review(result.confidence, result.issues)
        doc.status = "done"
        doc.pages = result.pages
        doc.doc_type = result.doc_type
        doc.confidence = result.confidence
        doc.needs_review = result.needs_review
        doc.result = json.loads(result.model_dump_json())
        db.add(UsageEvent(tenant_id=doc.tenant_id, api_key_id=api_key_id, user_id=user_id, document_id=doc.id,
                          pages=max(1, result.pages)))
        METRICS["documents_processed_total"] += 1
        METRICS["pages_processed_total"] += max(1, result.pages)
    if doc.status == "failed":
        METRICS["documents_failed_total"] += 1
    METRICS["processing_seconds_sum"] += time.perf_counter() - t0
    doc.processed_at = utcnow()
    db.commit()
    return doc


def document_payload(doc: Document, include_result: bool = True) -> dict:
    out = {
        "id": doc.id, "filename": doc.filename, "status": doc.status, "doc_type": doc.doc_type,
        "confidence": doc.confidence, "needs_review": doc.needs_review, "reviewed": doc.reviewed, "pages": doc.pages,
        "size_bytes": doc.size_bytes, "sha256": doc.sha256, "external_ref": doc.external_ref, "error": doc.error,
        "created_at": doc.created_at.isoformat() + "Z" if doc.created_at else None,
        "processed_at": doc.processed_at.isoformat() + "Z" if doc.processed_at else None,
    }
    if include_result:
        out["result"] = doc.result
        out["corrections"] = doc.corrections or {}
    return out


def send_webhook(tenant: Tenant, event: str, payload: dict, timeout: float = 10.0, retries: int = 3) -> bool:
    if not tenant.webhook_url or not tenant.webhook_secret:
        return False
    body = json.dumps({"event": event, "data": payload}, default=str).encode()
    for attempt in range(retries):
        ts = str(int(time.time()))
        headers = {"Content-Type": "application/json", "X-DocuScan-Event": event, "X-DocuScan-Timestamp": ts,
                   "X-DocuScan-Signature": "sha256=" + sign_webhook(tenant.webhook_secret, body, ts)}
        try:
            r = httpx.post(tenant.webhook_url, content=body, headers=headers, timeout=timeout)
            if r.status_code < 300:
                METRICS["webhooks_sent_total"] += 1
                return True
            log.warning("webhook %s -> HTTP %s", tenant.webhook_url, r.status_code)
        except httpx.HTTPError as exc:
            log.warning("webhook %s failed: %s", tenant.webhook_url, exc)
        time.sleep(min(2**attempt, 10) * 0.5)
    METRICS["webhooks_failed_total"] += 1
    return False


def process_in_background(app_state, doc_id: str, data: bytes, api_key_id: str | None, user_id: str | None) -> None:
    db: Session = app_state.db.SessionLocal()
    try:
        doc = db.get(Document, doc_id)
        if doc is None:
            return
        process(db, app_state.scanner, doc, data, api_key_id, user_id)
        tenant = db.get(Tenant, doc.tenant_id)
        send_webhook(tenant, f"document.{doc.status}", document_payload(doc), app_state.settings.webhook_timeout_s)
    finally:
        db.close()


def apply_retention(db: Session) -> int:
    """Delete documents older than the tenant's (or plan's) retention period. Returns the number deleted."""
    removed = 0
    for tenant in db.scalars(select(Tenant)):
        days = tenant.retention_days or PLANS.get(tenant.plan, PLANS["free"])["retention_days"]
        if not days:
            continue
        cutoff = utcnow() - timedelta(days=days)
        old = list(db.scalars(select(Document).where(Document.tenant_id == tenant.id, Document.created_at < cutoff)))
        for doc in old:
            if doc.storage_path:
                Path(doc.storage_path).unlink(missing_ok=True)
        if old:
            db.execute(delete(Document).where(Document.id.in_([d.id for d in old])))
            removed += len(old)
    db.commit()
    return removed
