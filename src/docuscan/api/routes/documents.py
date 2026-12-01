"""Document upload, processing, review (human-in-the-loop corrections), export and deletion."""

from __future__ import annotations

import csv
import hashlib
import io
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from docuscan.api.db import Document, audit
from docuscan.api.deps import Principal, check_quota, get_db, require
from docuscan.api.services import (
    document_payload,
    process,
    process_in_background,
    send_webhook,
    store_original,
)
from docuscan.schemas import DOC_TYPES, ScanResult

router = APIRouter(prefix="/v1/documents", tags=["documents"])


def _get(db: Session, p: Principal, doc_id: str) -> Document:
    doc = db.get(Document, doc_id)
    if doc is None or doc.tenant_id != p.tenant.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    return doc


@router.post("", status_code=201)
async def upload(
    request: Request,
    background: BackgroundTasks,
    file: UploadFile = File(...),
    mode: str = Query(default="sync", pattern="^(sync|async)$", description="sync: wait for the result; async: return immediately and poll or use a webhook"),
    external_ref: str | None = Form(default=None, max_length=200),
    p: Principal = Depends(require("documents:write")),
    db: Session = Depends(get_db),
) -> dict:
    settings = request.app.state.settings
    check_quota(db, p.tenant)
    limit = settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"File is larger than {settings.max_upload_mb} MB.")
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The file is empty.")
    doc = Document(tenant_id=p.tenant.id, filename=(file.filename or "upload")[:300], content_type=file.content_type,
                   size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), external_ref=external_ref)
    db.add(doc)
    db.flush()
    doc.storage_path = store_original(settings.storage_dir, p.tenant.id, doc.id, doc.filename, data)
    db.commit()
    api_key_id, user_id = (p.api_key.id if p.api_key else None), (p.user.id if p.user else None)
    if mode == "async":
        background.add_task(process_in_background, request.app.state, doc.id, data, api_key_id, user_id)
        return document_payload(doc, include_result=False)

    from starlette.concurrency import run_in_threadpool

    def _run() -> dict:
        s = request.app.state.db.SessionLocal()
        try:
            d = s.get(Document, doc.id)
            process(s, request.app.state.scanner, d, data, api_key_id, user_id)
            return document_payload(d)
        finally:
            s.close()

    payload = await run_in_threadpool(_run)
    if p.tenant.webhook_url:
        background.add_task(send_webhook, p.tenant, f"document.{payload['status']}", payload, settings.webhook_timeout_s)
    if payload["status"] == "failed":
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail={"message": payload["error"], "document": payload})
    return payload


def _filtered(db: Session, p: Principal, doc_type: str | None, status_: str | None, needs_review: bool | None,
              since: datetime | None, limit: int, offset: int):
    q = select(Document).where(Document.tenant_id == p.tenant.id)
    if doc_type:
        q = q.where(Document.doc_type == doc_type)
    if status_:
        q = q.where(Document.status == status_)
    if needs_review is not None:
        q = q.where(Document.needs_review == needs_review)
    if since:
        q = q.where(Document.created_at >= since)
    return db.scalars(q.order_by(Document.created_at.desc()).limit(limit).offset(offset))


@router.get("")
def list_documents(
    doc_type: str | None = None, status_: str | None = Query(default=None, alias="status"),
    needs_review: bool | None = None, since: datetime | None = None,
    limit: int = Query(default=50, ge=1, le=500), offset: int = Query(default=0, ge=0),
    p: Principal = Depends(require("documents:read")), db: Session = Depends(get_db),
) -> dict:
    docs = list(_filtered(db, p, doc_type, status_, needs_review, since, limit, offset))
    return {"items": [document_payload(d, include_result=False) for d in docs], "limit": limit, "offset": offset}


@router.get("/export")
def export(
    format: str = Query(default="csv", pattern="^(csv|json|jsonl)$"),
    doc_type: str | None = None, since: datetime | None = None, needs_review: bool | None = None,
    limit: int = Query(default=5000, ge=1, le=50000),
    p: Principal = Depends(require("documents:read")), db: Session = Depends(get_db),
):
    docs = [d for d in _filtered(db, p, doc_type, "done", needs_review, since, limit, 0) if d.result]
    if format in ("json", "jsonl"):
        import json

        rows = [document_payload(d) for d in docs]
        if format == "json":
            return rows
        return Response("\n".join(json.dumps(r, default=str) for r in rows), media_type="application/x-ndjson")
    flat = []
    for d in docs:
        row = {"id": d.id, "external_ref": d.external_ref, **ScanResult.model_validate(d.result).flat()}
        row.update({f"{k}": v.get("new") for k, v in (d.corrections or {}).items() if k != "doc_type"})
        flat.append(row)
    cols: list[str] = []
    for r in flat:
        cols += [c for c in r if c not in cols]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols or ["id"])
    w.writeheader()
    w.writerows(flat)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="docuscan-export.csv"'})


@router.get("/{doc_id}")
def get_document(doc_id: str, p: Principal = Depends(require("documents:read")), db: Session = Depends(get_db)) -> dict:
    return document_payload(_get(db, p, doc_id))


@router.get("/{doc_id}/file")
def get_file(doc_id: str, p: Principal = Depends(require("documents:read")), db: Session = Depends(get_db)):
    doc = _get(db, p, doc_id)
    if not doc.storage_path or not Path(doc.storage_path).exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The original file is not stored (enable DOCUSCAN_STORAGE_DIR).")
    return FileResponse(doc.storage_path, media_type=doc.content_type or "application/octet-stream", filename=doc.filename)


class CorrectionIn(BaseModel):
    doc_type: str | None = None
    fields: dict[str, Any] = {}
    reviewed: bool = True


@router.patch("/{doc_id}")
def correct(doc_id: str, body: CorrectionIn, p: Principal = Depends(require("documents:write")),
            db: Session = Depends(get_db)) -> dict:
    """Human review: fix fields or the document type. Corrections are kept for retraining (`docuscan train --feedback`)."""
    doc = _get(db, p, doc_id)
    if doc.status != "done" or not doc.result:
        raise HTTPException(status.HTTP_409_CONFLICT, "Only processed documents can be corrected.")
    result = dict(doc.result)
    fields = dict(result.get("fields") or {})
    corrections = dict(doc.corrections or {})
    if body.doc_type:
        if body.doc_type not in DOC_TYPES:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"doc_type must be one of {DOC_TYPES}")
        corrections["doc_type"] = {"old": doc.doc_type, "new": body.doc_type}
        doc.doc_type = result["doc_type"] = body.doc_type
    for name, value in body.fields.items():
        old = (fields.get(name) or {}).get("value")
        corrections[name] = {"old": old, "new": value}
        if value is None:
            fields.pop(name, None)
        else:
            fields[name] = {"value": value, "confidence": 1.0, "raw": None, "line": None, "method": "user"}
    result["fields"] = fields
    doc.result = result
    doc.corrections = corrections
    doc.reviewed = body.reviewed
    if body.reviewed:
        doc.needs_review = False
    audit(db, p.tenant.id, p.actor, "document.corrected", doc.id, {"fields": sorted(body.fields)})
    db.commit()
    return document_payload(doc)


@router.delete("/{doc_id}", status_code=204)
def delete_document(doc_id: str, p: Principal = Depends(require("documents:write")), db: Session = Depends(get_db)) -> None:
    doc = _get(db, p, doc_id)
    if doc.storage_path:
        Path(doc.storage_path).unlink(missing_ok=True)
    db.delete(doc)
    audit(db, p.tenant.id, p.actor, "document.deleted", doc_id)
    db.commit()
