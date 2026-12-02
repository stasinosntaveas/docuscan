"""Tenant self-service: profile, API keys, members, webhooks, usage, audit log."""

from __future__ import annotations

import secrets
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from docuscan.api.db import ApiKey, AuditEvent, Document, UsageEvent, User, audit, utcnow
from docuscan.api.deps import (
    ALL_SCOPES,
    PLANS,
    Principal,
    get_db,
    get_principal,
    pages_used_this_month,
    require_user_admin,
)
from docuscan.api.security import generate_api_key, hash_password

router = APIRouter(prefix="/v1", tags=["account"])


@router.get("/me")
def me(p: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> dict:
    plan = PLANS.get(p.tenant.plan, PLANS["free"])
    return {
        "tenant": {"id": p.tenant.id, "name": p.tenant.name, "plan": p.tenant.plan, "plan_limits": plan,
                   "webhook_url": p.tenant.webhook_url},
        "user": {"id": p.user.id, "email": p.user.email, "role": p.user.role} if p.user else None,
        "api_key": {"id": p.api_key.id, "name": p.api_key.name, "prefix": p.api_key.prefix} if p.api_key else None,
        "scopes": sorted(p.scopes),
        "usage": {"pages_this_month": pages_used_this_month(db, p.tenant.id), "monthly_quota": plan["monthly_pages"]},
    }


@router.get("/plans")
def plans() -> dict:
    return PLANS


# ---------------------------------------------------------------- API keys
class KeyIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    scopes: list[str] = ["documents:read", "documents:write"]


def _key_out(k: ApiKey) -> dict:
    return {"id": k.id, "name": k.name, "prefix": k.prefix, "scopes": k.scopes.split(),
            "created_at": k.created_at.isoformat() + "Z",
            "last_used_at": k.last_used_at.isoformat() + "Z" if k.last_used_at else None,
            "revoked": k.revoked_at is not None}


@router.get("/api-keys")
def list_keys(p: Principal = Depends(require_user_admin), db: Session = Depends(get_db)) -> list[dict]:
    keys = db.scalars(select(ApiKey).where(ApiKey.tenant_id == p.tenant.id).order_by(ApiKey.created_at))
    return [_key_out(k) for k in keys]


@router.post("/api-keys", status_code=201)
def create_key(body: KeyIn, p: Principal = Depends(require_user_admin), db: Session = Depends(get_db)) -> dict:
    bad = set(body.scopes) - ALL_SCOPES
    if bad:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Unknown scopes: {sorted(bad)}")
    key, prefix, key_hash = generate_api_key()
    k = ApiKey(tenant_id=p.tenant.id, name=body.name, prefix=prefix, key_hash=key_hash, scopes=" ".join(sorted(set(body.scopes))),
               created_by=p.actor)
    db.add(k)
    db.flush()
    audit(db, p.tenant.id, p.actor, "api_key.created", k.id)
    db.commit()
    return {**_key_out(k), "key": key, "note": "Store this key now; it will not be shown again."}


@router.delete("/api-keys/{key_id}", status_code=204)
def revoke_key(key_id: str, p: Principal = Depends(require_user_admin), db: Session = Depends(get_db)) -> None:
    k = db.get(ApiKey, key_id)
    if k is None or k.tenant_id != p.tenant.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "API key not found.")
    k.revoked_at = k.revoked_at or utcnow()
    audit(db, p.tenant.id, p.actor, "api_key.revoked", k.id)
    db.commit()


# ---------------------------------------------------------------- members
class MemberIn(BaseModel):
    email: str
    password: str = Field(min_length=8)
    role: str = Field(default="member", pattern="^(admin|member)$")


@router.get("/members")
def list_members(p: Principal = Depends(require_user_admin), db: Session = Depends(get_db)) -> list[dict]:
    users = db.scalars(select(User).where(User.tenant_id == p.tenant.id).order_by(User.created_at))
    return [{"id": u.id, "email": u.email, "role": u.role, "created_at": u.created_at.isoformat() + "Z"} for u in users]


@router.post("/members", status_code=201)
def add_member(body: MemberIn, p: Principal = Depends(require_user_admin), db: Session = Depends(get_db)) -> dict:
    email = body.email.strip().lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(status.HTTP_409_CONFLICT, "A user with this email already exists.")
    u = User(tenant_id=p.tenant.id, email=email, password_hash=hash_password(body.password), role=body.role)
    db.add(u)
    db.flush()
    audit(db, p.tenant.id, p.actor, "member.added", u.id)
    db.commit()
    return {"id": u.id, "email": u.email, "role": u.role}


@router.delete("/members/{user_id}", status_code=204)
def remove_member(user_id: str, p: Principal = Depends(require_user_admin), db: Session = Depends(get_db)) -> None:
    u = db.get(User, user_id)
    if u is None or u.tenant_id != p.tenant.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "User not found.")
    if u.role == "owner":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The owner cannot be removed.")
    db.delete(u)
    audit(db, p.tenant.id, p.actor, "member.removed", user_id)
    db.commit()


# ---------------------------------------------------------------- webhooks & settings
class WebhookIn(BaseModel):
    url: str = Field(pattern=r"^https?://", max_length=500)


@router.put("/webhook")
def set_webhook(body: WebhookIn, p: Principal = Depends(require_user_admin), db: Session = Depends(get_db)) -> dict:
    p.tenant.webhook_url = body.url
    p.tenant.webhook_secret = "whsec_" + secrets.token_urlsafe(24)
    audit(db, p.tenant.id, p.actor, "webhook.set", detail={"url": body.url})
    db.commit()
    return {"url": body.url, "secret": p.tenant.webhook_secret,
            "note": "Verify X-DocuScan-Signature = HMAC-SHA256(secret, timestamp + '.' + body)."}


@router.delete("/webhook", status_code=204)
def delete_webhook(p: Principal = Depends(require_user_admin), db: Session = Depends(get_db)) -> None:
    p.tenant.webhook_url = p.tenant.webhook_secret = None
    audit(db, p.tenant.id, p.actor, "webhook.deleted")
    db.commit()


class RetentionIn(BaseModel):
    retention_days: int | None = Field(default=None, ge=1, le=3650)


@router.put("/retention")
def set_retention(body: RetentionIn, p: Principal = Depends(require_user_admin), db: Session = Depends(get_db)) -> dict:
    p.tenant.retention_days = body.retention_days
    audit(db, p.tenant.id, p.actor, "retention.set", detail={"days": body.retention_days})
    db.commit()
    return {"retention_days": body.retention_days}


# ---------------------------------------------------------------- usage & audit
@router.get("/usage")
def usage(month: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}$"), p: Principal = Depends(get_principal),
          db: Session = Depends(get_db)) -> dict:
    start = datetime.strptime(month, "%Y-%m") if month else utcnow().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    end = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
    day = func.date(UsageEvent.created_at)
    rows = db.execute(select(day, func.sum(UsageEvent.pages), func.count()).where(
        UsageEvent.tenant_id == p.tenant.id, UsageEvent.created_at >= start, UsageEvent.created_at < end
    ).group_by(day).order_by(day)).all()
    by_type = db.execute(select(Document.doc_type, func.count()).where(
        Document.tenant_id == p.tenant.id, Document.created_at >= start, Document.created_at < end
    ).group_by(Document.doc_type)).all()
    plan = PLANS.get(p.tenant.plan, PLANS["free"])
    pages = int(sum(r[1] or 0 for r in rows))
    return {"month": start.strftime("%Y-%m"), "plan": p.tenant.plan, "monthly_quota": plan["monthly_pages"],
            "pages": pages, "documents": int(sum(r[2] for r in rows)),
            "daily": [{"date": str(r[0]), "pages": int(r[1] or 0), "documents": int(r[2])} for r in rows],
            "by_doc_type": {str(t): int(n) for t, n in by_type}}


@router.get("/audit-log")
def audit_log(limit: int = Query(default=100, le=1000), p: Principal = Depends(require_user_admin),
              db: Session = Depends(get_db)) -> list[dict]:
    rows = db.scalars(select(AuditEvent).where(AuditEvent.tenant_id == p.tenant.id)
                      .order_by(AuditEvent.created_at.desc()).limit(limit))
    return [{"at": e.created_at.isoformat() + "Z", "actor": e.actor, "action": e.action, "target": e.target,
             "detail": e.detail} for e in rows]
