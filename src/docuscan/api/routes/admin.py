"""Platform operator endpoints (protected by DOCUSCAN_ADMIN_TOKEN)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from docuscan.api.db import Document, Tenant, User, audit
from docuscan.api.deps import PLANS, get_db, pages_used_this_month, require_platform_admin
from docuscan.api.services import apply_retention

router = APIRouter(prefix="/v1/admin", tags=["platform admin"], dependencies=[Depends(require_platform_admin)])


@router.get("/tenants")
def tenants(db: Session = Depends(get_db)) -> list[dict]:
    out = []
    for t in db.scalars(select(Tenant).order_by(Tenant.created_at)):
        out.append({"id": t.id, "name": t.name, "plan": t.plan, "is_active": t.is_active,
                    "users": db.scalar(select(func.count()).select_from(User).where(User.tenant_id == t.id)),
                    "documents": db.scalar(select(func.count()).select_from(Document).where(Document.tenant_id == t.id)),
                    "pages_this_month": pages_used_this_month(db, t.id), "created_at": t.created_at.isoformat() + "Z"})
    return out


class TenantPatch(BaseModel):
    plan: str | None = None
    is_active: bool | None = None


@router.patch("/tenants/{tenant_id}")
def update_tenant(tenant_id: str, body: TenantPatch, db: Session = Depends(get_db)) -> dict:
    t = db.get(Tenant, tenant_id)
    if t is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Tenant not found.")
    if body.plan is not None:
        if body.plan not in PLANS:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"plan must be one of {list(PLANS)}")
        t.plan = body.plan
    if body.is_active is not None:
        t.is_active = body.is_active
    audit(db, t.id, "platform-admin", "tenant.updated", t.id, body.model_dump(exclude_none=True))
    db.commit()
    return {"id": t.id, "plan": t.plan, "is_active": t.is_active}


@router.post("/retention/run")
def run_retention(db: Session = Depends(get_db)) -> dict:
    return {"deleted_documents": apply_retention(db)}
