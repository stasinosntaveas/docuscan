from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from docuscan.api.db import ApiKey, Tenant, User, audit
from docuscan.api.deps import get_db
from docuscan.api.security import create_access_token, generate_api_key, hash_password, verify_password

router = APIRouter(prefix="/v1/auth", tags=["auth"])
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class SignupIn(BaseModel):
    company: str = Field(min_length=1, max_length=200)
    email: str
    password: str = Field(min_length=8, max_length=200)

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        v = v.strip().lower()
        if not EMAIL.match(v):
            raise ValueError("invalid email address")
        return v


class LoginIn(BaseModel):
    email: str
    password: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    tenant_id: str
    user_id: str
    api_key: str | None = None


@router.post("/signup", response_model=TokenOut, status_code=201)
def signup(body: SignupIn, request: Request, db: Session = Depends(get_db)) -> TokenOut:
    settings = request.app.state.settings
    if not settings.allow_signup:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Self-service signup is disabled.")
    if db.scalar(select(User).where(User.email == body.email)):
        raise HTTPException(status.HTTP_409_CONFLICT, "An account with this email already exists.")
    tenant = Tenant(name=body.company.strip(), plan="free")
    db.add(tenant)
    db.flush()
    user = User(tenant_id=tenant.id, email=body.email, password_hash=hash_password(body.password), role="owner")
    db.add(user)
    db.flush()
    key, prefix, key_hash = generate_api_key()
    db.add(ApiKey(tenant_id=tenant.id, name="Default key", prefix=prefix, key_hash=key_hash, created_by=user.id))
    audit(db, tenant.id, user.id, "tenant.created")
    db.commit()
    token = create_access_token(user.id, tenant.id, user.role, settings.secret_key, settings.jwt_ttl_minutes)
    return TokenOut(access_token=token, expires_in=settings.jwt_ttl_minutes * 60, tenant_id=tenant.id, user_id=user.id,
                    api_key=key)


@router.post("/login", response_model=TokenOut)
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)) -> TokenOut:
    settings = request.app.state.settings
    user = db.scalar(select(User).where(User.email == body.email.strip().lower()))
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Wrong email or password.")
    token = create_access_token(user.id, user.tenant_id, user.role, settings.secret_key, settings.jwt_ttl_minutes)
    return TokenOut(access_token=token, expires_in=settings.jwt_ttl_minutes * 60, tenant_id=user.tenant_id, user_id=user.id)
