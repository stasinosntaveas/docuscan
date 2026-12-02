"""Request dependencies: authentication (JWT or API key), scopes, plans, quotas and rate limiting."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime

import jwt
from fastapi import Depends, Header, HTTPException, Request, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from docuscan.api.db import ApiKey, Tenant, UsageEvent, User, utcnow
from docuscan.api.security import API_KEY_PREFIX, decode_access_token, hash_api_key

PLANS: dict[str, dict] = {
    "free": {"monthly_pages": 50, "rate_per_minute": 20, "price_usd": 0, "retention_days": 30},
    "starter": {"monthly_pages": 1_000, "rate_per_minute": 60, "price_usd": 49, "retention_days": 90},
    "pro": {"monthly_pages": 10_000, "rate_per_minute": 300, "price_usd": 299, "retention_days": 365},
    "enterprise": {"monthly_pages": None, "rate_per_minute": 1_200, "price_usd": None, "retention_days": None},
}
ALL_SCOPES = {"documents:read", "documents:write", "admin"}


@dataclass
class Principal:
    tenant: Tenant
    user: User | None = None
    api_key: ApiKey | None = None
    scopes: frozenset[str] = frozenset()

    @property
    def actor(self) -> str:
        return self.user.id if self.user else (self.api_key.id if self.api_key else "system")

    @property
    def rate_key(self) -> str:
        return self.api_key.id if self.api_key else f"user:{self.user.id if self.user else '?'}"


def get_db(request: Request):
    yield from request.app.state.db.session()


class RateLimiter:
    """Sliding-window limiter (in-process). Put a shared store such as Redis in front for multi-instance deployments."""

    def __init__(self) -> None:
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window: float = 60.0) -> float | None:
        """Returns None when allowed, otherwise seconds until the next request is allowed."""
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > window:
                q.popleft()
            if len(q) >= limit:
                return max(0.0, window - (now - q[0]))
            q.append(now)
            return None


def _auth_error(detail: str) -> HTTPException:
    return HTTPException(status.HTTP_401_UNAUTHORIZED, detail=detail, headers={"WWW-Authenticate": "Bearer"})


def get_principal(
    request: Request,
    db: Session = Depends(get_db),
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> Principal:
    token = None
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    key = x_api_key or (token if token and token.startswith(API_KEY_PREFIX) else None)
    settings = request.app.state.settings
    if key:
        api_key = db.scalar(select(ApiKey).where(ApiKey.key_hash == hash_api_key(key)))
        if api_key is None or api_key.revoked_at is not None:
            raise _auth_error("Invalid or revoked API key.")
        tenant = db.get(Tenant, api_key.tenant_id)
        principal = Principal(tenant=tenant, api_key=api_key, scopes=frozenset(api_key.scopes.split()))
        api_key.last_used_at = utcnow()
        db.commit()
    elif token:
        try:
            claims = decode_access_token(token, settings.secret_key)
        except jwt.PyJWTError as exc:
            raise _auth_error(f"Invalid token: {exc}") from exc
        user = db.get(User, claims["sub"])
        if user is None:
            raise _auth_error("User no longer exists.")
        scopes = {"documents:read", "documents:write"} | ({"admin"} if user.role in ("owner", "admin") else set())
        principal = Principal(tenant=user.tenant, user=user, scopes=frozenset(scopes))
    else:
        raise _auth_error("Missing credentials: send 'Authorization: Bearer <token or API key>' or 'X-API-Key'.")
    if not principal.tenant.is_active:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This account is suspended.")

    limit = PLANS.get(principal.tenant.plan, PLANS["free"])["rate_per_minute"]
    limit = min(limit, settings.rate_limit_per_minute) if settings.rate_limit_per_minute else limit
    wait = request.app.state.rate_limiter.check(principal.rate_key, limit)
    if wait is not None:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Rate limit exceeded.",
                            headers={"Retry-After": str(int(wait) + 1)})
    request.state.principal = principal
    return principal


def require(scope: str):
    def checker(principal: Principal = Depends(get_principal)) -> Principal:
        if scope not in principal.scopes:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Missing scope '{scope}'.")
        return principal

    return checker


def require_user_admin(principal: Principal = Depends(get_principal)) -> Principal:
    if "admin" not in principal.scopes:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Requires an owner/admin user or an API key with the 'admin' scope.")
    return principal


def require_platform_admin(request: Request, x_admin_token: str | None = Header(default=None)) -> None:
    expected = request.app.state.settings.admin_token
    import hmac

    if not expected or not x_admin_token or not hmac.compare_digest(expected, x_admin_token):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Platform admin token required.")


def month_start(now: datetime | None = None) -> datetime:
    now = now or utcnow()
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def pages_used_this_month(db: Session, tenant_id: str) -> int:
    return int(db.scalar(
        select(func.coalesce(func.sum(UsageEvent.pages), 0)).where(
            UsageEvent.tenant_id == tenant_id, UsageEvent.created_at >= month_start())
    ) or 0)


def check_quota(db: Session, tenant: Tenant) -> None:
    quota = PLANS.get(tenant.plan, PLANS["free"])["monthly_pages"]
    if quota is not None and pages_used_this_month(db, tenant.id) >= quota:
        raise HTTPException(status.HTTP_402_PAYMENT_REQUIRED,
                            f"Monthly quota of {quota} pages reached on the '{tenant.plan}' plan. Upgrade to continue.")
