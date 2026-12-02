"""Runtime configuration, read from environment variables (prefix ``DOCUSCAN_``)."""

from __future__ import annotations

import os
import secrets
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(f"DOCUSCAN_{name}", default)


def _env_int(name: str, default: int) -> int:
    value = _env(name)
    return int(value) if value not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    value = _env(name)
    if value in (None, ""):
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _default_model_dir() -> str:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return str(Path(base) / "docuscan" / "models")


@dataclass
class Settings:
    # Storage
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", "sqlite:///./docuscan.db"))
    storage_dir: str | None = field(default_factory=lambda: _env("STORAGE_DIR") or None)
    model_dir: str = field(default_factory=lambda: _env("MODEL_DIR") or _default_model_dir())

    # Security
    secret_key: str = field(default_factory=lambda: _env("SECRET_KEY") or "")
    admin_token: str | None = field(default_factory=lambda: _env("ADMIN_TOKEN") or None)
    jwt_ttl_minutes: int = field(default_factory=lambda: _env_int("JWT_TTL_MINUTES", 12 * 60))
    allow_signup: bool = field(default_factory=lambda: _env_bool("ALLOW_SIGNUP", True))
    cors_origins: list[str] = field(
        default_factory=lambda: [o.strip() for o in (_env("CORS_ORIGINS", "") or "").split(",") if o.strip()]
    )

    # Limits
    max_upload_mb: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_MB", 20))
    max_pages: int = field(default_factory=lambda: _env_int("MAX_PAGES", 20))
    rate_limit_per_minute: int = field(default_factory=lambda: _env_int("RATE_LIMIT_PER_MINUTE", 120))

    # OCR / extraction
    tesseract_cmd: str | None = field(default_factory=lambda: _env("TESSERACT_CMD") or None)
    ocr_lang: str = field(default_factory=lambda: _env("OCR_LANG", "eng"))
    ocr_psm: int = field(default_factory=lambda: _env_int("OCR_PSM", 6))
    ocr_dpi: int = field(default_factory=lambda: _env_int("OCR_DPI", 300))
    detect_orientation: bool = field(default_factory=lambda: _env_bool("DETECT_ORIENTATION", True))
    date_order: str = field(default_factory=lambda: (_env("DATE_ORDER", "auto") or "auto").lower())

    # Webhooks
    webhook_timeout_s: int = field(default_factory=lambda: _env_int("WEBHOOK_TIMEOUT_S", 10))

    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO") or "INFO")

    def __post_init__(self) -> None:
        if not self.secret_key:
            warnings.warn(
                "DOCUSCAN_SECRET_KEY is not set; using a random key. Sessions will not survive restarts.",
                stacklevel=2,
            )
            self.secret_key = secrets.token_urlsafe(48)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
