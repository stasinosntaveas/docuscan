# Deployment

## Docker Compose (single host)

```bash
cp .env.example .env
# set DOCUSCAN_SECRET_KEY, DOCUSCAN_ADMIN_TOKEN and optionally POSTGRES_PASSWORD
docker compose up -d --build
curl localhost:8000/readyz
```

The image (`Dockerfile`) installs Tesseract (with orientation data), installs DocuScan, trains the
models at build time and runs as a non-root user. Uploaded originals go to the `/data` volume.

## Configuration

All settings are environment variables with the `DOCUSCAN_` prefix; see `.env.example`. The important ones:

| Variable | Default | |
|---|---|---|
| `SECRET_KEY` | random per process | **Required.** Signs JWTs |
| `ADMIN_TOKEN` | unset | Enables `/v1/admin/*` |
| `DATABASE_URL` | `sqlite:///./docuscan.db` | Use `postgresql+psycopg://…` in production |
| `STORAGE_DIR` | unset | Keep original files (needed for `/file` downloads) |
| `ALLOW_SIGNUP` | `true` | Disable for invite-only / on-premise sales |
| `MAX_UPLOAD_MB` / `MAX_PAGES` | 20 / 20 | Request limits |
| `OCR_LANG` | `eng` | e.g. `eng+deu+fra`; install `tesseract-ocr-deu` etc. in the image |

## Scaling

* The API is stateless apart from the in-process rate limiter. Run several replicas behind a load
  balancer and move rate limiting to the gateway or Redis.
* OCR is CPU-bound (about 1-3 s per page). Scale with `docuscan serve --workers N` (one per core) or more replicas.
* For bursty batch workloads, use `mode=async` and move `services.process_in_background` to a job
  queue (RQ/Celery/Arq) so web workers stay responsive.
* Put uploads on object storage by mounting it at `DOCUSCAN_STORAGE_DIR` or by extending
  `services.store_original`.

## Operations

* Health: `/healthz` (liveness), `/readyz` (readiness: DB + models).
* Metrics: `/metrics` (documents, pages, failures, processing time, webhooks).
* Retention: run `docuscan admin retention` daily (cron / Kubernetes CronJob).
* Backups: back up the PostgreSQL database and the storage volume.
* Upgrades: models are versioned; a new image retrains at build time. Add Alembic migrations before
  changing the schema of a live database.

## Selling it

* **Hosted SaaS**: keep signup on, map plans in `api/deps.py` to your pricing, connect billing to
  `usage_events` (e.g. Stripe metered billing on pages).
* **On-premise / private cloud**: ship the Docker image, set `ALLOW_SIGNUP=false`, create customers'
  tenants with `docuscan admin create-tenant`, and give them `enterprise` plans.
* **Embedded**: the Python package (`docuscan.scan(...)`) and the CLI work without the server.

## Security checklist

* Set a strong `DOCUSCAN_SECRET_KEY` and `DOCUSCAN_ADMIN_TOKEN`; terminate TLS at the proxy.
* Restrict `DOCUSCAN_CORS_ORIGINS` if you host the web app on another domain.
* API keys and passwords are only stored hashed (SHA-256 / scrypt). Keys can be revoked instantly.
* Documents are isolated per tenant at the query level; tests cover cross-tenant access.
* Set retention to limit how long personal data in documents is kept.
