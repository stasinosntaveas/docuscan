"""`docuscan` command-line interface."""

from __future__ import annotations

import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from docuscan import __version__

app = typer.Typer(help="DocuScan: AI scanner for invoices, receipts, purchase orders, credit notes and bank statements.",
                  no_args_is_help=True, add_completion=False)
admin_app = typer.Typer(help="Manage tenants, plans and API keys directly in the database.", no_args_is_help=True)
remote_app = typer.Typer(help="Use a remote DocuScan server through its HTTP API.", no_args_is_help=True)
app.add_typer(admin_app, name="admin")
app.add_typer(remote_app, name="remote")
console = Console()
err = Console(stderr=True)

SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp", ".gif", ".txt"}


def _expand(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED)
        elif p.exists():
            out.append(p)
        else:
            err.print(f"[red]not found:[/red] {p}")
    return out


def _settings(model_dir: Path | None = None):
    from docuscan.config import Settings

    s = Settings()
    if model_dir:
        s.model_dir = str(model_dir)
    return s


def _print_result(res, show_text: bool = False) -> None:
    color = "yellow" if res.needs_review else "green"
    console.rule(f"[bold]{res.filename}[/bold]  {res.doc_type} ({res.classification.confidence:.0%})  "
                 f"[{color}]confidence {res.confidence:.0%}{' · needs review' if res.needs_review else ''}[/{color}]")
    t = Table(show_header=True, header_style="bold", box=None)
    t.add_column("field")
    t.add_column("value")
    t.add_column("conf", justify="right")
    t.add_column("method", style="dim")
    for name, fv in res.fields.items():
        t.add_row(name, str(fv.value), f"{fv.confidence:.0%}", fv.method)
    console.print(t)
    if res.line_items:
        it = Table(title="line items", box=None, header_style="bold")
        for col in ("description", "qty", "unit", "amount"):
            it.add_column(col, justify="left" if col == "description" else "right")
        for i in res.line_items:
            it.add_row(((i.date + " ") if i.date else "") + i.description, "" if i.quantity is None else f"{i.quantity:g}",
                       "" if i.unit_price is None else f"{i.unit_price:.2f}", "" if i.amount is None else f"{i.amount:.2f}")
        console.print(it)
    for issue in res.issues:
        style = {"error": "red", "warning": "yellow", "info": "dim"}[issue.severity]
        console.print(f"[{style}]• {issue.severity}: {issue.message}[/{style}]")
    if show_text:
        console.print("[dim]" + res.text + "[/dim]")


@app.command()
def scan(
    files: list[Path] = typer.Argument(..., help="Files or directories (scanned recursively)."),
    format: str = typer.Option("table", "--format", "-f", help="table | json | jsonl | csv"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Write to a file instead of stdout."),
    jobs: int = typer.Option(max(1, min(4, os.cpu_count() or 1)), "--jobs", "-j", help="Parallel workers."),
    include_lines: bool = typer.Option(False, "--lines", help="Include OCR lines in JSON output."),
    show_text: bool = typer.Option(False, "--text", help="Print recognised text (table format)."),
    model_dir: Path | None = typer.Option(None, help="Model directory (default: DOCUSCAN_MODEL_DIR or ~/.cache)."),
) -> None:
    """Scan documents and print the extracted data."""
    from docuscan.pipeline import DocuScanner

    paths = _expand(files)
    if not paths:
        raise typer.Exit(1)
    scanner = DocuScanner(_settings(model_dir))

    def run(p: Path):
        try:
            return p, scanner.scan_path(p), None
        except Exception as exc:  # noqa: BLE001
            return p, None, exc

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(run, paths))
    failures = [(p, e) for p, r, e in results if e]
    ok = [r for _, r, e in results if r is not None]
    for p, e in failures:
        err.print(f"[red]failed:[/red] {p}: {e}")

    out = open(output, "w", newline="") if output else sys.stdout  # noqa: SIM115
    try:
        if format == "table":
            for r in ok:
                _print_result(r, show_text)
        elif format in ("json", "jsonl"):
            exclude = None if include_lines else {"lines"}
            dumped = [json.loads(r.model_dump_json(exclude=exclude)) for r in ok]
            if format == "json":
                out.write(json.dumps(dumped if len(dumped) != 1 else dumped[0], indent=2, ensure_ascii=False) + "\n")
            else:
                out.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in dumped)
        elif format == "csv":
            rows = [r.flat() for r in ok]
            cols: list[str] = []
            for row in rows:
                cols += [c for c in row if c not in cols]
            w = csv.DictWriter(out, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        else:
            raise typer.BadParameter("format must be table, json, jsonl or csv")
    finally:
        if output:
            out.close()
            err.print(f"wrote {len(ok)} result(s) to {output}")
    if failures:
        raise typer.Exit(2)


@app.command()
def classify(files: list[Path], model_dir: Path | None = typer.Option(None)) -> None:
    """Only classify documents (invoice, receipt, ...), with the terms that drove the decision."""
    from docuscan.pipeline import DocuScanner

    scanner = DocuScanner(_settings(model_dir))
    for p in _expand(files):
        r = scanner.scan_path(p)
        top = sorted(r.classification.probabilities.items(), key=lambda kv: -kv[1])[:3]
        console.print(f"{p}: [bold]{r.doc_type}[/bold] ({r.classification.confidence:.0%})  "
                      f"[dim]{', '.join(f'{k} {v:.0%}' for k, v in top)} · evidence: {', '.join(r.classification.explanation)}[/dim]")


@app.command()
def train(
    docs: int = typer.Option(4000, help="Synthetic documents to generate."),
    seed: int = typer.Option(7),
    model_dir: Path | None = typer.Option(None, help="Where to save the models."),
    feedback: str | None = typer.Option(None, help="Database URL: add human-corrected document types from the API as training data."),
) -> None:
    """Train the classifier, field rankers and anomaly detector."""
    from docuscan.ml import registry

    extra = _feedback_examples(feedback) if feedback else None
    if extra is not None:
        err.print(f"using {len(extra)} corrected documents as extra training data")
    with console.status("training models..."):
        bundle = registry.train(n_docs=docs, seed=seed, extra_examples=extra)
    path = bundle.save(model_dir or _settings().model_dir)
    console.print(f"saved models to [bold]{path}[/bold]")
    console.print_json(json.dumps(bundle.meta["metrics"]))


def _feedback_examples(url: str) -> list[tuple[str, str]]:
    from sqlalchemy import select

    from docuscan.api.db import Database, Document

    db = Database(url)
    out = []
    with db.SessionLocal() as s:
        for d in s.scalars(select(Document).where(Document.status == "done", Document.reviewed.is_(True))):
            lines = (d.result or {}).get("lines") or []
            label = (d.corrections or {}).get("doc_type", {}).get("new") or d.doc_type
            if lines and label:
                out.append(("\n".join(line["text"] for line in lines), label))
    return out


@app.command("eval")
def evaluate_cmd(
    n: int = typer.Option(100, help="Number of held-out synthetic documents."),
    mode: str = typer.Option("text", help="text | image (render + OCR) | photo (phone-photo simulation + CV + OCR)"),
    model_dir: Path | None = typer.Option(None),
    show_failures: bool = typer.Option(False, "--failures"),
) -> None:
    """Measure classification and field-extraction accuracy."""
    from docuscan.evaluation import evaluate
    from docuscan.pipeline import DocuScanner

    scanner = DocuScanner(_settings(model_dir))
    with console.status(f"evaluating {n} documents ({mode})..."):
        rep = evaluate(scanner, n=n, mode=mode)
    t = Table(title=f"DocuScan evaluation · {mode} · {rep.n} documents", header_style="bold")
    t.add_column("metric")
    t.add_column("accuracy", justify="right")
    t.add_row("document type", f"{rep.type_accuracy:.1%}")
    for k, v in rep.field_accuracy().items():
        t.add_row(k, f"{v:.1%}")
    console.print(t)
    if show_failures:
        for f in rep.failures:
            console.print(f)


@app.command()
def synth(
    out: Path = typer.Option(Path("samples"), help="Output directory."),
    n: int = typer.Option(12),
    format: str = typer.Option("png", help="png | photo | txt | pdf"),
    doc_type: str | None = typer.Option(None, help="invoice, receipt, purchase_order, credit_note, bank_statement, other"),
    seed: int = typer.Option(1),
) -> None:
    """Generate sample documents (with ground truth JSON) for demos and testing."""
    import random

    from docuscan import synth as s

    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        d = s.generate(doc_type, rng=rng)
        stem = out / f"{i:03d}_{d.doc_type}"
        if format == "txt":
            stem.with_suffix(".txt").write_text(d.text)
        else:
            img = s.render(d)
            if format == "photo":
                img = s.photograph(img, rng).convert("RGB")
                img.save(stem.with_suffix(".jpg"), quality=88)
            elif format == "pdf":
                img.convert("RGB").save(stem.with_suffix(".pdf"), resolution=150)
            else:
                img.save(stem.with_suffix(".png"))
        stem.with_suffix(".truth.json").write_text(json.dumps({"doc_type": d.doc_type, **d.truth}, indent=2))
    console.print(f"wrote {n} documents to {out}/")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0"),
    port: int = typer.Option(8000),
    workers: int = typer.Option(1),
    reload: bool = typer.Option(False),
) -> None:
    """Run the HTTP API and web app."""
    import uvicorn

    uvicorn.run("docuscan.api.app:app_factory", factory=True, host=host, port=port, workers=workers, reload=reload,
                proxy_headers=True)


@app.command()
def version() -> None:
    """Print versions of DocuScan and its OCR engine."""
    import shutil
    import subprocess

    console.print(f"docuscan {__version__}")
    tess = shutil.which("tesseract")
    if tess:
        console.print(subprocess.run([tess, "--version"], capture_output=True, text=True).stdout.splitlines()[0])
    else:
        console.print("[yellow]tesseract not found: image and scanned-PDF input will not work[/yellow]")


# ------------------------------------------------------------------------------------- admin
def _db():
    from docuscan.api.db import Database

    db = Database(_settings().database_url)
    db.create_all()
    return db


@admin_app.command("create-tenant")
def create_tenant(name: str, email: str, password: str = typer.Option(..., prompt=True, hide_input=True),
                  plan: str = typer.Option("free")) -> None:
    """Create a tenant with an owner user and a first API key."""
    from docuscan.api.db import ApiKey, Tenant, User
    from docuscan.api.deps import PLANS
    from docuscan.api.security import generate_api_key, hash_password

    if plan not in PLANS:
        raise typer.BadParameter(f"plan must be one of {list(PLANS)}")
    db = _db()
    with db.SessionLocal() as s:
        t = Tenant(name=name, plan=plan)
        s.add(t)
        s.flush()
        u = User(tenant_id=t.id, email=email.lower(), password_hash=hash_password(password), role="owner")
        key, prefix, h = generate_api_key()
        s.add_all([u, ApiKey(tenant_id=t.id, name="Default key", prefix=prefix, key_hash=h)])
        s.commit()
        console.print(f"tenant [bold]{t.id}[/bold] ({plan}) created\nAPI key (shown once): [bold]{key}[/bold]")


@admin_app.command("list-tenants")
def list_tenants() -> None:
    from sqlalchemy import select

    from docuscan.api.db import Tenant
    from docuscan.api.deps import pages_used_this_month

    db = _db()
    t = Table("id", "name", "plan", "active", "pages this month", header_style="bold")
    with db.SessionLocal() as s:
        for ten in s.scalars(select(Tenant)):
            t.add_row(ten.id, ten.name, ten.plan, str(ten.is_active), str(pages_used_this_month(s, ten.id)))
    console.print(t)


@admin_app.command("set-plan")
def set_plan(tenant_id: str, plan: str) -> None:
    from docuscan.api.db import Tenant
    from docuscan.api.deps import PLANS

    if plan not in PLANS:
        raise typer.BadParameter(f"plan must be one of {list(PLANS)}")
    db = _db()
    with db.SessionLocal() as s:
        t = s.get(Tenant, tenant_id)
        if t is None:
            raise typer.BadParameter("unknown tenant")
        t.plan = plan
        s.commit()
    console.print(f"{tenant_id} -> {plan}")


@admin_app.command("create-key")
def create_key(tenant_id: str, name: str = typer.Option("CLI key"),
               scopes: str = typer.Option("documents:read documents:write")) -> None:
    from docuscan.api.db import ApiKey, Tenant
    from docuscan.api.security import generate_api_key

    db = _db()
    with db.SessionLocal() as s:
        if s.get(Tenant, tenant_id) is None:
            raise typer.BadParameter("unknown tenant")
        key, prefix, h = generate_api_key()
        s.add(ApiKey(tenant_id=tenant_id, name=name, prefix=prefix, key_hash=h, scopes=scopes))
        s.commit()
    console.print(key)


@admin_app.command("retention")
def retention() -> None:
    """Delete documents past their retention period (run daily from cron)."""
    from docuscan.api.services import apply_retention

    db = _db()
    with db.SessionLocal() as s:
        console.print(f"deleted {apply_retention(s)} document(s)")


# ------------------------------------------------------------------------------------- remote
def _client(api_url: str | None, api_key: str | None):
    import httpx

    url = api_url or os.environ.get("DOCUSCAN_API_URL", "http://localhost:8000")
    key = api_key or os.environ.get("DOCUSCAN_API_KEY")
    if not key:
        raise typer.BadParameter("set --api-key or DOCUSCAN_API_KEY")
    return httpx.Client(base_url=url, headers={"Authorization": f"Bearer {key}"}, timeout=300)


@remote_app.command("scan")
def remote_scan(files: list[Path], api_url: str | None = typer.Option(None), api_key: str | None = typer.Option(None),
                format: str = typer.Option("json", "--format", "-f", help="json | summary")) -> None:
    """Upload documents to a DocuScan server."""
    import httpx

    with _client(api_url, api_key) as c:
        for p in _expand(files):
            try:
                r = c.post("/v1/documents", files={"file": (p.name, p.read_bytes())})
            except httpx.HTTPError as exc:
                err.print(f"[red]{p}: {exc.__class__.__name__}: {exc}[/red]")
                continue
            if r.status_code >= 400:
                err.print(f"[red]{p}: HTTP {r.status_code}[/red] {r.text}")
                continue
            d = r.json()
            if format == "summary":
                f = d["result"]["fields"]
                console.print(f"{p.name}: {d['doc_type']} total={f.get('total', {}).get('value')} "
                              f"date={f.get('issue_date', {}).get('value')} review={d['needs_review']} id={d['id']}")
            else:
                console.print_json(json.dumps(d))


@remote_app.command("usage")
def remote_usage(api_url: str | None = typer.Option(None), api_key: str | None = typer.Option(None)) -> None:
    with _client(api_url, api_key) as c:
        console.print_json(json.dumps(c.get("/v1/usage").json()))


@remote_app.command("export")
def remote_export(output: Path = typer.Option(Path("docuscan-export.csv"), "--output", "-o"),
                  api_url: str | None = typer.Option(None), api_key: str | None = typer.Option(None)) -> None:
    with _client(api_url, api_key) as c:
        r = c.get("/v1/documents/export", params={"format": "csv"})
        r.raise_for_status()
        output.write_bytes(r.content)
    console.print(f"wrote {output}")


if __name__ == "__main__":
    app()
