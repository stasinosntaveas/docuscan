import json

from test_pipeline import INVOICE
from typer.testing import CliRunner

from docuscan.cli.main import app

runner = CliRunner()


def test_scan_json_and_csv(tmp_path, scanner, settings, monkeypatch):
    monkeypatch.setenv("DOCUSCAN_MODEL_DIR", settings.model_dir)
    scanner.models.save(settings.model_dir)
    f = tmp_path / "inv.txt"
    f.write_text(INVOICE)
    r = runner.invoke(app, ["scan", str(f), "--format", "json"])
    assert r.exit_code == 0, r.output
    data = json.loads(r.output)
    assert data["doc_type"] == "invoice" and data["fields"]["total"]["value"] == 1542.60

    out = tmp_path / "out.csv"
    r = runner.invoke(app, ["scan", str(tmp_path), "--format", "csv", "-o", str(out)])
    assert r.exit_code == 0, r.output
    assert "1542.6" in out.read_text()

    r = runner.invoke(app, ["scan", str(f)])
    assert r.exit_code == 0 and "invoice" in r.output


def test_synth_and_classify(tmp_path, settings, monkeypatch):
    monkeypatch.setenv("DOCUSCAN_MODEL_DIR", settings.model_dir)
    r = runner.invoke(app, ["synth", "--out", str(tmp_path), "--n", "3", "--format", "txt"])
    assert r.exit_code == 0
    assert len(list(tmp_path.glob("*.txt"))) == 3 and len(list(tmp_path.glob("*.truth.json"))) == 3
    r = runner.invoke(app, ["classify", str(tmp_path)])
    assert r.exit_code == 0, r.output


def test_admin_commands(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCUSCAN_DATABASE_URL", f"sqlite:///{tmp_path / 'cli.db'}")
    r = runner.invoke(app, ["admin", "create-tenant", "CliCo", "cli@co.test", "--password", "pw-123456", "--plan", "starter"])
    assert r.exit_code == 0, r.output
    assert "dsk_" in r.output
    r = runner.invoke(app, ["admin", "list-tenants"])
    assert "CliCo" in r.output


def test_version():
    r = runner.invoke(app, ["version"])
    assert r.exit_code == 0 and "docuscan" in r.output
