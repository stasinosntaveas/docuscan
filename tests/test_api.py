import io

import pytest
from fastapi.testclient import TestClient
from test_pipeline import INVOICE

from docuscan import synth


@pytest.fixture(scope="module")
def client(settings, scanner):
    from docuscan.api.app import create_app

    app = create_app(settings, scanner=scanner)
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def account(client):
    r = client.post("/v1/auth/signup", json={"company": "Acme", "email": "owner@acme.test", "password": "s3cret-pass"})
    assert r.status_code == 201, r.text
    return r.json()


def auth(token):
    return {"Authorization": f"Bearer {token}"}


def upload(client, key, text=INVOICE, name="inv.txt", **params):
    return client.post("/v1/documents", headers=auth(key), params=params,
                       files={"file": (name, io.BytesIO(text.encode()), "text/plain")})


def test_health(client):
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/readyz").json()["ready"] is True
    assert "docuscan_uptime_seconds" in client.get("/metrics").text
    assert client.get("/").status_code == 200


def test_auth_required(client):
    assert client.get("/v1/documents").status_code == 401
    assert client.get("/v1/documents", headers=auth("dsk_nope")).status_code == 401
    assert client.get("/v1/documents", headers=auth("not-a-jwt")).status_code == 401


def test_signup_login_me(client, account):
    assert account["api_key"].startswith("dsk_")
    r = client.post("/v1/auth/login", json={"email": "owner@acme.test", "password": "s3cret-pass"})
    assert r.status_code == 200
    me = client.get("/v1/me", headers=auth(r.json()["access_token"])).json()
    assert me["tenant"]["plan"] == "free" and me["user"]["role"] == "owner" and "admin" in me["scopes"]
    assert client.post("/v1/auth/login", json={"email": "owner@acme.test", "password": "wrong"}).status_code == 401
    dup = client.post("/v1/auth/signup", json={"company": "X", "email": "owner@acme.test", "password": "s3cret-pass"})
    assert dup.status_code == 409


def test_upload_and_review_flow(client, account):
    key = account["api_key"]
    r = upload(client, key)
    assert r.status_code == 201, r.text
    doc = r.json()
    assert doc["status"] == "done" and doc["doc_type"] == "invoice"
    assert doc["result"]["fields"]["total"]["value"] == 1542.60

    listed = client.get("/v1/documents", headers=auth(key)).json()["items"]
    assert any(d["id"] == doc["id"] for d in listed)

    # Human correction
    r = client.patch(f"/v1/documents/{doc['id']}", headers=auth(key),
                     json={"fields": {"customer_name": "Contoso Limited"}})
    assert r.status_code == 200
    body = r.json()
    assert body["result"]["fields"]["customer_name"]["value"] == "Contoso Limited"
    assert body["corrections"]["customer_name"]["old"] == "Contoso Ltd"
    assert body["reviewed"] is True

    csv_text = client.get("/v1/documents/export?format=csv", headers=auth(key)).text
    assert "Contoso Limited" in csv_text.splitlines()[1] or "Contoso Limited" in csv_text

    assert client.get(f"/v1/documents/{doc['id']}/file", headers=auth(key)).status_code == 200
    usage = client.get("/v1/usage", headers=auth(key)).json()
    assert usage["pages"] >= 1 and usage["by_doc_type"].get("invoice", 0) >= 1


def test_duplicate_detection(client, account):
    key = account["api_key"]
    r = upload(client, key, name="again.txt").json()
    assert any(i["code"] == "possible_duplicate" for i in r["result"]["issues"])
    assert r["needs_review"] is True


def test_async_mode(client, account):
    d = synth.generate("receipt", seed=2)
    r = upload(client, account["api_key"], text=d.text, name="r.txt", mode="async")
    assert r.status_code == 201
    doc = client.get(f"/v1/documents/{r.json()['id']}", headers=auth(account["api_key"])).json()
    assert doc["status"] == "done" and doc["doc_type"] == "receipt"


def test_tenant_isolation(client, account):
    other = client.post("/v1/auth/signup", json={"company": "Other", "email": "o@other.test", "password": "s3cret-pass"}).json()
    mine = client.get("/v1/documents", headers=auth(account["api_key"])).json()["items"][0]["id"]
    assert client.get(f"/v1/documents/{mine}", headers=auth(other["api_key"])).status_code == 404
    assert client.get("/v1/documents", headers=auth(other["api_key"])).json()["items"] == []


def test_api_key_management_and_scopes(client, account):
    token = client.post("/v1/auth/login", json={"email": "owner@acme.test", "password": "s3cret-pass"}).json()["access_token"]
    r = client.post("/v1/api-keys", headers=auth(token), json={"name": "read only", "scopes": ["documents:read"]})
    assert r.status_code == 201
    ro = r.json()
    assert upload(client, ro["key"]).status_code == 403
    assert client.get("/v1/documents", headers=auth(ro["key"])).status_code == 200
    assert client.get("/v1/api-keys", headers=auth(ro["key"])).status_code == 403  # not admin
    assert client.delete(f"/v1/api-keys/{ro['id']}", headers=auth(token)).status_code == 204
    assert client.get("/v1/documents", headers=auth(ro["key"])).status_code == 401
    log = client.get("/v1/audit-log", headers=auth(token)).json()
    assert {"api_key.created", "api_key.revoked"} <= {e["action"] for e in log}


def test_members_and_webhook(client, account):
    token = client.post("/v1/auth/login", json={"email": "owner@acme.test", "password": "s3cret-pass"}).json()["access_token"]
    r = client.post("/v1/members", headers=auth(token), json={"email": "m@acme.test", "password": "member-pass", "role": "member"})
    assert r.status_code == 201
    mt = client.post("/v1/auth/login", json={"email": "m@acme.test", "password": "member-pass"}).json()["access_token"]
    assert client.get("/v1/members", headers=auth(mt)).status_code == 403
    w = client.put("/v1/webhook", headers=auth(token), json={"url": "https://example.invalid/hook"}).json()
    assert w["secret"].startswith("whsec_")
    assert client.delete("/v1/webhook", headers=auth(token)).status_code == 204


def test_quota_and_admin(client, account, settings):
    admin = {"X-Admin-Token": settings.admin_token}
    assert client.get("/v1/admin/tenants").status_code == 403
    tenants = client.get("/v1/admin/tenants", headers=admin).json()
    acme = next(t for t in tenants if t["name"] == "Acme")
    from docuscan.api import deps

    old = deps.PLANS["free"]["monthly_pages"]
    deps.PLANS["free"]["monthly_pages"] = 1
    try:
        assert upload(client, account["api_key"]).status_code == 402
        r = client.patch(f"/v1/admin/tenants/{acme['id']}", headers=admin, json={"plan": "pro"})
        assert r.json()["plan"] == "pro"
        assert upload(client, account["api_key"], name="later.txt").status_code == 201
    finally:
        deps.PLANS["free"]["monthly_pages"] = old


def test_rejects_bad_files(client, account):
    r = client.post("/v1/documents", headers=auth(account["api_key"]),
                    files={"file": ("x.bin", io.BytesIO(b"\x00\x01\x02" * 50), "application/octet-stream")})
    assert r.status_code == 422
    r = client.post("/v1/documents", headers=auth(account["api_key"]), files={"file": ("e.txt", io.BytesIO(b""), "text/plain")})
    assert r.status_code == 400


def test_rate_limit(settings, scanner):
    from docuscan.api.app import create_app
    from docuscan.config import Settings

    s = Settings()
    s.__dict__.update(settings.__dict__)
    s.database_url = "sqlite://"
    s.rate_limit_per_minute = 3
    with TestClient(create_app(s, scanner=scanner)) as c:
        key = c.post("/v1/auth/signup", json={"company": "R", "email": "r@r.test", "password": "s3cret-pass"}).json()["api_key"]
        codes = [c.get("/v1/me", headers=auth(key)).status_code for _ in range(5)]
        assert codes[:3] == [200, 200, 200] and codes[-1] == 429
