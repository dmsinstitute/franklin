"""Exercise HWR intake through the hosted HTTP and Google OAuth entry points."""

from contextlib import contextmanager
import hashlib
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import io
import json
import threading
from urllib.parse import parse_qs, quote, urlencode, urlsplit
from zipfile import ZipFile

import pytest

from physical_agent.hardware import hwr_reputation, hwr_submissions, studio_auth
from physical_agent.hardware import app
from physical_agent.hardware.app import _Handler
from physical_agent.hardware.device_package import export_device_package
from physical_agent.hardware.samples import build_sample


@contextmanager
def studio_http():
    with ThreadingHTTPServer(("127.0.0.1", 0), _Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(method, path, *, body=None, headers=None):
            client = HTTPConnection(*server.server_address, timeout=10)
            try:
                client.request(method, path, body=body, headers={"Host": "physide.org", **(headers or {})})
                response = client.getresponse()
                return response.status, response.headers, response.read()
            finally:
                client.close()

        try:
            yield request
        finally:
            server.shutdown()
            thread.join(timeout=5)


def fixture_response(payload):
    return io.BytesIO(json.dumps(payload).encode())


def test_google_submission_stays_in_private_review(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "test-client")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "test-secret")
    monkeypatch.setenv("FRANKLIN_AUTH_ALLOWLIST", "")
    monkeypatch.setenv("FRANKLIN_INVITE_CODE", "test-beta-invite")
    monkeypatch.setenv("FRANKLIN_AUTH_OPEN", "1")
    monkeypatch.setenv("FRANKLIN_LLM_URL", "https://model.example.test/v1")
    monkeypatch.setenv("FRANKLIN_LLM_API_KEY", "test-key")
    monkeypatch.setenv("FRANKLIN_LLM_MODEL", "test-model")
    queue = tmp_path / "private-review"
    monkeypatch.setattr(hwr_submissions, "REVIEW_ROOT", queue)

    calls = []

    def external_request(request, **kwargs):
        url = request.full_url
        calls.append(url)
        if url == studio_auth.GOOGLE_TOKEN_URL:
            assert parse_qs(request.data.decode())["code"] == ["fixture-code"]
            return fixture_response({"access_token": "fixture-token"})
        if url == studio_auth.GOOGLE_USERINFO_URL:
            return fixture_response({"email": "maker@example.test", "email_verified": True})
        assert url == "https://model.example.test/v1/chat/completions"
        assert b"maker@example.test" not in request.data
        summary = json.loads(json.loads(request.data)["messages"][1]["content"])
        assert summary["intended_use"] == "A chair for a workshop"
        assert summary["part_names_and_categories"]
        return fixture_response({"choices": [{"message": {"content": json.dumps({
            "status": "no_concern_found", "reason": "Fixture chair.",
        })}}]})

    monkeypatch.setattr(studio_auth.urllib.request, "urlopen", external_request)
    package = tmp_path / "chair.fdev.zip"
    assert export_device_package(build_sample("chair"), package)["ok"]
    data = package.read_bytes()
    route = hwr_submissions.ROUTE

    with studio_http() as request:
        status, headers, _ = request("GET", route, headers={"Host": "www.physide.org"})
        assert status == 302 and headers["Location"] == f"https://physide.org{route}"
        status, _, form = request("GET", route)
        assert status == 200 and b"Continue with Google" in form
        assert request("POST", route, body=data)[0] == 401

        status, headers, _ = request("GET", "/auth/google/login?return=hwr-submission")
        assert status == 302
        state = parse_qs(urlsplit(headers["Location"]).query)["state"][0]
        cookies = "; ".join(item.split(";", 1)[0] for item in headers.get_all("Set-Cookie"))
        callback = "/auth/google/callback?" + urlencode({"code": "fixture-code", "state": state})
        status, headers, _ = request("GET", callback, headers={"Cookie": cookies})
        assert status == 302 and headers["Location"] == route
        auth = next(
            item.split(";", 1)[0]
            for item in headers.get_all("Set-Cookie")
            if item.startswith(f"{studio_auth.AUTH_COOKIE}=")
        )
        assert b'id="submission"' in request("GET", route, headers={"Cookie": auth})[2]
        upload_headers = {
            "Cookie": auth, "Content-Type": "application/zip",
            "X-Design-Purpose": quote("A chair for a workshop"),
        }
        assert request("POST", route, body=data, headers=upload_headers)[0] == 403
        upload_headers["Origin"] = "https://physide.org"
        status, _, body = request("POST", route, body=data, headers=upload_headers)
        assert status == 202
        result = json.loads(body)
        assert result["status"] == "pending_human_review"
        assert json.loads(request("POST", route, body=data, headers=upload_headers)[2]) == result
        assert request("GET", f"/static/{result['receipt']}/package.fdev.zip")[0] == 404

    saved = queue / result["receipt"]
    assert (saved / "package.fdev.zip").read_bytes() == data
    record = json.loads((saved / "review.json").read_text())
    assert record["sha256"] == hashlib.sha256(data).hexdigest()
    assert record["status"] == "pending_human_review"
    assert record["screen"]["status"] == "no_concern_found"
    assert calls == [
        studio_auth.GOOGLE_TOKEN_URL, studio_auth.GOOGLE_USERINFO_URL,
        "https://model.example.test/v1/chat/completions",
    ]


def test_submission_rejects_unsafe_archive_paths():
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("../out", "fixture")
    with pytest.raises(ValueError, match="invalid archive entry"):
        hwr_submissions._review_summary(buffer.getvalue())


def test_hwr_reputation_is_inactive_by_default_and_counts_unique_downloads(tmp_path, monkeypatch):
    monkeypatch.delenv("FRANKLIN_HWR_REPUTATION", raising=False)
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "fixture-client")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "fixture-secret")
    monkeypatch.setenv("FRANKLIN_AUTH_ALLOWLIST", "")
    ledger = tmp_path / "reputation"
    static = tmp_path / "static"
    designs = static / "designs"
    designs.mkdir(parents=True)
    monkeypatch.setattr(hwr_reputation, "_REPUTATION_ROOT", ledger)
    monkeypatch.setattr(app, "_STATIC_DIR", static)
    package = io.BytesIO()
    with ZipFile(package, "w") as archive:
        archive.writestr("README.md", "Fixture release")
    data = package.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    filename = f"{digest}.fdev.zip"
    (designs / filename).write_bytes(data)
    page = f'<a href="/static/designs/{filename}">Download</a>'.encode()
    path = f"/designs/download/{filename}"
    config = studio_auth.load_google_oauth_config()
    viewer = studio_auth.issue_auth_cookie(config, email="viewer@example.test").split(";", 1)[0]
    owner = studio_auth.issue_auth_cookie(config, email="owner@example.test").split(";", 1)[0]

    with studio_http() as request:
        assert request("GET", path, headers={"Cookie": viewer})[0] == 404
        assert request("GET", "/designs/reputation", headers={"Cookie": owner})[0] == 404
        assert hwr_reputation.decorate(page, "physide.org", "text/html", "/package/example") == page
        assert not ledger.exists()

        ledger.mkdir()
        (ledger / "owners.json").write_text(json.dumps({digest: "owner@example.test"}))
        monkeypatch.setenv("FRANKLIN_HWR_REPUTATION", "1")
        assert path.encode() in hwr_reputation.decorate(page, "physide.org", "text/html", "/package/example")
        assert hwr_reputation.decorate(page, "biologysimulator.org", "text/html", "/package/example") == page
        assert request("GET", "/designs/reputation")[0] == 401
        assert request("GET", path)[2] == data
        assert request("GET", path, headers={"Cookie": owner})[2] == data
        assert b"<p>0 points</p>" in request("GET", "/designs/reputation", headers={"Cookie": owner})[2]
        for _ in range(2):
            status, headers, body = request("GET", path, headers={"Cookie": viewer})
            assert status == 200 and body == data and headers["Cache-Control"] == "no-store"
        assert b"<p>1 point</p>" in request("GET", "/designs/reputation", headers={"Cookie": owner})[2]
        assert b"<p>0 points</p>" in request("GET", "/designs/reputation", headers={"Cookie": viewer})[2]
