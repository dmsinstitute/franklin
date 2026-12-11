import json
from http.client import HTTPConnection
from http.cookies import SimpleCookie
from pathlib import Path

import pytest

from physical_agent.hardware.app import run_studio


def test_hosted_http_redirect_and_secure_session_cookie(tmp_path):
    studio = run_studio(tmp_path, port=0, open_browser=False, block=False, empty=True)
    server = studio["server"]
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    forwarded = {"Host": "physide.org", "CF-Connecting-IP": "192.0.2.1"}
    try:
        connection.request("GET", "/drones;preview?view=top%20left", headers={
            **forwarded, "X-Forwarded-Proto": "http",
        })
        response = connection.getresponse()
        assert response.status == 308
        assert response.getheader("Location") == "https://physide.org/drones;preview?view=top%20left"
        response.read()

        session_ids = []
        for _ in range(2):
            connection.request("GET", "/api/session", headers={
                **forwarded, "X-Forwarded-Proto": "https",
            })
            response = connection.getresponse()
            assert response.status == 200
            assert response.getheader("Cache-Control") == "no-store"
            assert response.getheader("Strict-Transport-Security") == "max-age=604800"
            assert response.getheader("X-Content-Type-Options") == "nosniff"
            cookie = SimpleCookie(response.getheader("Set-Cookie"))["franklin_sid"]
            assert cookie["secure"] and cookie["httponly"] and cookie["samesite"] == "Lax"
            session_ids.append(cookie.value)
            response.read()
        assert session_ids[0] != session_ids[1]
    finally:
        connection.close()
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    ("host", "profile", "isolated"),
    [
        ("physide.org", "workstation", True),
        ("studio.example.test", "demo", True),
        ("localhost", "workstation", False),
    ],
)
def test_studio_documents_use_the_correct_workspace(tmp_path, monkeypatch, host, profile, isolated):
    monkeypatch.setenv("FRANKLIN_STUDIO_PROFILE", profile)
    studio = run_studio(tmp_path, port=0, open_browser=False, block=False, empty=True)
    server = studio["server"]
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    headers = {"Host": host, "Content-Type": "application/json"}
    if host == "physide.org":
        headers.update({"CF-Connecting-IP": "192.0.2.1", "X-Forwarded-Proto": "https"})

    def post(route, data=None, cookie=None):
        request_headers = {**headers, "Cookie": cookie} if cookie else headers
        connection.request("POST", route, json.dumps(data or {}), request_headers)
        response = connection.getresponse()
        payload = json.loads(response.read())
        assert response.status == 200, payload
        return payload, response.getheader("Set-Cookie")

    try:
        saved, set_cookie = post("/api/save", {"name": "Workbench fixture"})
        if isolated:
            assert set_cookie is not None
        cookie = set_cookie.split(";", 1)[0] if set_cookie else None
        saved_path = Path(saved["path"])
        if isolated:
            assert saved_path.is_relative_to(tmp_path / ".studio")
        else:
            assert saved_path.parent == tmp_path / "designs"

        loaded, _ = post("/api/load", {"document_id": saved["document_id"]}, cookie)
        assert loaded["name"] == "Workbench fixture"
        loaded_by_path, _ = post("/api/load", {"path": str(saved_path)}, cookie)
        assert loaded_by_path["content_sha256"] == loaded["content_sha256"]

        own, _ = post("/api/list-documents", cookie=cookie)
        fresh, _ = post("/api/list-documents")
        assert [doc["document_id"] for doc in own["documents"]] == [saved["document_id"]]
        assert fresh["documents"] == ([] if isolated else own["documents"])
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
