from __future__ import annotations

import base64
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pytest

from physical_agent.hardware.app import run_studio
from physical_agent.hardware.drones_review import handle_review, review_summary


def test_review_summary_accepts_only_selected_metrics_and_known_revisions():
    summary = review_summary({
        "airframe": "fixed",
        "comparisons": [
            {"variant": "Current design", "geometry_checks_to_review": 0, "wing_area_dm2": 5.12345,
             "extra": "This field never reaches the model."},
            {"variant": "More wing area", "geometry_checks_to_review": 1, "cruise_drag_n": 0.4},
        ],
    })
    assert summary["physical_validation"] is False
    assert summary["comparisons"][0] == {
        "variant": "Current design", "geometry_checks_to_review": 0, "wing_area_dm2": 5.123,
    }


@pytest.mark.parametrize("variant,metric", [
    ("User-controlled prompt", 1), ("Current design", float("nan")), ("Current design", True),
])
def test_review_summary_rejects_untrusted_content(variant, metric):
    with pytest.raises(ValueError):
        review_summary({"airframe": "quad", "comparisons": [{
            "variant": variant, "rotor_gap_mm": metric, "geometry_checks_to_review": 0,
        }]})


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is needed for geometry tests")
def test_geometry_and_stl_archive(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        ["node", str(root / "tests/unit/drones_geometry.mjs"), str(tmp_path / "quad.zip")],
        cwd=root, check=True, timeout=20,
    )
    with ZipFile(tmp_path / "quad.zip") as archive:
        assert archive.testzip() is None
        assert "assembly.stl" in archive.namelist()
        assert "stl/center-plate.stl" in archive.namelist()
        for line in archive.read("SHA256SUMS").decode().splitlines():
            digest, filename = line.split("  ")
            assert hashlib.sha256(archive.read(filename)).hexdigest() == digest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is needed to produce the test STL")
def test_exported_stl_imports_through_studio_upload(tmp_path: Path):
    pytest.importorskip("numpy")
    root = Path(__file__).resolve().parents[2]
    archive_path = tmp_path / "quad.zip"
    subprocess.run(
        ["node", str(root / "tests/unit/drones_geometry.mjs"), str(archive_path)],
        cwd=root, check=True, timeout=20,
    )
    with ZipFile(archive_path) as archive:
        payload = archive.read("stl/center-plate.stl")
    studio = run_studio(tmp_path, port=0, open_browser=False, block=False, empty=True)
    server = studio["server"]
    try:
        base = studio["url"].rstrip("/")
        with urlopen(base + "/drones", timeout=5) as page:
            assert b"Airframe configurator" in page.read()
        body = {
            "filename": "center-plate.STL",
            "content_base64": base64.b64encode(payload).decode(),
        }
        request = Request(base + "/api/upload-step", data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json",
        })
        with urlopen(request, timeout=5) as response:
            assert json.load(response)["ok"] is True
        assert list(tmp_path.rglob("center-plate_*.stl"))
    finally:
        server.shutdown()
        server.server_close()


def test_online_review_returns_model_commentary_for_approved_account(monkeypatch):
    from email.message import Message

    from physical_agent.hardware import studio_ai_mode

    class Request:
        def __init__(self):
            self.headers = Message()
            self.headers["Host"] = "physide.org"
            self.headers["Origin"] = "https://physide.org"
            self.headers["Content-Type"] = "application/json"
            self.headers["Content-Length"] = "128"
            self._auth_user = {"email": "reviewer@example.com"}

        def _body(self):
            return {
                "airframe": "quad",
                "comparisons": [{
                    "variant": "Current design", "rotor_gap_mm": 22, "geometry_checks_to_review": 0,
                }],
            }

        def _json(self, payload, status=200):
            return status, payload

    monkeypatch.setenv("FRANKLIN_DRONES_REVIEW_EMAILS", "reviewer@example.com")

    def commentary(goal, summary):
        assert "civilian" in goal
        assert summary["comparisons"][0]["rotor_gap_mm"] == 22
        return {
            "status": "model", "text": "Check component fit next.",
            "prompt_sha256": "a" * 64, "response_sha256": "b" * 64,
        }

    monkeypatch.setattr(studio_ai_mode, "_llm_comment", commentary)
    request = Request()
    status, payload = handle_review(request)
    assert status == 200
    assert payload["physical_validation"] is False
    assert payload["commentary"] == "Check component fit next."
    request._auth_user = {"email": "someone-else@example.com"}
    assert handle_review(request)[0] == 403
