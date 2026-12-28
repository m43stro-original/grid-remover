"""Smoke tests for the FastAPI Web UI endpoints (upload, multi-page preview, async export)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import time

import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pymupdf

from grid_remover.web_app import create_app


def _make_sample_pdf(path: Path, n_pages: int = 2) -> None:
    doc = pymupdf.open()
    for pi in range(n_pages):
        p = doc.new_page(width=595, height=842)
        img = np.full((800, 640, 3), (236, 234, 229), dtype=np.uint8)
        for y in range(20, 800, 44):
            cv2.line(img, (0, y), (639, y), (138, 138, 138), 2, lineType=cv2.LINE_AA)
        for x in range(20, 640, 44):
            cv2.line(img, (x, 0), (x, 799), (138, 138, 138), 2, lineType=cv2.LINE_AA)
        cv2.putText(img, f"Page {pi + 1}: x = 10", (60, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (35, 55, 165), 3, cv2.LINE_AA)
        buf = BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=92)
        p.insert_image(pymupdf.Rect(20, 20, 575, 780), stream=buf.getvalue())
        p.insert_text((480, 815), f"AnyScanner P{pi + 1}", fontsize=10)
    doc.save(str(path))
    doc.close()


def test_web_ui_upload_multipage_preview_and_async_export(tmp_path: Path) -> None:
    in_pdf = tmp_path / "sample.pdf"
    _make_sample_pdf(in_pdf, n_pages=2)

    app = create_app(storage_dir=tmp_path / "store")
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Grid Remover" in r_home.text

    with in_pdf.open("rb") as fh:
        r_up = client.post("/api/upload", files={"file": ("sample.pdf", fh, "application/pdf")})
    assert r_up.status_code == 200
    up = r_up.json()
    assert up["page_count"] == 2
    fid = up["file_id"]

    # Preview page 1 and page 2 cleanly
    for page_num in (1, 2):
        r_p = client.post("/api/preview", json={"file_id": fid, "page": page_num, "strength": 0.85})
        assert r_p.status_code == 200
        d = r_p.json()
        assert d["page"] == page_num
        assert d["grid_detected"] is True
        assert d["before_data_url"].startswith("data:image/jpeg;base64,")
        assert d["after_data_url"].startswith("data:image/jpeg;base64,")

    # Cached re-render on page 1 at 100% is fast
    r_cached = client.post("/api/preview", json={"file_id": fid, "page": 1, "strength": 1.0})
    assert r_cached.status_code == 200
    assert r_cached.json()["elapsed_sec"] < 2.0

    # Async export job flow: start -> poll status -> download
    r_start = client.post("/api/export/start", json={"file_id": fid, "strength": 0.9, "lossless": False})
    assert r_start.status_code == 200
    job_id = r_start.json()["job_id"]

    status = None
    for _ in range(60):
        r_st = client.get(f"/api/export/status/{job_id}")
        assert r_st.status_code == 200
        status = r_st.json()
        if status["status"] in ("done", "error"):
            break
        time.sleep(0.25)

    assert status is not None and status["status"] == "done", f"Export failed: {status}"
    assert status["current_page"] == 2
    assert status["total_pages"] == 2

    r_dl = client.get(f"/api/export/download/{job_id}")
    assert r_dl.status_code == 200
    assert r_dl.headers["content-type"] == "application/pdf"
    out_doc = pymupdf.open(stream=r_dl.content, filetype="pdf")
    try:
        assert len(out_doc) == 2
        assert out_doc[0].get_text() == "AnyScanner P1\n"
        assert out_doc[1].get_text() == "AnyScanner P2\n"
    finally:
        out_doc.close()
