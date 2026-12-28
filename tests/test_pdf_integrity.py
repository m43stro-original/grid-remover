"""Tests verifying lossless PDF container structure preservation during in-place XObject replacement."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pymupdf
import pytest

from grid_remover import ProcessingConfig, process_pdf


def _make_simple_grid_image(w: int, h: int, cell: int = 44) -> np.ndarray:
    """Create a clean synthetic squared notebook page with blue ink strokes."""
    img = np.full((h, w, 3), (236, 234, 229), dtype=np.uint8)
    for y in range(cell // 2, h, cell):
        cv2.line(img, (0, y), (w - 1, y), (138, 138, 138), 2, lineType=cv2.LINE_AA)
    for x in range(cell // 2, w, cell):
        cv2.line(img, (x, 0), (x, h - 1), (138, 138, 138), 2, lineType=cv2.LINE_AA)
    # Add blue handwriting strokes
    cv2.putText(img, "S0 - S30 = 453", (60, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (35, 55, 165), 3, cv2.LINE_AA)
    cv2.line(img, (60, 220), (360, 220), (35, 55, 165), 3, cv2.LINE_AA)
    return img


def _make_gridless_image(w: int, h: int) -> np.ndarray:
    """Create a plain document page with no periodic grid."""
    img = np.full((h, w, 3), (248, 248, 246), dtype=np.uint8)
    cv2.putText(img, "Cover Page", (120, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (30, 30, 30), 3, cv2.LINE_AA)
    cv2.circle(img, (w // 2, h // 2 + 80), 90, (40, 90, 180), 4, lineType=cv2.LINE_AA)
    return img


def _encode_jpeg(rgb: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _create_test_pdf(path: Path) -> dict:
    """Create a 3-page PDF: landscape grid + watermark, portrait grid + watermark, gridless page."""
    doc = pymupdf.open()
    doc.set_metadata({"title": "Notebook Test", "author": "QA Suite", "subject": "Math"})

    logo = np.full((80, 80, 3), (70, 120, 210), dtype=np.uint8)
    cv2.putText(logo, "AS", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    logo_bytes = _encode_jpeg(logo)
    logo_hash = hashlib.sha256(logo_bytes).hexdigest()

    # Page 1: landscape A4
    p1 = doc.new_page(width=842, height=595)
    p1.insert_image(pymupdf.Rect(90, 0, 750, 535), stream=_encode_jpeg(_make_simple_grid_image(900, 720)))
    p1.insert_image(pymupdf.Rect(740, 550, 770, 580), stream=logo_bytes)
    p1.insert_text((775, 570), "AnyScanner", fontsize=10)

    # Page 2: portrait A4
    p2 = doc.new_page(width=595, height=842)
    p2.insert_image(pymupdf.Rect(18, 0, 578, 780), stream=_encode_jpeg(_make_simple_grid_image(720, 960)))
    p2.insert_image(pymupdf.Rect(485, 800, 515, 830), stream=logo_bytes)
    p2.insert_text((520, 820), "AnyScanner", fontsize=10)

    # Page 3: gridless cover page
    p3 = doc.new_page(width=595, height=842)
    gridless_bytes = _encode_jpeg(_make_gridless_image(720, 960))
    gridless_hash = hashlib.sha256(gridless_bytes).hexdigest()
    p3.insert_image(pymupdf.Rect(0, 0, 595, 842), stream=gridless_bytes)
    p3.insert_text((50, 50), "Untouched OCR Text", fontsize=12)

    doc.save(str(path))
    doc.close()
    return {"logo_hash": logo_hash, "gridless_hash": gridless_hash}


def test_pdf_preserves_structure_metadata_ocr_and_watermarks(tmp_path: Path) -> None:
    in_pdf = tmp_path / "input.pdf"
    out_pdf = tmp_path / "output.pdf"
    refs = _create_test_pdf(in_pdf)

    report = process_pdf(in_pdf, out_pdf, config=ProcessingConfig(strength=0.95))
    assert out_pdf.exists()
    assert report.total_pages == 3
    assert report.images_modified == 2
    assert report.pages_processed == 2

    orig_doc = pymupdf.open(str(in_pdf))
    new_doc = pymupdf.open(str(out_pdf))
    try:
        assert len(new_doc) == len(orig_doc) == 3
        assert new_doc.metadata["title"] == "Notebook Test"
        assert new_doc.metadata["author"] == "QA Suite"

        for i in range(3):
            p_old = orig_doc[i]
            p_new = new_doc[i]
            assert p_new.rect == p_old.rect
            assert p_new.mediabox == p_old.mediabox
            assert p_new.rotation == p_old.rotation
            assert p_new.get_text() == p_old.get_text()

            old_imgs = p_old.get_images(full=True)
            new_imgs = p_new.get_images(full=True)
            assert len(new_imgs) == len(old_imgs)

            for oi, ni in zip(old_imgs, new_imgs):
                # Same pixel dimensions preserved
                assert (ni[2], ni[3]) == (oi[2], oi[3])
                # Small watermark (80x80) remains bit-for-bit untouched
                if oi[2] == 80 and oi[3] == 80:
                    raw = new_doc.extract_image(ni[0])["image"]
                    assert hashlib.sha256(raw).hexdigest() == refs["logo_hash"]

        # Page 3 (gridless) image stream must remain bit-for-bit identical
        p3_xref = new_doc[2].get_images(full=True)[0][0]
        p3_raw = new_doc.extract_image(p3_xref)["image"]
        assert hashlib.sha256(p3_raw).hexdigest() == refs["gridless_hash"]
    finally:
        orig_doc.close()
        new_doc.close()


def test_pdf_lossless_and_page_selection(tmp_path: Path) -> None:
    in_pdf = tmp_path / "input.pdf"
    out_pdf = tmp_path / "output_p1.pdf"
    _create_test_pdf(in_pdf)

    report = process_pdf(
        in_pdf,
        out_pdf,
        config=ProcessingConfig(strength=0.80, lossless=True),
        pages="1",
    )
    assert report.pages_processed == 1
    assert report.images_modified == 1

    orig_doc = pymupdf.open(str(in_pdf))
    new_doc = pymupdf.open(str(out_pdf))
    try:
        # Page 2 must be completely untouched when only page 1 was selected
        p2_old_xref = [img[0] for img in orig_doc[1].get_images(full=True) if img[2] > 300][0]
        p2_new_xref = [img[0] for img in new_doc[1].get_images(full=True) if img[2] > 300][0]
        assert orig_doc.extract_image(p2_old_xref)["image"] == new_doc.extract_image(p2_new_xref)["image"]
    finally:
        orig_doc.close()
        new_doc.close()
