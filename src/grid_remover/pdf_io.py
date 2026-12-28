"""Lossless-structure PDF processing (in-place XObject replacement) and standalone image I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
from io import BytesIO
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from PIL import Image
import pymupdf

from .config import ProcessingConfig
from .pipeline import ProcessResult, process_image


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


@dataclass
class PageImageReport:
    page_number: int          # 1-indexed
    xref: int
    width: int
    height: int
    skipped_reason: str | None
    result: ProcessResult | None = None


@dataclass
class PdfProcessReport:
    input_path: Path
    output_path: Path
    total_pages: int
    pages_processed: int
    images_modified: int
    images_skipped: int
    items: list[PageImageReport] = field(default_factory=list)


def parse_page_selection(spec: str | None, total_pages: int) -> set[int]:
    """Parse 1-indexed page ranges like '1,3-5' into 0-indexed page indices."""
    if not spec or spec.strip().lower() == "all":
        return set(range(total_pages))
    selected: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            a = max(1, int(a_s.strip()))
            b = min(total_pages, int(b_s.strip()))
            for p in range(a, b + 1):
                selected.add(p - 1)
        else:
            p = int(part)
            if 1 <= p <= total_pages:
                selected.add(p - 1)
    return selected


def _encode_image_bytes(
    rgb_u8: np.ndarray,
    orig_ext: str,
    was_grayscale: bool,
    alpha_u8: np.ndarray | None,
    config: ProcessingConfig,
) -> bytes:
    """Encode processed image for PDF XObject replacement."""
    buf = BytesIO()
    if alpha_u8 is not None:
        rgba = np.dstack([rgb_u8, alpha_u8])
        Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", compress_level=6)
        return buf.getvalue()

    if was_grayscale:
        gray = np.clip(
            np.rint(0.299 * rgb_u8[..., 0] + 0.587 * rgb_u8[..., 1] + 0.114 * rgb_u8[..., 2]),
            0,
            255,
        ).astype(np.uint8)
        pil_img = Image.fromarray(gray, mode="L")
    else:
        pil_img = Image.fromarray(rgb_u8, mode="RGB")

    use_png = config.lossless or orig_ext.lower() in {"png", "flate"}
    if use_png:
        pil_img.save(buf, format="PNG", compress_level=6)
    else:
        save_kwargs = {"format": "JPEG", "quality": config.jpeg_quality, "optimize": True}
        if not was_grayscale:
            save_kwargs["subsampling"] = 0  # 4:4:4 preserves crisp blue ink edges
        pil_img.save(buf, **save_kwargs)
    return buf.getvalue()


def _replace_image_in_place(doc: pymupdf.Document, target_xref: int, stream: bytes) -> None:
    """Replace an image XObject's stream cleanly in-place without dirtying any real page's resources.

    Unlike Page.replace_image(), which leaves an extra /XObject alias and empty /Contents stream on
    the target page, inserting onto a temporary scratch page and copying the XObject via xref_copy
    keeps every real page's /Resources and /Contents byte-for-byte untouched.
    """
    tmp_page = doc.new_page(width=100, height=100)
    try:
        new_xref = tmp_page.insert_image(tmp_page.rect, stream=stream)
        doc.xref_copy(new_xref, target_xref)
    finally:
        doc.delete_page(len(doc) - 1)


def process_pdf(
    input_path: str | Path,
    output_path: str | Path,
    config: ProcessingConfig | None = None,
    pages: Iterable[int] | str | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> PdfProcessReport:
    """Process a PDF by replacing only scanned notebook page XObjects in-place.

    Preserves:
    - Exact PDF container structure, metadata, outlines/bookmarks, annotations
    - Page dimensions (MediaBox / CropBox) and rotations
    - Text / OCR layers (e.g. AnyScanner text)
    - Small non-page images / logos / watermarks
    - Pages without a periodic grid (bit-for-bit untouched)
    """
    cfg = (config or ProcessingConfig()).validated()
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(str(in_path))
    try:
        total_pages = len(doc)
        if isinstance(pages, str) or pages is None:
            selected_pages = parse_page_selection(pages, total_pages)
        else:
            selected_pages = {p for p in pages if 0 <= p < total_pages}

        report = PdfProcessReport(
            input_path=in_path,
            output_path=out_path,
            total_pages=total_pages,
            pages_processed=0,
            images_modified=0,
            images_skipped=0,
        )
        seen_xrefs: set[int] = set()

        total_selected = max(1, len(selected_pages))
        done_selected = 0

        for page_idx in range(total_pages):
            if page_idx not in selected_pages:
                continue
            if progress_cb is not None:
                progress_cb(
                    done_selected,
                    total_selected,
                    f"Обработка страницы {page_idx + 1} из {total_pages}...",
                )
            page = doc[page_idx]
            page_area = max(float(page.rect.width * page.rect.height), 1.0)
            imgs = page.get_images(full=True)
            page_had_work = False

            for img_info in imgs:
                xref = int(img_info[0])
                smask_xref = int(img_info[1])
                img_w = int(img_info[2])
                img_h = int(img_info[3])

                if xref in seen_xrefs:
                    continue

                if min(img_w, img_h) < cfg.min_image_side:
                    report.images_skipped += 1
                    report.items.append(
                        PageImageReport(
                            page_number=page_idx + 1,
                            xref=xref,
                            width=img_w,
                            height=img_h,
                            skipped_reason=f"small image ({img_w}x{img_h} < {cfg.min_image_side})",
                        )
                    )
                    continue

                # Check rendered area fraction on the page to protect watermarks/icons
                rects = page.get_image_rects(xref)
                if rects:
                    max_area_ratio = max(
                        float(r.width * r.height) / page_area for r in rects
                    )
                    if max_area_ratio < cfg.min_area_ratio:
                        report.images_skipped += 1
                        report.items.append(
                            PageImageReport(
                                page_number=page_idx + 1,
                                xref=xref,
                                width=img_w,
                                height=img_h,
                                skipped_reason=f"small page coverage ({max_area_ratio:.2%})",
                            )
                        )
                        continue

                seen_xrefs.add(xref)
                extracted = doc.extract_image(xref)
                raw_bytes = extracted["image"]
                orig_ext = str(extracted.get("ext", "jpeg"))

                with Image.open(BytesIO(raw_bytes)) as pil_im:
                    was_gray = pil_im.mode in ("L", "1")
                    rgb_u8 = np.asarray(pil_im.convert("RGB"), dtype=np.uint8)

                alpha_u8: np.ndarray | None = None
                if smask_xref > 0:
                    try:
                        sm_ext = doc.extract_image(smask_xref)
                        with Image.open(BytesIO(sm_ext["image"])) as sm_im:
                            alpha_u8 = np.asarray(sm_im.convert("L"), dtype=np.uint8)
                            if alpha_u8.shape[:2] != rgb_u8.shape[:2]:
                                alpha_u8 = None
                    except Exception:
                        alpha_u8 = None

                res = process_image(
                    rgb_u8,
                    config=cfg,
                    debug_prefix=f"page{page_idx + 1}_xref{xref}",
                )

                if res.modified or not cfg.skip_if_no_grid:
                    encoded = _encode_image_bytes(
                        res.image_rgb,
                        orig_ext=orig_ext,
                        was_grayscale=was_gray,
                        alpha_u8=alpha_u8,
                        config=cfg,
                    )
                    _replace_image_in_place(doc, xref, encoded)
                    report.images_modified += 1
                    page_had_work = True
                    report.items.append(
                        PageImageReport(
                            page_number=page_idx + 1,
                            xref=xref,
                            width=img_w,
                            height=img_h,
                            skipped_reason=None,
                            result=res,
                        )
                    )
                else:
                    report.images_skipped += 1
                    report.items.append(
                        PageImageReport(
                            page_number=page_idx + 1,
                            xref=xref,
                            width=img_w,
                            height=img_h,
                            skipped_reason="no periodic grid detected",
                            result=res,
                        )
                    )
                del rgb_u8, res
                gc.collect()

            if page_had_work:
                report.pages_processed += 1
            done_selected += 1
            if progress_cb is not None:
                progress_cb(
                    done_selected,
                    total_selected,
                    f"Готово страниц: {done_selected} из {total_selected}",
                )

        if progress_cb is not None:
            progress_cb(total_selected, total_selected, "Сохранение итогового PDF...")
        doc.save(str(out_path), garbage=4, deflate=True)
        return report
    finally:
        doc.close()


def process_image_file(
    input_path: str | Path,
    output_path: str | Path,
    config: ProcessingConfig | None = None,
) -> ProcessResult:
    """Process a standalone image file (PNG/JPG/WebP/TIFF)."""
    cfg = (config or ProcessingConfig()).validated()
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(in_path) as pil_im:
        has_alpha = pil_im.mode in ("RGBA", "LA")
        alpha = pil_im.split()[-1] if has_alpha else None
        rgb_u8 = np.asarray(pil_im.convert("RGB"), dtype=np.uint8)

    res = process_image(rgb_u8, config=cfg, debug_prefix=in_path.stem)

    out_im = Image.fromarray(res.image_rgb, mode="RGB")
    if alpha is not None and out_path.suffix.lower() in (".png", ".webp", ".tif", ".tiff"):
        out_im.putalpha(alpha)

    ext = out_path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        out_im.save(out_path, format="JPEG", quality=cfg.jpeg_quality, subsampling=0, optimize=True)
    else:
        out_im.save(out_path)
    return res


def process_file(
    input_path: str | Path,
    output_path: str | Path,
    config: ProcessingConfig | None = None,
    pages: str | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> PdfProcessReport | ProcessResult:
    """Dispatch PDF or standalone image processing based on input extension."""
    in_path = Path(input_path)
    if in_path.suffix.lower() == ".pdf":
        return process_pdf(in_path, output_path, config=config, pages=pages, progress_cb=progress_cb)
    if in_path.suffix.lower() in IMAGE_EXTS:
        if progress_cb is not None:
            progress_cb(0, 1, "Обработка изображения...")
        res = process_image_file(in_path, output_path, config=config)
        if progress_cb is not None:
            progress_cb(1, 1, "Сохранение завершено.")
        return res
    raise ValueError(f"Unsupported file format: {in_path.suffix}")
