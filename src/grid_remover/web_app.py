"""Lightweight local/hosted FastAPI web UI for interactive grid-removal preview and async PDF export."""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import gc
from io import BytesIO
import json
from pathlib import Path
import shutil
import threading
import time
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image
from pydantic import BaseModel, Field
import numpy as np
import pymupdf
import uvicorn

from .config import ColorMode, ProcessingConfig
from .pdf_io import IMAGE_EXTS, process_file
from .pipeline import AnalyzedSheet, analyze_image, render_analyzed


PREVIEW_MAX_DIM = 1800


@dataclass
class UploadedDoc:
    file_id: str
    filename: str
    path: Path
    is_pdf: bool
    page_count: int


@dataclass
class ExportJob:
    job_id: str
    file_id: str
    filename: str
    out_path: Path
    media_type: str
    status: str = "queued"      # queued | running | done | error
    current_page: int = 0
    total_pages: int = 1
    message: str = "В очереди на обработку..."
    error: str | None = None
    created_at: float = 0.0


class PreviewRequest(BaseModel):
    file_id: str
    page: int = Field(default=1, ge=1)
    strength: float = Field(default=0.85, ge=0.0, le=1.0)
    color_mode: ColorMode = "auto"
    polish: bool = True


class ExportRequest(BaseModel):
    file_id: str
    strength: float = Field(default=0.85, ge=0.0, le=1.0)
    color_mode: ColorMode = "auto"
    polish: bool = True
    lossless: bool = False
    jpeg_quality: int = Field(default=95, ge=50, le=100)


def _rgb_to_data_url(rgb_u8: np.ndarray, max_dim: int = PREVIEW_MAX_DIM) -> str:
    """Encode RGB array as crisp JPEG data URL for fast browser before/after comparison."""
    h, w = rgb_u8.shape[:2]
    im = Image.fromarray(rgb_u8, mode="RGB")
    if max(h, w) > max_dim:
        im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=92, subsampling=0)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _extract_page_rgb(doc_rec: UploadedDoc, page_1idx: int, max_dim: int | None = None) -> np.ndarray:
    """Extract the primary sheet image of a PDF page (optionally downsampled for fast preview)."""
    if not doc_rec.is_pdf:
        with Image.open(doc_rec.path) as im:
            im_rgb = im.convert("RGB")
            if max_dim and max(im_rgb.size) > max_dim:
                im_rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            return np.asarray(im_rgb, dtype=np.uint8)

    pdf = pymupdf.open(str(doc_rec.path))
    try:
        if not (1 <= page_1idx <= len(pdf)):
            raise HTTPException(status_code=400, detail=f"Неверный номер страницы: {page_1idx}")
        page = pdf[page_1idx - 1]
        imgs = page.get_images(full=True)
        best_xref = None
        best_area = 0
        for info in imgs:
            xref, w, h = int(info[0]), int(info[2]), int(info[3])
            if min(w, h) >= 300 and w * h > best_area:
                best_area = w * h
                best_xref = xref

        if best_xref is not None:
            raw = pdf.extract_image(best_xref)["image"]
            with Image.open(BytesIO(raw)) as im:
                im_rgb = im.convert("RGB")
                if max_dim and max(im_rgb.size) > max_dim:
                    im_rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                return np.asarray(im_rgb, dtype=np.uint8)

        pix = page.get_pixmap(dpi=150, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
        if max_dim and max(arr.shape[:2]) > max_dim:
            im_rgb = Image.fromarray(arr, mode="RGB")
            im_rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            return np.asarray(im_rgb, dtype=np.uint8)
        return arr
    finally:
        pdf.close()


def create_app(preload_path: Path | None = None, storage_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="Grid Remover UI")

    # Persistent store survives service restarts so active browser sessions don't lose file_ids.
    store_root = storage_dir or Path("/var/tmp/grid_remover_ui_store")
    store_root.mkdir(parents=True, exist_ok=True)
    uploads_dir = store_root / "uploads"
    exports_dir = store_root / "exports"
    uploads_dir.mkdir(exist_ok=True)
    exports_dir.mkdir(exist_ok=True)

    docs: dict[str, UploadedDoc] = {}
    jobs: dict[str, ExportJob] = {}
    analysis_cache: dict[tuple[str, int, str], tuple[AnalyzedSheet, str]] = {}

    # Single compute lock serializes heavy image/PDF processing so concurrent browser requests
    # can NEVER stampede RAM and trigger the Linux OOM killer.
    compute_lock = threading.Lock()
    state_lock = threading.Lock()
    preloaded_id: str | None = None

    static_dir = Path(__file__).resolve().parents[2] / "static"

    def _cleanup_old_files(max_age_sec: float = 12 * 3600) -> None:
        now = time.time()
        for folder in (uploads_dir, exports_dir):
            for p in folder.iterdir():
                try:
                    if now - p.stat().st_mtime > max_age_sec:
                        p.unlink(missing_ok=True)
                except OSError:
                    pass

    def _save_meta(rec: UploadedDoc) -> None:
        meta_path = uploads_dir / f"{rec.file_id}.json"
        meta_path.write_text(
            json.dumps(
                {
                    "file_id": rec.file_id,
                    "filename": rec.filename,
                    "path": str(rec.path),
                    "is_pdf": rec.is_pdf,
                    "page_count": rec.page_count,
                }
            ),
            encoding="utf-8",
        )

    def _load_doc(file_id: str) -> UploadedDoc | None:
        with state_lock:
            rec = docs.get(file_id)
            if rec is not None and rec.path.exists():
                return rec
        meta_path = uploads_dir / f"{file_id}.json"
        if not meta_path.exists():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            p = Path(meta["path"])
            if not p.exists():
                return None
            rec = UploadedDoc(
                file_id=meta["file_id"],
                filename=meta["filename"],
                path=p,
                is_pdf=bool(meta["is_pdf"]),
                page_count=int(meta["page_count"]),
            )
            with state_lock:
                docs[file_id] = rec
            return rec
        except Exception:
            return None

    def _register_file(src_path: Path, filename: str, fixed_id: str | None = None) -> UploadedDoc:
        ext = src_path.suffix.lower()
        if ext != ".pdf" and ext not in IMAGE_EXTS:
            raise HTTPException(status_code=400, detail=f"Неподдерживаемый формат файла: {ext}")
        fid = fixed_id or uuid.uuid4().hex[:12]
        dst = uploads_dir / f"{fid}{ext}"
        if src_path.resolve() != dst.resolve():
            shutil.copy2(src_path, dst)

        if ext == ".pdf":
            pdf = pymupdf.open(str(dst))
            try:
                n_pages = len(pdf)
            finally:
                pdf.close()
            rec = UploadedDoc(fid, filename, dst, True, n_pages)
        else:
            rec = UploadedDoc(fid, filename, dst, False, 1)

        with state_lock:
            docs[fid] = rec
        _save_meta(rec)
        return rec

    _cleanup_old_files()
    if preload_path is not None and preload_path.exists():
        rec = _register_file(preload_path, preload_path.name, fixed_id="preloaded")
        preloaded_id = rec.file_id

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = static_dir / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="UI template not found")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/preloaded")
    def get_preloaded() -> dict:
        if preloaded_id:
            rec = _load_doc(preloaded_id)
            if rec is not None:
                return {
                    "file_id": rec.file_id,
                    "filename": rec.filename,
                    "page_count": rec.page_count,
                }
        return {"file_id": None}

    @app.post("/api/upload")
    async def upload(file: UploadFile = File(...)) -> dict:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Не указано имя файла.")
        ext = Path(file.filename).suffix.lower()
        if ext != ".pdf" and ext not in IMAGE_EXTS:
            raise HTTPException(status_code=400, detail=f"Неподдерживаемый формат: {ext}")

        fid = uuid.uuid4().hex[:12]
        dst = uploads_dir / f"{fid}{ext}"
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Файл пустой.")
        dst.write_bytes(data)

        if ext == ".pdf":
            try:
                pdf = pymupdf.open(str(dst))
                n_pages = len(pdf)
                pdf.close()
            except Exception as exc:
                dst.unlink(missing_ok=True)
                raise HTTPException(status_code=400, detail=f"Не удалось открыть PDF: {exc}")
            rec = UploadedDoc(fid, file.filename, dst, True, n_pages)
        else:
            rec = UploadedDoc(fid, file.filename, dst, False, 1)

        with state_lock:
            docs[fid] = rec
        _save_meta(rec)
        return {
            "file_id": rec.file_id,
            "filename": rec.filename,
            "page_count": rec.page_count,
        }

    @app.post("/api/preview")
    def preview(req: PreviewRequest) -> dict:
        rec = _load_doc(req.file_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Файл не найден. Загрузите его снова.")
        if req.page > rec.page_count:
            raise HTTPException(
                status_code=400,
                detail=f"В документе всего {rec.page_count} стр. (запрошена {req.page}).",
            )

        cache_key = (req.file_id, req.page, req.color_mode)
        with state_lock:
            cached = analysis_cache.get(cache_key)

        if cached is None:
            # Serialize analysis under compute_lock & downsample to <=1800px for ~10x faster,
            # ~10x leaner browser preview (~60 MB RAM, ~2s per page). Full resolution is always
            # used on export!
            with compute_lock:
                with state_lock:
                    cached = analysis_cache.get(cache_key)
                if cached is None:
                    rgb_u8 = _extract_page_rgb(rec, req.page, max_dim=PREVIEW_MAX_DIM)
                    analyzed = analyze_image(rgb_u8, color_mode=req.color_mode)
                    before_url = _rgb_to_data_url(rgb_u8, max_dim=PREVIEW_MAX_DIM)
                    del rgb_u8
                    with state_lock:
                        while len(analysis_cache) >= 8:
                            analysis_cache.pop(next(iter(analysis_cache)))
                        analysis_cache[cache_key] = (analyzed, before_url)
                    cached = (analyzed, before_url)
                    gc.collect()

        analyzed, before_url = cached
        res = render_analyzed(analyzed, strength=req.strength, polish=req.polish)
        after_url = _rgb_to_data_url(res.image_rgb, max_dim=PREVIEW_MAX_DIM)

        return {
            "page": req.page,
            "before_data_url": before_url,
            "after_data_url": after_url,
            "grid_detected": res.grid_detected,
            "n_h_lines": res.n_h_lines,
            "n_v_lines": res.n_v_lines,
            "cell_h": res.cell_h,
            "cell_v": res.cell_v,
            "beta_cross": res.beta_cross,
            "gamma_ink": res.gamma_ink,
            "elapsed_sec": res.elapsed_sec,
        }

    def _run_export_job(job: ExportJob, rec: UploadedDoc, req: ExportRequest) -> None:
        cfg = ProcessingConfig(
            strength=req.strength,
            color_mode=req.color_mode,
            polish=req.polish,
            lossless=req.lossless,
            jpeg_quality=req.jpeg_quality,
        )

        def _on_progress(done: int, total: int, msg: str) -> None:
            with state_lock:
                job.current_page = done
                job.total_pages = max(1, total)
                job.message = msg

        try:
            with compute_lock:
                # Release preview cache temporarily if needed to keep maximum RAM headroom
                with state_lock:
                    job.status = "running"
                    job.message = f"Подготовка {rec.page_count} стр. в полном разрешении..."
                gc.collect()
                process_file(rec.path, job.out_path, config=cfg, progress_cb=_on_progress)
                gc.collect()
            with state_lock:
                job.status = "done"
                job.current_page = job.total_pages
                job.message = "Файл готов к скачиванию."
        except Exception as exc:
            with state_lock:
                job.status = "error"
                job.error = str(exc) or "Внутренняя ошибка обработки файла."
                job.message = f"Ошибка обработки: {job.error}"

    @app.post("/api/export/start")
    def start_export(req: ExportRequest) -> dict:
        """Start full-resolution background export (immune to Cloudflare 100s timeout)."""
        rec = _load_doc(req.file_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Файл не найден. Загрузите его снова.")

        job_id = uuid.uuid4().hex[:12]
        out_path = exports_dir / f"{rec.file_id}_{job_id}{rec.path.suffix}"
        media_type = "application/pdf" if rec.is_pdf else "application/octet-stream"
        job = ExportJob(
            job_id=job_id,
            file_id=rec.file_id,
            filename=f"{Path(rec.filename).stem}_cleaned{rec.path.suffix}",
            out_path=out_path,
            media_type=media_type,
            total_pages=rec.page_count,
            created_at=time.time(),
        )
        with state_lock:
            jobs[job_id] = job

        worker = threading.Thread(target=_run_export_job, args=(job, rec, req), daemon=True)
        worker.start()

        return {
            "job_id": job_id,
            "status": job.status,
            "total_pages": job.total_pages,
        }

    @app.get("/api/export/status/{job_id}")
    def export_status(job_id: str) -> dict:
        with state_lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Задача экспорта не найдена.")
            return {
                "job_id": job.job_id,
                "status": job.status,
                "current_page": job.current_page,
                "total_pages": job.total_pages,
                "message": job.message,
                "error": job.error,
                "filename": job.filename,
            }

    @app.get("/api/export/download/{job_id}")
    def export_download(job_id: str) -> Response:
        with state_lock:
            job = jobs.get(job_id)
        if job is None or job.status != "done" or not job.out_path.exists():
            raise HTTPException(status_code=404, detail="Готовый файл не найден.")
        return FileResponse(
            path=str(job.out_path),
            media_type=job.media_type,
            filename=job.filename,
        )

    @app.post("/api/export")
    def export_file_sync(req: ExportRequest) -> Response:
        """Direct synchronous export (kept for small files & API compatibility)."""
        rec = _load_doc(req.file_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Файл не найден. Загрузите его снова.")

        out_path = exports_dir / f"{rec.file_id}_sync_{uuid.uuid4().hex[:6]}{rec.path.suffix}"
        cfg = ProcessingConfig(
            strength=req.strength,
            color_mode=req.color_mode,
            polish=req.polish,
            lossless=req.lossless,
            jpeg_quality=req.jpeg_quality,
        )
        with compute_lock:
            gc.collect()
            process_file(rec.path, out_path, config=cfg)
            gc.collect()
        media_type = "application/pdf" if rec.is_pdf else "application/octet-stream"
        return FileResponse(
            path=str(out_path),
            media_type=media_type,
            filename=f"{Path(rec.filename).stem}_cleaned{rec.path.suffix}",
        )

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="grid-remover-ui",
        description="Launch interactive Web UI for PDF/image grid removal.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port number (default: 8765)")
    parser.add_argument(
        "--preload",
        type=Path,
        default=None,
        help="Optional PDF or image path to preload automatically in the UI",
    )
    args = parser.parse_args(argv)

    app = create_app(preload_path=args.preload)
    print(f"Grid Remover UI running at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
