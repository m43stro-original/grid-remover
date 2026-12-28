"""Command-line interface for grid-remover."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .config import ProcessingConfig
from .pdf_io import PdfProcessReport, process_file


def _default_output_path(input_path: Path, strength: float) -> Path:
    tag = "nogrid" if strength >= 0.99 else f"grid{int(round((1.0 - strength) * 100))}pct"
    return input_path.with_name(f"{input_path.stem}_{tag}{input_path.suffix}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grid-remover",
        description=(
            "Remove or fade squared notebook grid lines in scanned PDFs and images "
            "without altering the rest of the document or leaving artifacts."
        ),
    )
    parser.add_argument("input", type=Path, help="Input PDF or image file")
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=None,
        help="Output PDF or image path (defaults to <input>_nogrid.<ext>)",
    )
    parser.add_argument(
        "-s",
        "--strength",
        type=float,
        default=0.85,
        help="Grid removal strength in [0.0, 1.0]: 0.75-0.85 = much fainter, 1.0 = full removal (default: 0.85)",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "color+geometry", "geometry"),
        default="auto",
        help="Ink protection mode (default: auto)",
    )
    parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help="1-indexed PDF page selection, e.g. '1,3-5' (default: all pages)",
    )
    parser.add_argument(
        "--lossless",
        action="store_true",
        help="Encode modified PDF images losslessly (PNG/Flate) instead of HQ JPEG",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality when lossless is off (default: 95, 4:4:4 subsampling)",
    )
    parser.add_argument(
        "--no-polish",
        action="store_true",
        help="Disable ink-free micro-polish pass at strength >= 0.85",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="Optional directory to save diagnostic overlays (mesh, ink mask, density map, diff)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.input.exists():
        print(f"Error: input file not found: {args.input}", file=sys.stderr)
        return 2

    out_path = args.output or _default_output_path(args.input, args.strength)
    cfg = ProcessingConfig(
        strength=args.strength,
        color_mode=args.mode,
        polish=not args.no_polish,
        jpeg_quality=args.jpeg_quality,
        lossless=args.lossless,
        debug_dir=args.debug_dir,
    )

    res = process_file(args.input, out_path, config=cfg, pages=args.pages)

    if isinstance(res, PdfProcessReport):
        print(
            f"Saved: {res.output_path} "
            f"(pages modified: {res.pages_processed}/{res.total_pages}, "
            f"images modified: {res.images_modified}, skipped: {res.images_skipped})"
        )
        for item in res.items:
            if item.skipped_reason:
                print(
                    f"  Page {item.page_number} xref={item.xref} ({item.width}x{item.height}): "
                    f"skipped ({item.skipped_reason})"
                )
            elif item.result is not None:
                r = item.result
                print(
                    f"  Page {item.page_number} xref={item.xref} ({item.width}x{item.height}): "
                    f"{r.n_h_lines}H x {r.n_v_lines}V lines, cell={r.cell_h:.1f}x{r.cell_v:.1f}px, "
                    f"w=±{r.half_width}px, beta={r.beta_cross:.2f}, gamma={r.gamma_ink:.2f}, "
                    f"chroma={r.chroma_separation:.1f}, time={r.elapsed_sec:.2f}s"
                )
    else:
        print(
            f"Saved: {out_path} (detected={res.grid_detected}, "
            f"{res.n_h_lines}H x {res.n_v_lines}V lines, "
            f"cell={res.cell_h:.1f}x{res.cell_v:.1f}px, "
            f"beta={res.beta_cross:.2f}, gamma={res.gamma_ink:.2f}, "
            f"time={res.elapsed_sec:.2f}s)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
