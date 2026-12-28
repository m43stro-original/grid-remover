"""Configuration objects for grid removal and PDF processing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


ColorMode = Literal["auto", "color+geometry", "geometry"]


@dataclass
class ProcessingConfig:
    """Controls grid removal strength, ink protection, PDF encoding, and diagnostics.

    Attributes:
        strength: Grid removal / fading intensity in [0.0, 1.0].
            0.0 leaves the image unchanged; 0.75-0.85 makes grid lines much fainter;
            1.0 removes the grid completely.
        color_mode: How chromaticity is used to separate handwriting from the grid.
            - "auto": Automatically detects whether ink and grid differ in chromaticity.
            - "color+geometry": Always uses CIELAB color protection alongside geometry.
            - "geometry": Pure structural/geometric separation (useful for grayscale scans).
        polish: Gentle residual micro-polish strictly on guaranteed ink-free grid pixels
            at high removal strengths (>= 0.85).
        jpeg_quality: Output JPEG quality (1-100) when replacing JPEG XObjects in a PDF
            with lossless=False. Uses 4:4:4 chroma subsampling for zero color bleeding.
        lossless: If True, encodes modified PDF page images losslessly (PNG/FlateDecode)
            instead of JPEG. Larger file size, zero re-compression loss.
        min_image_side: Minimum pixel side length for an embedded PDF image to be treated
            as a scanned page (smaller images like scanner logos/watermarks are skipped).
        min_area_ratio: Minimum fraction of page area covered by an embedded image to be
            processed (protects decorative icons/watermarks).
        skip_if_no_grid: If True, pages without a statistically significant periodic grid
            are left bit-for-bit unchanged.
        debug_dir: Optional directory for writing diagnostic visualizations (detected grid
            mesh overlay, ink mask, optical density map, before/after crops).
    """

    strength: float = 0.85
    color_mode: ColorMode = "auto"
    polish: bool = True
    jpeg_quality: int = 95
    lossless: bool = False
    min_image_side: int = 300
    min_area_ratio: float = 0.15
    skip_if_no_grid: bool = True
    debug_dir: Path | None = None

    def validated(self) -> "ProcessingConfig":
        if not (0.0 <= self.strength <= 1.0):
            raise ValueError(f"strength must be in [0.0, 1.0], got {self.strength}")
        if self.color_mode not in ("auto", "color+geometry", "geometry"):
            raise ValueError(f"Unsupported color_mode: {self.color_mode}")
        if not (1 <= self.jpeg_quality <= 100):
            raise ValueError(f"jpeg_quality must be in [1, 100], got {self.jpeg_quality}")
        return self
