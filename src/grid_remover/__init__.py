"""Artifact-free curved grid removal and fading tool for scanned notebook PDFs and images."""

from .config import ProcessingConfig
from .pipeline import ProcessResult, process_image
from .pdf_io import PdfProcessReport, process_file, process_pdf

__all__ = [
    "ProcessingConfig",
    "ProcessResult",
    "PdfProcessReport",
    "process_image",
    "process_pdf",
    "process_file",
]
