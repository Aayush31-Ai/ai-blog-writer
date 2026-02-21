"""
Main package initialization file.
"""

from .research import main
from .converter.pdf_converter import PDFConverter, convert_markdown_to_pdf
from .types import (
    Task,
    Plan,
    EvidenceItem,
    RouterDecision,
    EvidencePack,
    State,
    SearchResult,
)

__version__ = "1.0.0"
__all__ = [
    "main",
    "PDFConverter",
    "convert_markdown_to_pdf",
    "Task",
    "Plan",
    "EvidenceItem",
    "RouterDecision",
    "EvidencePack",
    "State",
    "SearchResult",
]

# Configure logging when package is imported
import logging

logging.basicConfig(
    level=logging.DEBUG, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
