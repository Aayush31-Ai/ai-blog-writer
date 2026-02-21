"""
Converter module for handling different output formats.
"""

import os
import sys
import logging
import subprocess
import hashlib
from pathlib import Path
from typing import Optional, Dict

logger = logging.getLogger(__name__)


class PDFConverter:
    """Handles PDF conversion from Markdown content."""

    def __init__(self, output_dir: str = "pdfs", cache_dir: str = "cache"):
        self.output_dir = Path(output_dir)
        self.cache_dir = Path(cache_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.cache_dir.mkdir(exist_ok=True)
        self.cache = self.load_cache()

        # Validate dependencies
        self.validate_dependencies()

    def validate_dependencies(self):
        """Check if required PDF generation tools are available."""
        try:
            # Check Pandoc
            subprocess.run(["pandoc", "--version"], check=True, capture_output=True)
            # Check WeasyPrint
            subprocess.run(["weasyprint", "--version"], check=True, capture_output=True)
            logger.debug("PDF dependencies validated successfully")
        except subprocess.CalledProcessError:
            logger.error("PDF dependencies not found. Please install:")
            logger.error("1. Pandoc: https://pandoc.org/installing.html")
            logger.error("2. WeasyPrint: pip install weasyprint")
            raise EnvironmentError(
                "PDF dependencies not found. Please install Pandoc and WeasyPrint."
            )

    def load_cache(self) -> Dict[str, str]:
        """Load cache of previously generated PDFs."""
        cache = {}
        if self.cache_dir.exists():
            for cache_file in self.cache_dir.glob("*.cache"):
                try:
                    with open(cache_file, "r") as f:
                        cache[cache_file.stem] = f.read()
                except Exception as e:
                    logger.warning(f"Failed to load cache file {cache_file}: {e}")
        return cache

    def get_content_hash(self, content: str) -> str:
        """Generate hash for content to use in caching."""
        return hashlib.md5(content.encode()).hexdigest()

    def convert_markdown(
        self, markdown_content: str, output_filename: str, template: str = "default"
    ) -> Path:
        """Convert Markdown content to PDF."""
        logger.debug(f"Starting PDF conversion for {output_filename}")
        logger.debug(f"Using template: {template}")
        logger.debug(f"Markdown content length: {len(markdown_content)} characters")

        # Create temporary markdown file
        temp_md = self.output_dir / f"temp_{output_filename}.md"
        temp_md.write_text(markdown_content, encoding="utf-8")

        # Determine output PDF path
        output_pdf = self.output_dir / output_filename
        if not output_pdf.suffix == ".pdf":
            output_pdf = output_pdf.with_suffix(".pdf")

        # Check cache
        content_hash = self.get_content_hash(markdown_content)
        cache_key = f"{output_filename}_{content_hash}"

        if cache_key in self.cache:
            logger.debug(f"Using cached PDF: {self.cache[cache_key]}")
            return Path(self.cache[cache_key])

        # Build Pandoc command
        command = [
            "pandoc",
            str(temp_md),
            "-o",
            str(output_pdf),
            "--pdf-engine=weasyprint",
            "--standalone",
            "--toc",
            "--number-sections",
        ]

        # Add CSS template if specified
        if template:
            css_template = self.get_css_template(template)
            if css_template:
                css_file = self.output_dir / f"{template}.css"
                css_file.write_text(css_template, encoding="utf-8")
                command.extend(["--css", str(css_file)])

        # Execute conversion
        try:
            logger.info(f"Executing PDF generation command")
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            logger.debug(f"PDF generation output: {result.stdout}")

            # Update cache
            cache_file = self.cache_dir / f"{cache_key}.cache"
            cache_file.write_text(str(output_pdf), encoding="utf-8")
            self.cache[cache_key] = str(output_pdf)

            logger.info(f"PDF successfully generated: {output_pdf}")
            logger.debug(f"PDF file size: {output_pdf.stat().st_size} bytes")

            return output_pdf

        except subprocess.CalledProcessError as e:
            logger.error(f"PDF generation failed with error: {e.stderr}")

            # Provide helpful error messages
            if "weasyprint" in e.stderr.lower():
                logger.error(
                    "WeasyPrint dependency issue. Install with: pip install weasyprint"
                )
            elif "pandoc" in e.stderr.lower():
                logger.error(
                    "Pandoc not found. Install from: https://pandoc.org/installing.html"
                )
            elif "command not found" in e.stderr.lower():
                logger.error(
                    "PDF generation tools not found. Please install dependencies."
                )

            raise RuntimeError(f"PDF generation failed: {e.stderr}")

        except Exception as e:
            logger.exception("Unexpected error during PDF generation")
            raise RuntimeError(f"Unexpected error during PDF generation: {str(e)}")

        finally:
            # Clean up temporary file
            if temp_md.exists():
                temp_md.unlink()
                logger.debug(f"Cleaned up temporary file: {temp_md}")

    def get_css_template(self, template_name: str) -> Optional[str]:
        """Get CSS template for PDF styling."""
        templates = {
            "default": """
                body { font-family: Georgia, serif; line-height: 1.5; }
                h1, h2, h3 { color: #2c3e50; }
                code { background-color: #f5f5f5; padding: 2px 4px; }
                pre { background-color: #f5f5f5; padding: 10px; }
                table { border-collapse: collapse; width: 100%; }
                th, td { border: 1px solid #ddd; padding: 8px; }
                blockquote { border-left: 4px solid #ddd; padding-left: 15px; }
                img { max-width: 100%; height: auto; }
                .abstract { font-style: italic; margin-bottom: 20px; }
                .references { font-size: 0.9em; }
            """,
            "academic": """
                body { font-family: 'Times New Roman', serif; }
                h1 { font-size: 24pt; color: #000; }
                h2 { font-size: 18pt; color: #333; }
                h3 { font-size: 14pt; color: #666; }
                code { font-family: 'Courier New', monospace; }
                pre { font-size: 10pt; line-height: 1.2; }
                .abstract { font-style: italic; margin-bottom: 20px; }
                .keywords { font-style: italic; color: #666; }
                .references { font-size: 0.9em; }
                .figure { text-align: center; margin: 20px 0; }
                .figure-caption { font-style: italic; font-size: 0.9em; }
            """,
        }
        return templates.get(template_name)


def convert_markdown_to_pdf(
    markdown_content: str, output_filename: str, template: str = "default"
) -> Path:
    """Convenience function for Markdown to PDF conversion."""
    converter = PDFConverter()
    return converter.convert_markdown(markdown_content, output_filename, template)
