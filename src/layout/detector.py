"""Stage A — Document Layout Analysis + Semantic Understanding via Lift."""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class LayoutDetector:
    """Runs Lift extraction on a PDF/image file."""

    def __init__(self, manager, schema_path_or_dict=None):
        self.manager = manager
        self.schema = schema_path_or_dict

    def set_schema(self, schema_path_or_dict):
        self.schema = schema_path_or_dict

    def extract(self, pdf_path, page_range=None, max_output_tokens=12384):
        pdf_path = str(pdf_path)
        if not Path(pdf_path).suffix.lower().endswith(".pdf"):
            raise ValueError(f"Lift expects a PDF or image file. Got: {pdf_path}")

        if self.schema is None:
            raise ValueError("No schema set. Call set_schema() first.")

        logger.info(f"[Stage A] Running Lift extraction on {pdf_path}")
        result = self.manager.extract(
            pdf_path,
            self.schema,
            page_range=page_range,
            max_output_tokens=max_output_tokens,
        )
        return result
