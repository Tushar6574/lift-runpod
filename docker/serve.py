"""SageMaker Async Inference handler for Lift-based Invoice OCR."""

import json
import logging
import os
import tempfile
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_model_manager = None

def model_fn(model_dir):
    global _model_manager
    sys.path.insert(0, "/app")
    from src.models.lift_manager import LiftManager
    _model_manager = LiftManager(method="vllm")
    return _model_manager

def predict_fn(input_data, model):
    pdf_bytes = input_data.get("pdf_bytes")
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        pdf_path = tmp.name

    try:
        from src.classify.classifier import classify_document
        from src.merge.assembler import get_schema, get_assembler
        from src.layout.detector import LayoutDetector

        doc_type, confidence = classify_document(pdf_path)
        logger.info(f"Classified as '{doc_type}' (confidence={confidence})")

        schema = get_schema(doc_type)
        assembler = get_assembler(doc_type)

        detector = LayoutDetector(model, schema_path_or_dict=schema)
        lift_result = detector.extract(pdf_path)

        assembled = assembler.build(pdf_path, lift_result)
        if isinstance(assembled, dict) and "result" in assembled:
            assembled["result"].setdefault("metadata", {})
            assembled["result"]["metadata"]["doc_type"] = doc_type
        assembled["doc_type"] = doc_type
        return assembled
    finally:
        os.unlink(pdf_path)
