import runpod
import os
import json
import base64
import tempfile
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Lazy loading of models
_model_manager = None

def get_model_manager():
    global _model_manager
    if _model_manager is None:
        # Import inside to delay heavy loading
        from src.models.lift_manager import LiftManager
        method = os.environ.get("LIFT_METHOD", "hf")
        _model_manager = LiftManager(method=method)
        logger.info(f"Initialized LiftManager with method={method}")
    return _model_manager

def handler(event):
    """
    RunPod Serverless Handler -- Classify-then-Extract Pipeline

    Step 1: Decode PDF
    Step 2: Classify document type (text-based, no GPU)
    Step 3: Select schema based on doc_type
    Step 4: Extract with lift using the type-specific schema
    Step 5: Assemble output with the type-aware assembler

    Input (event['input']):
    - pdf_base64: Base64 string of the PDF
    - pdf_url: URL to download the PDF (optional)
    """
    input_data = event.get("input", {})
    pdf_base64 = input_data.get("pdf_base64")
    pdf_url = input_data.get("pdf_url")

    if not pdf_base64 and not pdf_url:
        return {"error": "Missing pdf_base64 or pdf_url in input"}

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        if pdf_base64:
            tmp.write(base64.b64decode(pdf_base64))
        else:
            import urllib.request
            urllib.request.urlretrieve(pdf_url, tmp.name)
        pdf_path = tmp.name

    try:
        # Step 1: Classify
        from src.classify.classifier import classify_document
        doc_type, confidence = classify_document(pdf_path)
        logger.info(f"Classified as '{doc_type}' (confidence={confidence})")

        # Step 2: Select schema + assembler
        from src.merge.assembler import get_schema, get_assembler
        schema = get_schema(doc_type)
        assembler = get_assembler(doc_type)

        # Step 3: Extract with lift
        from src.layout.detector import LayoutDetector
        model_manager = get_model_manager()
        detector = LayoutDetector(model_manager, schema_path_or_dict=schema)
        lift_result = detector.extract(pdf_path)

        # Step 4: Assemble
        assembled = assembler.build(pdf_path, lift_result)

        # Step 5: Add doc_type metadata
        if isinstance(assembled, dict) and "result" in assembled:
            assembled["result"].setdefault("metadata", {})
            assembled["result"]["metadata"]["doc_type"] = doc_type
            assembled["result"]["metadata"]["classification_confidence"] = confidence
        assembled["doc_type"] = doc_type

        return assembled
    except Exception as e:
        logger.exception("Error during extraction")
        return {"error": str(e)}
    finally:
        if os.path.exists(pdf_path):
            os.unlink(pdf_path)

if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
