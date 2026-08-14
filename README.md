# lift-runpod — DataLabs Lift Invoice Extraction

Serverless deployment of **DataLabs [lift](https://huggingface.co/datalab-to/lift)** (9B vision-language model with schema-constrained decoding) for invoice → structured JSON extraction, packaged as a standalone repo with production sample outputs.

## Pipeline

Single-model classify-then-extract: PDF → classify document type → schema-constrained `lift` extraction → type-aware assembler → business-level JSON (seller/buyer/line items/GST/totals).

```
PDF Invoice
   ├─► classify_document()           text-based, no GPU
   ├─► get_schema(doc_type)          gst_invoice / credit_note / purchase_order
   ├─► LayoutDetector.extract()      datalab-to/lift (vLLM or HF, schema-constrained)
   └─► assembler.build()             structured JSON output
```

## Repo Layout

| Path | Purpose |
|---|---|
| `RunPod Deployment Setup/` | RunPod Serverless handler, Dockerfile, deps, manual deployment guide |
| `docker/` | SageMaker/vLLM serve assets (`serve.py`, `start_vllm.sh`, Dockerfile) |
| `src/models/lift_manager.py` | `LiftManager` wrapper (CUDA guard, lazy init, vLLM/HF backends) |
| `src/classify|layout|merge|ocr/` | Classifier, schema-constrained detector, assembler, table extractor |
| `schemas/` | GST invoice / credit note / purchase order schemas |
| `skills/` | Extraction skills (prompt/schema context) |
| `Lift Output/` | 26 sample extraction JSONs from production runs |
| `notebooks/` | Lift pipeline notebook |
| `lift-invoice-pipeline.md` | Full pipeline architecture doc |
| `test_lift_runpod.py` | Test client for the RunPod endpoint |

## RunPod Deployment

Follow `RunPod Deployment Setup/MANUAL_DEPLOYMENT.md`. Build context is the repo root:

```powershell
docker build -t ghcr.io/tusharfint/lift-runpod:v1 -f "RunPod Deployment Setup/Dockerfile" .
docker push ghcr.io/tusharfint/lift-runpod:v1
```

Key Dockerfile facts: `python:3.12-slim` base (lift-pdf requires ≥3.12), CUDA 126 torch wheel force-installed, Triton compiler for GPU-kernel JIT, `HF_HOME=/workspace/hf_cache` for an attachable network volume (model is ~18GB).

## Local / SageMaker

- `docker/` provides a `vllm/vllm-openai` based image serving `datalab-to/lift` via OpenAI-compatible API plus a SageMaker async-inference handler (`serve.py`).
- `LiftManager(method="vllm")` points at `VLLM_API_BASE` (default `http://localhost:8000/v1`); `method="hf"` runs Transformers directly.

## Sample Output

`Lift Output/lift_batch_summary.json` shows a completed extraction, e.g.:

```json
{
  "file": "16012026_GNV_7677.pdf",
  "status": "COMPLETED",
  "exec_s": 35.776,
  "summary": {
    "seller_name": "GNV COMMODITIES PRIVATE LIMITED",
    "seller_gstin": "09AAFCG3865K1Z5",
    "buyer_name": "LASKA PETCARE SERVICES PRIVATE LIMITED",
    "invoice_number": "N25263584",
    "invoice_date": "07/01/2026",
    "grand_total": 8469,
    "igst": [{"amount": 1291.92, "rate": 18}]
  }
}
```

## Requirements

- Python ≥ 3.12, NVIDIA GPU ≥ 24 GB VRAM (L4/A10), `lift-pdf[hf]>=0.1.1`
- Commercial license required for production self-hosting (OpenRAIL-M)
