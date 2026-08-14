# Invoice OCR Pipeline — Lift-Only (DataLab 9B Schema-Constrained Extraction)

## 1. OVERVIEW

### Goal
Convert PDF invoice → Structured JSON with **business-level fields** using a single model — DataLab's **lift** (9B vision model with schema-constrained decoding). Pass a JSON schema defining invoice fields (seller, buyer, line items, GST, totals) and get guaranteed-valid JSON output.

### Key Difference from PaddleOCRVL Hybrid Pipeline
- **Single model** (not 3-stage hybrid)
- **Field-level extraction** — outputs values like `seller_name`, `total_amount` — NOT pixel bounding boxes
- **No per-line OCR, no cell-level table structure** — lift semantically understands the document and extracts fields directly
- **GPU-limited parallelization** — multi-page PDFs processed in single pass (no per-page splitting)

### Constraints
- **GPU only** — lift is a 9B vision model, requires ≥16 GB VRAM (≥24 GB recommended)
- **vLLM or HuggingFace Transformers** — not PaddlePaddle
- **Self-hosted** — DataLab's open weights can run on your infra (privacy guaranteed)
- **Commercial license required** for production self-hosting (OpenRAIL-M)
- **Document type:** Invoices (standard rectangular tables, clear grid lines, Indian GST format)

## 2. ARCHITECTURE — Single Model

```
PDF Invoice (N pages)
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│  lift_vllm Server (Docker + vLLM)                           │
│                                                               │
│  Model: datalab-to/lift                                       │
│  Params: 9B (BF16)                                            │
│  Backend: vLLM with schema-constrained decoding               │
│                                                               │
│  What it does in one pass:                                    │
│  1. Renders all PDF pages to images                          │
│  2. Interprets document visually (layout, text, tables)      │
│  3. Generates JSON matching your schema via constrained       │
│     decoding (valid JSON guaranteed at token level)          │
│                                                               │
│  API: OpenAI-compatible endpoint                              │
│  Endpoint: POST /v1/chat/completions                          │
├──────────────────────────────────────────────────────────────┤
│  Client: lift-extract CLI or Python SDK                       │
│                                                               │
│  lift_extract input.pdf ./output --schema schema.json         │
│  # or:                                                        │
│  from lift import extract                                     │
│  result = extract("invoice.pdf", schema_dict)                 │
└──────────────────────────────────────────────────────────────┘
    │
    ▼ Output: Structured JSON
    {
      "invoice_number": "INV-001",
      "seller": {"name": "...", "gstin": "..."},
      "buyer": {"name": "...", "gstin": "..."},
      "line_items": [{"description": "...", "amount": ...}],
      "tax_summary": {"cgst": [...], "sgst": [...]},
      "totals": {"grand_total": ...}
    }
```

## 3. SYSTEM REQUIREMENTS

### Hardware

| GPU | VRAM | Precision | Max Concurrent | Sustained Docs/min | GCP Instance | GCP Spot/hr |
|-----|------|-----------|---------------|-------------------|--------------|-------------|
| **L4 24GB** | 22 GB usable | **BF16** | **2** | **~6 / min** | **`g2-standard-8`** | **~$0.33** |
| A10 24GB | 22 GB usable | BF16 | 2-3 | ~8 / min | `n1-standard-8` + A10 | ~$0.45 |
| A100 40GB | 39 GB usable | BF16 | 4-6 | ~15 / min | `a2-highgpu-1g` | ~$0.92 |
| A100 80GB | 79 GB usable | BF16 | 8-12 | ~25 / min | `a2-highgpu-2g` | ~$1.84 |
| H100 80GB | 79 GB usable | BF16 | 12-16 | ~35 / min | `a3-highgpu-8g` | ~$3.50 |
| RTX 4090 24GB | 22 GB usable | BF16 | 2 | ~6 / min | N/A (on-prem) | N/A |
| T4 16GB | 14 GB usable | INT4 (spec.) | 1 | ~2-3 / min | `n1-standard-4` + T4 | ~$0.20 |

**VRAM breakdown (BF16, 9B params):**
| Component | Size |
|-----------|------|
| Model weights (9B × 2 bytes) | ~18 GB |
| KV cache (max_output_tokens=12384) | ~4-6 GB |
| Activation memory + overhead | ~2-4 GB |
| **Total (BF16)** | **~24-28 GB** |
| **Total (INT4 quant, speculative)** | **~10-14 GB** |

**Minimum viable GPU:**
- **BF16:** L4 24GB (GCP `g2-standard-8`) — recommended
- **INT4:** T4 16GB (untested by DataLab, speculative)

### Software

| Package | Version | Required For |
|---------|---------|-------------|
| Python | 3.10 – 3.12 | Runtime |
| lift-pdf | latest (pip) | `lift_vllm`, `lift_extract`, Python SDK |
| vLLM | 0.8+ (auto-installed) | Recommended inference engine |
| torch | 2.5+ (auto with [hf] extra) | HF backend fallback |

### Install

```bash
# Recommended: vLLM backend
pip install lift-pdf

# With HuggingFace backend
pip install lift-pdf[hf]

# Flash Attention recommended for HF backend
pip install flash-attn
```

### Supported GPUs (lift_vllm auto-tune)

`lift_vllm --gpu <type>` accepts: `h100`, `a100-80`, `a100`, `a100-40`, `l40s`, `a10`, `l4`, `4090`, `3090`, `t4`

The `--gpu` flag automatically scales batch size, max model length, and KV cache size to your GPU's VRAM.

## 4. INPUT PARAMETERS

### CLI

| Parameter | Type | Default | Required | Description |
|-----------|------|---------|----------|-------------|
| `--schema` | string | — | ✅ | Path to .json schema file, inline JSON, or saved schema name |
| `--method` | `vllm` / `hf` | `vllm` | ❌ | Inference engine |
| `--page-range` | string | all | ❌ | e.g. `"0-5,7,9-12"` (PDFs only) |
| `--max-output-tokens` | int | 12384 | ❌ | Max tokens for generated JSON |

### Python

```python
from lift import extract

result = extract(
    "document.pdf",
    schema_dict_or_path,        # dict, .json path, string, or library name
    page_range="0-5",            # optional
    model=inference_manager,     # optional pre-loaded model
)
# result.extraction  → dict matching schema
# result.metadata    → page count, token count, error info
```

### Schema (Indian GST Invoice)

```json
{
  "type": "object",
  "properties": {
    "invoice_number": {"type": "string", "description": "Invoice number or ID"},
    "invoice_date":   {"type": "string", "description": "Invoice date (DD/MM/YYYY)"},
    "place_of_supply": {"type": "string", "description": "Place of supply / state name"},
    "seller": {
      "type": "object",
      "properties": {
        "name":    {"type": "string", "description": "Seller company name"},
        "gstin":   {"type": "string", "description": "Seller's 15-char GSTIN"},
        "address": {"type": "string", "description": "Seller's registered address"}
      }
    },
    "buyer": {
      "type": "object",
      "properties": {
        "name":      {"type": "string", "description": "Buyer company name"},
        "gstin":     {"type": "string", "description": "Buyer's 15-char GSTIN"},
        "address":   {"type": "string", "description": "Buyer's shipping address"},
        "state_code": {"type": "string", "description": "Buyer's state code (e.g. 27)"}
      }
    },
    "line_items": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "sr_no":         {"type": "integer", "description": "Line item serial number"},
          "description":   {"type": "string",  "description": "Item description"},
          "hsn_code":      {"type": "string",  "description": "HSN/SAC code"},
          "quantity":      {"type": "number",  "description": "Quantity"},
          "unit":          {"type": "string",  "description": "Unit (NOS, KG, etc.)"},
          "rate":          {"type": "number",  "description": "Rate per unit (INR)"},
          "discount":      {"type": "number",  "description": "Discount amount"},
          "taxable_value": {"type": "number",  "description": "Taxable value"}
        }
      }
    },
    "tax_summary": {
      "type": "object",
      "properties": {
        "total_taxable_value": {"type": "number", "description": "Sum of taxable values"},
        "cgst": {
          "type": "array",
          "items": {
            "type": "object",
            "properties": {
              "rate":   {"type": "number", "description": "CGST rate %"},
              "amount": {"type": "number", "description": "CGST amount (INR)"}
            }
          }
        },
        "sgst": {
          "type": "array",
          "items": {
            "type": "object",
            "properties": {
              "rate":   {"type": "number", "description": "SGST rate %"},
              "amount": {"type": "number", "description": "SGST amount (INR)"}
            }
          }
        },
        "igst": {
          "type": "array",
          "items": {
            "type": "object",
            "properties": {
              "rate":   {"type": "number", "description": "IGST rate %"},
              "amount": {"type": "number", "description": "IGST amount (INR)"}
            }
          }
        }
      }
    },
    "totals": {
      "type": "object",
      "properties": {
        "total_before_tax": {"type": "number", "description": "Total before tax"},
        "total_tax_amount": {"type": "number", "description": "Total tax (CGST+SGST+IGST)"},
        "round_off":        {"type": "number", "description": "Round-off adjustment"},
        "grand_total":      {"type": "number", "description": "Final invoice amount"}
      }
    },
    "amount_in_words": {"type": "string", "description": "Total in words"},
    "bank_details": {
      "type": "object",
      "properties": {
        "bank_name":      {"type": "string", "description": "Bank name"},
        "account_number": {"type": "string", "description": "Account number"},
        "ifsc_code":      {"type": "string", "description": "IFSC code"},
        "branch":         {"type": "string", "description": "Branch name"}
      }
    }
  },
  "required": ["invoice_number", "invoice_date", "seller", "buyer", "line_items", "totals"]
}
```

**Schema rules:** Use simple types (`string`, `number`, `integer`, `boolean`, arrays/objects of those). Avoid `enum`, `anyOf`/`oneOf`, `$ref`, `additionalProperties` — they break the constrained decoder. Write `description` for non-obvious fields. Mark fields `required` only when they must appear; absent fields return `null`.

## 5. OUTPUT SCHEMA

```json
{
  "invoice_number": "INV-2024-001",
  "invoice_date": "14/04/2024",
  "place_of_supply": "Karnataka",
  "seller": {
    "name": "Mars International Pvt Ltd",
    "gstin": "27AAACM1234A1Z5",
    "address": "123 Industrial Estate, Andheri East, Mumbai - 400001"
  },
  "buyer": {
    "name": "Laska Petcare LLP",
    "gstin": "29AACCL5678B1Z6",
    "address": "456 Tech Park, Whitefield, Bengaluru - 560066",
    "state_code": "29"
  },
  "line_items": [
    {
      "sr_no": 1,
      "description": "Premium Pet Food Chicken Flavour 10kg",
      "hsn_code": "23091000",
      "quantity": 50,
      "unit": "NOS",
      "rate": 850.00,
      "discount": 0,
      "taxable_value": 42500.00
    }
  ],
  "tax_summary": {
    "total_taxable_value": 250000.00,
    "cgst": [{"rate": 9, "amount": 11250.00}],
    "sgst": [{"rate": 9, "amount": 11250.00}],
    "igst": []
  },
  "totals": {
    "total_before_tax": 250000.00,
    "total_tax_amount": 22500.00,
    "round_off": 0.00,
    "grand_total": 272500.00
  },
  "amount_in_words": "Rupees Two Lakh Seventy Two Thousand Five Hundred Only",
  "bank_details": {
    "bank_name": "HDFC Bank Ltd",
    "account_number": "12345678901234",
    "ifsc_code": "HDFC0001234",
    "branch": "Andheri East, Mumbai"
  }
}
```

### What Lift Outputs vs PaddleOCRVL

| Field | Lift | PaddleOCRVL Hybrid |
|-------|------|-------------------|
| `invoice_number` | ✅ `"INV-001"` | ❌ Requires parsing markdown |
| `seller.gstin` | ✅ `"27AAACM1234A1Z5"` | ❌ Requires regex post-processing |
| `line_items[].rate` | ✅ `850.00` | ❌ Requires table parsing logic |
| `tax_summary.cgst[].amount` | ✅ `11250.00` | ❌ Requires tax line detection |
| `block_bbox` | ❌ Not available | ✅ Polygon coordinates |
| `line_level_ocr[].text` | ❌ Not available | ✅ Per-line text + confidence |
| `table_structure.cells[].cell_bbox` | ❌ Not available | ✅ Per-cell pixel coordinates |

## 6. ACCURACY

### Benchmarks (DataLab 225-doc extraction benchmark)

| Model | Size | Field Accuracy | Full-Doc Accuracy | Median Latency |
|-------|------|---------------|------------------|---------------|
| **Datalab API** (hosted, improved) | — | **95.9%** | **44.4%** | **30.8s** |
| Gemini Flash 3.5 | — | 91.3% | 40.0% | 28.1s |
| **lift (open weights)** | **9B** | **90.2%** | **20.9%** | **9.5s** |
| Azure Content Understanding | — | 83.4% | 22.2% | 73.7s |
| NuExtract3 | 4B | 81.5% | 8.4% | 8.3s |
| Qwen3.5-9B | 9B | 76.3% | 24.0% | 16.8s |

### Interpretation

- **Field accuracy (90.2%):** ~27 of 30 fields correct per invoice. Errors typically on null fields, cross-page values, near-miss distractors.
- **Full-doc accuracy (20.9%):** 1 in 5 documents perfect across all fields. Mitigate with post-extraction validation rules (GSTIN format check, total = sum check).
- **Not directly comparable to PaddleOCRVL's 96.33% OmniDocBench** — lift measures business field correctness (semantic), PaddleOCRVL measures character edit distance (text-level).

## 7. LATENCY

| GPU | Batch Size | Median Latency | P95 | Notes |
|-----|-----------|---------------|-----|-------|
| **L4 24GB** | 1 | **~9-12s** | ~15s | Recommended baseline |
| L4 24GB | 2 | ~18-22s | ~28s | 2 concurrent, queued |
| A100 40GB | 4 | ~10-14s | ~18s | Higher throughput |
| H100 80GB | 8 | ~8-12s | ~16s | Max throughput |
| T4 16GB (INT4) | 1 | ~15-20s | ~25s | Budget, untested |

**Why ~10s:** PDF rendering (~0.5-1s) + VLM prefill (~3-5s) + schema-constrained generation (~4-6s) + post-processing (~0.1s).

### vs PaddleOCRVL

| Pipeline | 1-page | 3-page | 10-page |
|----------|--------|--------|---------|
| **lift** | ~6-8s | ~9-12s | ~15-20s |
| **PaddleOCRVL** (sequential) | ~3-5s | ~9-15s | ~30-50s |
| **PaddleOCRVL** (parallel, 3 workers) | ~3-5s | **~5-8s** | ~15-20s |

## 8. PARALLEL PROCESSING

### Per-Page (Within One PDF) — NOT Possible

lift reads the **entire multi-page PDF in a single pass** by design:
- Cross-page field values (line item spanning pages 1→2)
- Document-level context (total on last page references earlier items)

**You cannot per-page parallelize.** This is a fundamental architectural difference from PaddleOCRVL.

### Per-Invoice (Multiple PDFs) — SUPPORTED via vLLM Batching

| GPU | Max Concurrent | Docs/min | Invoices/hr (3-page) |
|-----|---------------|----------|---------------------|
| L4 24GB | 2 | ~6 | ~360 |
| A100 40GB | 6 | ~15 | ~900 |
| H100 80GB | 16 | ~35 | ~2,100 |

### Multi-GPU: Run `lift_vllm` on each GPU behind a load balancer

## 9. DEPLOYMENT

### Step 1: Start lift_vllm Server

```bash
# Auto-tunes batch size / KV cache to your GPU
lift_vllm --gpu l4   # or: h100, a100-80, a10, 4090, 3090, t4
# → Launches Docker with vLLM serving datalab-to/lift
# → OpenAI-compatible API at http://localhost:8000
```

### Step 2: Extract via CLI

```bash
lift_extract "invoice.pdf" ./output --schema gst_invoice_schema.json
lift_extract ./invoices/ ./output --schema schema.json
lift_extract invoice.pdf ./output --schema '{"type":"object","properties":{"inv_no":{"type":"string"}}}'
```

### Step 3: Extract via Python

```python
from lift import extract
from lift.model import InferenceManager

# Using pre-started vLLM server
model = InferenceManager(method="vllm")
result = extract("invoice.pdf", "gst_invoice_schema.json", model=model)
if result.extraction is not None:
    data = result.extraction       # dict matching schema
    json.dump(data, open("output.json", "w"), indent=2)

# Using HF backend (loads model in-process, ~20-25 GB VRAM)
model = InferenceManager(method="hf")
result = extract("invoice.pdf", schema_dict, model=model)

# Remote vLLM server
import os
os.environ["VLLM_API_BASE"] = "http://your-server:8000/v1"
model = InferenceManager(method="vllm")
result = extract("invoice.pdf", schema_path, model=model)
```

### Step 4: Production API (FastAPI)

```python
from fastapi import FastAPI, UploadFile, File
from lift import extract
from lift.model import InferenceManager
import tempfile, json, os

app = FastAPI(title="Invoice Extraction API (lift)")
model = InferenceManager(method="vllm")

@app.post("/extract")
async def extract_invoice(file: UploadFile = File(...),
                           schema_path: str = "gst_invoice_schema.json"):
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        result = extract(tmp_path, schema_path, model=model)
        return JSONResponse(content=result.extraction)
    finally:
        os.unlink(tmp_path)

@app.get("/health")
def health():
    return {"status": "ok"}
```

```dockerfile
FROM pytorch/pytorch:2.5.0-cuda12.4-cudnn9-runtime
RUN pip install lift-pdf fastapi uvicorn python-multipart
WORKDIR /app
COPY server.py .
COPY gst_invoice_schema.json .
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
```

### GCP Setup

```bash
gcloud compute instances create lift-test \
    --machine-type=g2-standard-8 --zone=us-central1-a \
    --accelerator=count=1,type=nvidia-l4 \
    --boot-disk-type=pd-ssd --boot-disk-size=100GB \
    --image-family=ubuntu-2204-lts --image-project=ubuntu-os-cloud --preemptible

# SSH in:
sudo apt update && sudo apt install -y nvidia-driver-535 cuda-toolkit-12-4 python3.11 python3.11-venv
python3.11 -m venv ~/lift-env && source ~/lift-env/bin/activate
pip install lift-pdf
lift_vllm --gpu l4  # downloads ~18 GB model (~5 min first run)
lift_extract "invoice.pdf" ./output --schema schema.json
```

## 10. TRADE-OFFS: LIFT-ONLY vs PADDLEOCVRL HYBRID

| Criterion | Lift-Only | PaddleOCRVL Hybrid |
|-----------|-----------|-------------------|
| **Architecture** | Single 9B VLM | 3-stage: DocLayoutV3 + OCRv6 + merge |
| **Output** | Business field values | Pixel coordinates + layout |
| **Field accuracy** | ✅ 90.2% direct | ❌ Requires custom post-processing |
| **Pixel bboxes** | ❌ Not available | ✅ Polygon + per-line + per-cell |
| **Schema flexibility** | ✅ Any JSON schema | ❌ Fixed `parsing_res_list` |
| **Multi-page fields** | ✅ Single pass, cross-page | ❌ Needs restructure_pages() |
| **Per-page parallel** | ❌ Not possible | ✅ ThreadPoolExecutor |
| **Framework** | HF Transformers / vLLM | PaddlePaddle |
| **License** | ⚠️ OpenRAIL-M (paid prod) | ✅ Apache 2.0 |
| **VRAM** | ~24 GB (BF16) / ~12 GB (INT4) | ~10-14 GB |
| **Maturity** | New (June 2026, 73 stars) | Mature (PaddleOCR ecosystem) |
| **Privacy** | ✅ Self-hosted, no external calls | ✅ Self-hosted |

### When to Choose Lift-Only
- Need **field-level structured data** (invoice #, seller, line items, totals)
- **No pixel coordinates** required
- GPU with ≥24 GB VRAM available
- Accept OpenRAIL-M commercial license for production
- Single-model simplicity preferred over multi-stage

### When to Choose PaddleOCRVL Hybrid
- **Pixel bboxes required** (audit, visual validation, document reconstruction)
- Need per-line OCR confidence + cell-level table structure
- Apache 2.0 license required
- Have 10-14 GB VRAM (more GPUs support this)
- Per-page parallel processing important for multi-page invoices

### When to Use Both
```
PDF → lift (field values) + PaddleOCRVL (pixel bboxes) → Merge → Rich JSON
```

## 11. LICENSE

| Component | License | Restriction |
|-----------|---------|-------------|
| **Code** (`lift-pdf`) | Apache 2.0 | None |
| **Model weights** (`datalab-to/lift`) | OpenRAIL-M | Free for research, personal use, startups ≤$5M. Cannot compete with DataLab API |
| **Commercial self-hosting** | Paid license | Contact DataLab sales |

## 12. VERSION HISTORY

| Date | Approach | Status |
|------|----------|--------|
| **v1** | **Lift-only (DataLab 9B schema-constrained extraction)** | Superseded by v2 — see Section 13 |
| **v2** | **Lift-only implementation (semantic JSON output, vLLM backend, SageMaker L4)** | **CURRENT — see [`PLAN.md`](./PLAN.md) for full file-by-file plan** |

## 13. IMPLEMENTATION PLAN (v2 — 2026-06-22)

See [`PLAN.md`](./PLAN.md) for the full file-by-file build plan.

### Decisions Locked
- **Output**: Semantic-only JSON (no polygon coordinates — Lift cannot produce them)
- **Backend**: vLLM server via `lift_vllm --gpu l4`
- **Target**: NVIDIA L4 24GB (AWS SageMaker `ml.g6`, GCP `g2-standard-8`)
- **Stages A+B+C**: Single Lift pass + Python post-processing into `layout_blocks` shape

### Deliverables Status
| Deliverable | Status | Path |
|---|---|---|
| CLI script | BUILDING | `run_pipeline.py` |
| Jupyter notebook | PLANNED | `notebooks/invoice_ocr_lift_pipeline.ipynb` |
| SageMaker Docker | PLANNED | `docker/Dockerfile` + `docker/serve.py` |
| Source code (layout→ocr→merge) | PLANNED | `src/{layout,ocr,merge}/` |

### Schema Reconciliation
The problem statement's schema expects polygon bboxes and cell geometry. Lift cannot
produce these. We output semantic-only JSON: `layout_blocks[].fields` contains field
values (seller_gstin, grand_total, etc.) and `layout_blocks[].rows` contains line
items as typed dicts. All coordinate-style fields are omitted.

### Concurrency Note
Lift processes the entire multi-page PDF in a single pass (cross-page values handled
natively). Per-page parallelization is NOT possible. We parallelize **per-invoice**
via vLLM batching + ThreadPoolExecutor against the OpenAI-compatible endpoint.

## 13. IMPLEMENTATION PLAN (v2 — 2026-06-22)

See [`PLAN.md`](./PLAN.md) for the full file-by-file build plan.

### Decisions Locked
- **Output**: Semantic-only JSON (no polygon coordinates — Lift cannot produce them)
- **Backend**: vLLM server via `lift_vllm --gpu l4`
- **Target**: NVIDIA L4 24GB (AWS SageMaker `ml.g6`, GCP `g2-standard-8`)
- **Stages A+B+C**: Single Lift pass + Python post-processing into `layout_blocks` shape

### Deliverables Status
| Deliverable | Status | Path |
|---|---|---|
| CLI script | BUILDING | `run_pipeline.py` |
| Jupyter notebook | PLANNED | `notebooks/invoice_ocr_lift_pipeline.ipynb` |
| SageMaker Docker | PLANNED | `docker/Dockerfile` + `docker/serve.py` |
| Source code (layout→ocr→merge) | PLANNED | `src/{layout,ocr,merge}/` |

### Schema Reconciliation
The problem statement's schema expects polygon bboxes and cell geometry. Lift cannot
produce these. We output semantic-only JSON: `layout_blocks[].fields` contains field
values (seller_gstin, grand_total, etc.) and `layout_blocks[].rows` contains line
items as typed dicts. All coordinate-style fields are omitted.

### Concurrency Note
Lift processes the entire multi-page PDF in a single pass (cross-page values handled
natively). Per-page parallelization is NOT possible. We parallelize **per-invoice**
via vLLM batching + ThreadPoolExecutor against the OpenAI-compatible endpoint.
