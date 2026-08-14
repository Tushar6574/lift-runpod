# Manual Deployment Guide for RunPod Serverless

This guide provides the exact steps and commands to build and deploy the **lift** model pipeline to RunPod Serverless manually from your local machine.

## Prerequisites
1.  **Docker Desktop**: Installed and running.
2.  **GitHub Account**: For using GitHub Container Registry (GHCR).
3.  **A RunPod account** with billing added (for GPU serverless workers).

## 1. Login to GitHub Container Registry (GHCR)
You need to authenticate Docker with GitHub to push your images.
1.  Generate a **Personal Access Token (classic)** with `write:packages` scope at [GitHub Settings](https://github.com/settings/tokens).
2.  Run the following in your terminal (replace `<TOKEN>` and `<USERNAME>`):
    ```powershell
    echo "<TOKEN>" | docker login ghcr.io -u <USERNAME> --password-stdin
    ```

## 2. Build the Docker Image
Run this command from the **root directory** of the pipeline (`C:\Users\tusha\SLM\invoice-ocr-pipeline`):

```powershell
docker build -t ghcr.io/tusharfint/lift-runpod:v1 -f "RunPod Deployment Setup/Dockerfile" .
```

### Important:
-   **The dot `.` at the end is mandatory.** It tells Docker to use the current folder as the "context" so it can find the `src` and `schemas` directories.
-   The `-f` flag points to the Dockerfile inside the setup folder.
-   **Build context must be `invoice-ocr-pipeline/`** (the parent of `src/` and `schemas/`). Do not build from inside the `RunPod Deployment Setup/` folder.
-   **Python 3.12 is required** by `lift-pdf`. The Dockerfile uses a `python:3.12-slim` base (the official `pytorch/pytorch:*-runtime` images only ship Python 3.11) and installs PyTorch's CUDA 12.4 wheel explicitly. A build-time assertion fails fast if the Python version is wrong.

## 3. Push the Image
Once the build is finished, push it to GitHub:

```powershell
docker push ghcr.io/tusharfint/lift-runpod:v1
```

If the package is new, make it **public** on GitHub (package settings) so RunPod can pull without registry credentials.

## 4. Create a Network Volume (do this before the endpoint)
The `lift` model is ~18 GB. Without a volume, **every cold start re-downloads it** (~8-12 min each, billed). A network volume caches it so subsequent cold starts take ~1-2 min.

1.  Go to RunPod → **Volumes** → **New Network Volume** → 50 GB.
2.  Remember the volume; you will attach it in the next step.

## 5. Deploy on RunPod
1.  Go to [RunPod Serverless Endpoints](https://www.runpod.io/console/serverless).
2.  Click **New Endpoint**.
3.  **Image Name**: `ghcr.io/tusharfint/lift-runpod:v1`
4.  **GPU Type**: Select **NVIDIA L4** (24GB VRAM) or better (A10 / 4090 / A100). Avoid T4 — BF16 at 16 GB is marginal for the 9B model.
5.  **Workers**: Active workers `0`, Max workers `1` (scale-to-zero for testing).
6.  **Network Volume**: Attach the volume from step 4, mounted at **`/workspace`**.
7.  **Environment Variables** (most are pre-set in the Dockerfile; confirm/override here):
    -   `LIFT_METHOD`: `hf`
    -   `LIFT_SCHEMA_PATH`: `/app/schemas/gst_invoice_schema.json`
    -   `TORCH_DEVICE`: `cuda:0`
    -   `HF_HOME`: `/workspace/hf_cache`  ← points the HuggingFace cache at the volume
8.  **Container Registry**: If your GHCR package is private, add your GitHub credentials (Username + PAT) in RunPod's Registry settings.
9.  **Create**: Click the create button.

### Why the volume + `HF_HOME` matters
The Dockerfile sets `HF_HOME=/workspace/hf_cache`. When a volume is mounted at `/workspace`, the 18 GB of model weights are downloaded once and persist across cold starts. Without the volume, the weights live in ephemeral container storage and are lost when the worker scales down.

## 6. Get your API credentials
From the endpoint page:
-   **Endpoint ID** — shown at the top of the endpoint (a UUID).
-   **API Key** — Settings → API Keys → create one (`rpa_...`).

## 7. Test with a sample PDF
A ready-to-run client is included at `invoice-ocr-pipeline/test_lift_runpod.py`.

### Option A — Python client (recommended)
```powershell
pip install requests
$env:RUNPOD_ENDPOINT_ID = "<your-endpoint-id>"
$env:RUNPOD_API_KEY     = "<your-api-key>"
python test_lift_runpod.py --pdf "C:\Users\tusha\SLM\12012026 MARS 7661.pdf"
```
The script base64-encodes the PDF, submits the job, polls until completion, prints a
summary of the extracted fields, and writes the full JSON to `output/lift_result.json`.

For large PDFs (>~10 MB, the RunPod `/run` payload limit), upload to RunPod Storage / S3
and pass the link instead:
```powershell
python test_lift_runpod.py --pdf-url https://your-storage.example.com/invoice.pdf
```

### Option B — RunPod Web UI
On the endpoint page, use the **Run** input:
```json
{
  "input": {
    "pdf_base64": "<paste base64 of the PDF here>"
  }
}
```
Generate the base64 in PowerShell:
```powershell
[Convert]::ToBase64String([IO.File]::ReadAllBytes("C:\Users\tusha\SLM\12012026 MARS 7661.pdf")) | Set-Content -NoNewline mars_b64.txt
```

## 8. Read the results
The endpoint returns the assembled invoice JSON, e.g.:
```json
{
  "metadata": { "filename": "...pdf", "page_count": 3 },
  "pipeline": "lift-vllm-v1",
  "top_level_fields": { "invoice_number": "...", "invoice_date": "..." },
  "layout_blocks": [
    { "type": "header", "label": "seller_details", "fields": { "seller_gstin": "27AAACM1234A1Z5" } },
    { "type": "header", "label": "buyer_details",  "fields": { ... } },
    { "type": "table",  "label": "line_items", "rows": [ { "sr_no": 1, "description": "...", "taxable_value": 42500.0 } ] },
    { "type": "footer", "label": "totals", "fields": { "grand_total": 272500.0 } }
  ]
}
```
Cross-check seller/buyer GSTIN (15-char), line items, tax breakdown, and grand total
against the PDF. Expected field accuracy is ~90% (lift benchmark).

## 9. Troubleshooting
| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: src.models.lift_manager` | Built from wrong context | Rebuild from `invoice-ocr-pipeline/` root, not the Setup folder |
| `assert sys.version_info >= (3, 12)` build failure | Base image not Python 3.12 | Keep the `python:3.12-slim` base (don't swap to a pytorch image — those ship 3.11) |
| OOM / CUDA error on load | GPU < 24 GB | Use L4 / A10 / 4090; avoid T4 |
| 8-12 min first response | Model downloading (18 GB) | Attach network volume w/ `HF_HOME=/workspace/hf_cache` (step 4-5) |
| Payload too large | PDF base64 > ~10 MB | Use `--pdf-url` (upload to storage/S3 first) |
| Image pull denied | Private GHCR | Set package public, or add GHCR creds in RunPod Registry settings |

## 10. Troubleshooting the Dockerfile
If you are editing the `Dockerfile` manually, ensure the `COPY` commands look like this:
```dockerfile
COPY "RunPod Deployment Setup/requirements_runpod.txt" .
COPY src ./src
COPY schemas ./schemas
COPY "RunPod Deployment Setup/handler.py" .
```
