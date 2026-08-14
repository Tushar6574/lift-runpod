"""Test client for the lift RunPod Serverless endpoint.

Submit a PDF, poll for completion, and print/save the extracted invoice JSON.

Examples:
    python test_lift_runpod.py
    python test_lift_runpod.py --pdf "C:\\Users\\tusha\\SLM\\image (1).pdf"
    python test_lift_runpod.py --pdf-url https://example.com/invoice.pdf

Requires: pip install requests
Configure: set RUNPOD_ENDPOINT_ID and RUNPOD_API_KEY env vars (or pass as flags).
"""
import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

import requests

DEFAULT_PDF = r"C:\Users\tusha\SLM\image (1).pdf"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
POLL_INTERVAL = 5
POLL_TIMEOUT = 1500


def submit_job(base_url, headers, payload):
    resp = requests.post(
        f"{base_url}/run", headers=headers, json={"input": payload}, timeout=60
    )
    resp.raise_for_status()
    data = resp.json()
    if "id" not in data:
        raise RuntimeError(f"No job id returned: {data}")
    return data["id"]


def poll_job(base_url, headers, job_id, interval=POLL_INTERVAL, timeout=POLL_TIMEOUT):
    url = f"{base_url}/status/{job_id}"
    deadline = time.time() + timeout
    while time.time() < deadline:
        s = requests.get(url, headers=headers, timeout=60).json()
        status = s.get("status")
        print(f"  status: {status}", flush=True)
        if status in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
            return s
        time.sleep(interval)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")


def build_payload(args):
    if args.pdf_url:
        return {"pdf_url": args.pdf_url}
    pdf_path = Path(args.pdf)
    if not pdf_path.is_absolute():
        pdf_path = Path.cwd() / pdf_path
    if not pdf_path.exists():
        sys.exit(f"PDF not found: {pdf_path}")
    b64 = base64.b64encode(pdf_path.read_bytes()).decode()
    size_mb = pdf_path.stat().st_size / (1024 * 1024)
    print(f"Encoded {pdf_path.name} ({size_mb:.1f} MB, {len(b64)} base64 chars)")
    if len(b64) > 9_000_000:
        sys.exit(
            "PDF too large for the /run payload (>~10MB). "
            "Upload it to RunPod Storage / S3 and use --pdf-url instead."
        )
    return {"pdf_base64": b64}


def print_summary(output):
    if "error" in output:
        print(f"\nHandler returned an error: {output['error']}")
        sys.exit(1)
    print("\n=== Top-level fields ===")
    for k, v in output.get("top_level_fields", {}).items():
        print(f"  {k}: {v}")
    for block in output.get("layout_blocks", []):
        label = block.get("label")
        if block.get("rows"):
            rows = block["rows"]
            print(f"\n=== {label} ({len(rows)} row(s)) ===")
            for row in rows[:5]:
                print(f"  {row}")
            if len(rows) > 5:
                print(f"  ... +{len(rows) - 5} more (see output file)")
        elif block.get("fields"):
            print(f"\n=== {label} ===")
            for k, v in block["fields"].items():
                print(f"  {k}: {v}")


def main():
    p = argparse.ArgumentParser(
        description="Test the lift RunPod Serverless endpoint with a sample PDF."
    )
    p.add_argument("--pdf", default=DEFAULT_PDF, help="Path to the PDF invoice to extract.")
    p.add_argument("--pdf-url", help="URL of a PDF to extract (alternative to --pdf).")
    p.add_argument(
        "--endpoint-id",
        default=os.environ.get("RUNPOD_ENDPOINT_ID"),
        help="RunPod serverless endpoint ID (or set RUNPOD_ENDPOINT_ID).",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("RUNPOD_API_KEY"),
        help="RunPod API key (or set RUNPOD_API_KEY).",
    )
    p.add_argument(
        "--out",
        default=str(OUTPUT_DIR / "lift_result.json"),
        help="Where to write the full JSON response.",
    )
    args = p.parse_args()

    if not args.endpoint_id or not args.api_key:
        sys.exit(
            "Set RUNPOD_ENDPOINT_ID and RUNPOD_API_KEY env vars, "
            "or pass --endpoint-id / --api-key."
        )

    base_url = f"https://api.runpod.ai/v2/{args.endpoint_id}"
    headers = {"Authorization": f"Bearer {args.api_key}"}

    payload = build_payload(args)

    print("Submitting job...")
    job_id = submit_job(base_url, headers, payload)
    print(f"Job ID: {job_id}")

    print("Waiting for result (first run downloads the ~18GB model, expect 8-12 min)...")
    result = poll_job(base_url, headers, job_id)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nFull response written to {out_path}")

    if result.get("status") == "COMPLETED":
        print_summary(result.get("output", {}))
    else:
        print(f"\nJob ended with status: {result.get('status')}")
        print(json.dumps(result, indent=2)[:2000])
        sys.exit(1)


if __name__ == "__main__":
    main()
