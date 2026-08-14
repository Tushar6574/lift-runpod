FROM vllm/vllm-openai:latest

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    lift-pdf \
    fastapi \
    uvicorn \
    python-multipart \
    sagemaker-inference>=1.9

WORKDIR /app

COPY schemas/gst_invoice_schema.json ./schemas/
COPY src/ ./src/
COPY run_pipeline.py .
COPY docker/serve.py .
COPY docker/start_vllm.sh .

RUN chmod +x start_vllm.sh

EXPOSE 8080

ENTRYPOINT ["python", "-m", "uvicorn", "docker.serve:app", "--host", "0.0.0.0", "--port", "8080"]
