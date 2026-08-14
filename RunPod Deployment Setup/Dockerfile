# Python 3.12 base — lift-pdf requires Python >=3.12.
# (The official pytorch/pytorch:*-runtime images ship Python 3.11, so we use
#  python:3.12-slim and install PyTorch's CUDA 12.6 wheel explicitly. Its bundled
#  CUDA runtime libraries run on RunPod GPU hosts, which provide the NVIDIA driver.)
FROM python:3.12-slim

# System libraries for image/OCR dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Build-time guard: fail fast if the base image is not Python 3.12+
RUN python -c "import sys; assert sys.version_info >= (3, 12), sys.version"

# Install project deps first, then force-reinstall torch+torchvision from the
# cu126 index.  cu124 tops out at torch 2.6.0 but lift-pdf[hf] needs >=2.8.0;
# cu126 has 2.8.0+.  Force-reinstall guarantees a CUDA build — the default PyPI
# wheel for Linux has been CPU-only since PyTorch 2.6.
COPY ["RunPod Deployment Setup/requirements_runpod.txt", "./"]
RUN pip install --no-cache-dir --retries 5 --timeout 120 \
        --extra-index-url https://download.pytorch.org/whl/cu126 \
        -r requirements_runpod.txt \
    && pip install --no-cache-dir --retries 5 --timeout 120 \
        --force-reinstall \
        --index-url https://download.pytorch.org/whl/cu126 \
        torch torchvision

# Build-time guard: abort if torch is not a CUDA build
RUN python -c "import torch; v=torch.__version__; print(f'torch {v}'); \
    assert '+cu' in v, f'FATAL: torch is not CUDA build: {v}'"

# C compiler for Triton GPU-kernel JIT (lift uses Triton at inference time).
# Installed AFTER pip so the slow pip layer stays cached across rebuilds.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Project code
COPY src ./src
COPY schemas ./schemas
COPY skills ./skills
COPY ["RunPod Deployment Setup/handler.py", "./"]

# Runtime configuration
ENV LIFT_METHOD=hf
ENV TORCH_DEVICE=cuda:0
ENV CC=/usr/bin/gcc
ENV PYTHONPATH=/app
# Cache the ~18GB lift weights on a network volume (attach one at /workspace)
# so cold starts don't re-download the model every time.
ENV HF_HOME=/workspace/hf_cache
RUN mkdir -p /workspace/hf_cache

CMD ["python", "-u", "handler.py"]
