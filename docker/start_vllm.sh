#!/bin/bash
set -euo pipefail
# Launch vLLM server serving datalab-to/lift
exec vllm serve datalab-to/lift --gpu-memory-utilization 0.95 --dtype bfloat16 --guided-decoding-backend xgrammar
