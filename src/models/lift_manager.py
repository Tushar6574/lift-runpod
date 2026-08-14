import os
import logging
import torch

logger = logging.getLogger(__name__)

_CUDA_AVAILABLE = None
_CUDA_CHECK_DONE = False


def _check_cuda():
    global _CUDA_AVAILABLE, _CUDA_CHECK_DONE
    if _CUDA_CHECK_DONE:
        return
    _CUDA_CHECK_DONE = True
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Lift requires CUDA GPU but torch.cuda.is_available() returned False.\n"
            "No NVIDIA GPU detected on this machine.\n\n"
            "To run this pipeline, deploy to a machine with an NVIDIA GPU:\n"
            "  - AWS SageMaker: ml.g6.xlarge (L4 24GB)\n"
            "  - GCP: g2-standard-8 (L4 24GB)\n"
            "  - Local: any NVIDIA GPU with >=16 GB VRAM\n"
        )
    device_count = torch.cuda.device_count()
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    logger.info(
        f"CUDA OK — {device_count} GPU(s), primary: {gpu_name} ({vram_gb:.1f} GB VRAM)"
    )
    _CUDA_AVAILABLE = True


class LiftManager:
    """Wraps lift.model.InferenceManager with CUDA guard and lazy init."""

    def __init__(self, method="vllm"):
        _check_cuda()
        self._method = method
        self._model = None
        self._api_base = os.environ.get(
            "VLLM_API_BASE",
            "http://localhost:8000/v1" if method == "vllm" else None,
        )

    @property
    def model(self):
        from lift.model import InferenceManager
        if self._model is None:
            kwargs = dict(method=self._method)
            if self._method == "vllm":
                kwargs["api_base"] = self._api_base
            self._model = InferenceManager(**kwargs)
            logger.info(f"Lift InferenceManager initialized (method={self._method})")
        return self._model

    def extract(self, filepath, schema, page_range=None, max_output_tokens=None):
        from lift import extract
        return extract(
            filepath,
            schema,
            model=self.model,
            page_range=page_range,
            max_output_tokens=max_output_tokens,
        )

    def batch_extract(self, filepaths, schema, max_workers=3, **kwargs):
        """Extract from multiple PDFs concurrently against the vLLM server."""
        import concurrent.futures
        results = {}
        errors = {}

        def _run(fp):
            try:
                return fp, self.extract(fp, schema, **kwargs)
            except Exception as e:
                return fp, e

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(_run, fp): fp for fp in filepaths}
            for fut in concurrent.futures.as_completed(futures):
                fp, outcome = fut.result()
                if isinstance(outcome, Exception):
                    errors[fp] = str(outcome)
                    logger.error(f"Failed to extract {fp}: {outcome}")
                else:
                    results[fp] = outcome

        return results, errors
