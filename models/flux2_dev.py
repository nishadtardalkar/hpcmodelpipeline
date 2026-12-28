"""FLUX.2 Dev — text-to-image and image editing.

https://huggingface.co/black-forest-labs/FLUX.2-dev
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image

from job_crypto import payload_to_images
from models.base import ModelBackend
from models.hf_utils import snapshot_download_repo

HF_ID = "black-forest-labs/FLUX.2-dev"
_GIB = 1024 ** 3
# Leave room for activations, CUDA graphs, and allocator slack.
_ACTIVATION_HEADROOM = 6 * _GIB

# Keep the FLUX.2 I/O boundary in BF16; quantize the block Linear layers.
FLUX2_FP8_SKIP_MODULES = [
    "pos_embed",
    "time_guidance_embed",
    "double_stream_modulation_img",
    "double_stream_modulation_txt",
    "single_stream_modulation",
    "x_embedder",
    "context_embedder",
    "norm_out",
    "proj_out",
]


def _cuda_compute_capability() -> tuple[int, int]:
    if not torch.cuda.is_available():
        raise RuntimeError("FLUX.2 FP8 quantization requires a CUDA GPU")
    return torch.cuda.get_device_capability(0)


def _flux2_fp8_quant_config() -> tuple[Any, str]:
    """Build a Diffusers pipeline quant config and describe the FP8 scheme."""
    try:
        from diffusers import PipelineQuantizationConfig
        from diffusers import TorchAoConfig as DiffusersTorchAoConfig
        from torchao.quantization import (
            Float8DynamicActivationFloat8WeightConfig,
            Float8WeightOnlyConfig,
            PerRow,
        )
        from transformers import TorchAoConfig as TransformersTorchAoConfig
    except ImportError as exc:
        raise ImportError(
            "FLUX.2 FP8 requires torchao. Install GPU deps with "
            "`pip install -r requirements-gpu.txt`."
        ) from exc

    major, minor = _cuda_compute_capability()
    # Native FP8 tensor cores start at compute capability 8.9 (L40S, H100, …).
    if (major, minor) >= (8, 9):
        quant_type = Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())
        scheme = "fp8-dynamic-per-row"
    else:
        quant_type = Float8WeightOnlyConfig()
        scheme = "fp8-weight-only"

    pipeline_quant_config = PipelineQuantizationConfig(
        quant_mapping={
            "transformer": DiffusersTorchAoConfig(
                quant_type,
                modules_to_not_convert=FLUX2_FP8_SKIP_MODULES,
            ),
            "text_encoder": TransformersTorchAoConfig(
                quant_type,
                modules_to_not_convert=["lm_head"],
            ),
        }
    )
    return pipeline_quant_config, scheme


def _gpu_total_memory() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("FLUX.2 requires a CUDA GPU")
    return int(torch.cuda.get_device_properties(0).total_memory)


def _enable_group_offload(pipe: Any) -> None:
    """Keep only active layer groups on the GPU. Needed when a whole component exceeds VRAM."""
    onload = torch.device("cuda")
    offload = torch.device("cpu")
    if hasattr(pipe, "enable_group_offload"):
        pipe.enable_group_offload(
            onload_device=onload,
            offload_device=offload,
            offload_type="leaf_level",
        )
        return

    from diffusers.hooks import apply_group_offloading

    pipe.transformer.enable_group_offload(
        onload_device=onload,
        offload_device=offload,
        offload_type="leaf_level",
    )
    pipe.vae.enable_group_offload(
        onload_device=onload,
        offload_device=offload,
        offload_type="leaf_level",
    )
    apply_group_offloading(
        pipe.text_encoder,
        onload_device=onload,
        offload_device=offload,
        offload_type="leaf_level",
    )


def _place_flux2_pipeline(pipe: Any, *, quantized: bool) -> str:
    """Put the pipeline on GPU, or offload, based on measured VRAM.

    FLUX.2 Dev cannot keep the transformer, Mistral encoder, and VAE resident
    together on a 48 GB L40S, even after FP8. Model CPU offload keeps one
    component on the GPU at a time.
    """
    vram = _gpu_total_memory()
    if quantized:
        full_weights = 58 * _GIB
        largest_component = 34 * _GIB
    else:
        full_weights = 120 * _GIB
        largest_component = 68 * _GIB

    if vram >= full_weights + _ACTIVATION_HEADROOM:
        pipe.to("cuda")
        placement = "cuda"
    elif vram >= largest_component + _ACTIVATION_HEADROOM:
        pipe.enable_model_cpu_offload()
        placement = "model-cpu-offload"
    else:
        _enable_group_offload(pipe)
        placement = "group-offload"

    print(
        f"flux2_dev placement={placement} "
        f"gpu_vram={vram / _GIB:.1f}GiB quantization={'fp8' if quantized else 'none'}"
    )
    return placement


class Flux2DevBackend(ModelBackend):
    id = "flux2_dev"
    display_name = "FLUX.2 Dev"
    hf_id = HF_ID
    category = "text_to_image"
    image_mode = "optional"
    output_kind = "image"
    output_mime = "image/png"

    def __init__(self) -> None:
        self.quantization: str | None = None

    def configure_load(self, *, quantization: str | None = None) -> None:
        if quantization in (None, "", "none"):
            self.quantization = None
            return
        if quantization != "fp8":
            raise ValueError(
                f"flux2_dev supports --quantization fp8, got {quantization!r}"
            )
        self.quantization = "fp8"

    def download(self, dest: Path) -> None:
        snapshot_download_repo(dest, HF_ID)

    def load(self, path: Path) -> Any:
        from diffusers import Flux2Pipeline

        load_kwargs: dict[str, Any] = {
            "torch_dtype": torch.bfloat16,
            "local_files_only": True,
        }
        if self.quantization == "fp8":
            quant_config, scheme = _flux2_fp8_quant_config()
            load_kwargs["quantization_config"] = quant_config
            major, minor = _cuda_compute_capability()
            print(
                f"flux2_dev quantization=fp8 scheme={scheme} "
                f"gpu_cc={major}.{minor}"
            )

        # Load / quantize on CPU first so BF16 and FP8 weights never coexist in VRAM.
        pipe = Flux2Pipeline.from_pretrained(str(path.resolve()), **load_kwargs)
        _place_flux2_pipeline(pipe, quantized=self.quantization == "fp8")
        pipe.set_progress_bar_config(disable=None)
        return pipe

    def infer(self, pipeline: Any, payload: dict[str, Any]) -> Image.Image:
        images = payload_to_images(payload)
        device = "cuda"
        seed = int(payload.get("seed", 0))
        generator = torch.Generator(device=device).manual_seed(seed)
        kwargs: dict[str, Any] = {
            "prompt": payload["prompt"],
            "generator": generator,
            "num_inference_steps": int(payload.get("num_inference_steps", 28)),
            "guidance_scale": float(payload.get("guidance_scale", 4.0)),
        }
        if images:
            kwargs["image"] = images[0].convert("RGB")
        with torch.inference_mode():
            out = pipeline(**kwargs)
        return out.images[0]
