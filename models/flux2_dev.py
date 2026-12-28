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
_ACTIVATION_HEADROOM = 8 * _GIB
_ENCODER_HEADROOM = 4 * _GIB
# A successfully FP8-quantized Mistral encoder is ~23 GiB; BF16 is ~45 GiB.
_FP8_ENCODER_MAX_BYTES = 32 * _GIB
# Model CPU offload keeps one full component on the GPU. That still OOMs on
# 48 GB cards when the resident transformer fills ~43.7 GiB of a 44.4 GiB L40S.
_MODEL_OFFLOAD_MIN_VRAM = 70 * _GIB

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
        from transformers import TorchAoConfig as TransformersTorchAoConfig
    except ImportError as exc:
        raise ImportError(
            "FLUX.2 FP8 requires torchao. Install GPU deps with "
            "`pip install -r requirements-gpu.txt`."
        ) from exc

    pipeline_quant_config = PipelineQuantizationConfig(
        quant_mapping={
            "transformer": DiffusersTorchAoConfig(
                _fp8_quant_type(),
                modules_to_not_convert=FLUX2_FP8_SKIP_MODULES,
            ),
            "text_encoder": TransformersTorchAoConfig(
                _fp8_quant_type(),
                modules_to_not_convert=["lm_head"],
            ),
        }
    )
    return pipeline_quant_config, _fp8_scheme()


def _fp8_scheme() -> str:
    major, minor = _cuda_compute_capability()
    if (major, minor) >= (8, 9):
        return "fp8-dynamic-per-row"
    return "fp8-weight-only"


def _fp8_quant_type() -> Any:
    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        Float8WeightOnlyConfig,
        PerRow,
    )

    major, minor = _cuda_compute_capability()
    # Native FP8 tensor cores start at compute capability 8.9 (L40S, H100, …).
    if (major, minor) >= (8, 9):
        return Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())
    return Float8WeightOnlyConfig()


def _gpu_total_memory() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("FLUX.2 requires a CUDA GPU")
    return int(torch.cuda.get_device_properties(0).total_memory)


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    flatten = getattr(tensor, "__tensor_flatten__", None)
    if callable(flatten):
        names = flatten()[0]
        return sum(_tensor_nbytes(getattr(tensor, name)) for name in names)
    return int(tensor.numel() * tensor.element_size())


def _module_nbytes(module: Any) -> int:
    if module is None:
        return 0
    try:
        from torchao.utils import get_model_size_in_bytes

        return int(get_model_size_in_bytes(module))
    except Exception:
        total = 0
        for tensor in list(module.parameters()) + list(module.buffers()):
            total += _tensor_nbytes(tensor)
        return total


def _component_sizes(pipe: Any) -> dict[str, int]:
    return {
        "text_encoder": _module_nbytes(getattr(pipe, "text_encoder", None)),
        "transformer": _module_nbytes(getattr(pipe, "transformer", None)),
        "vae": _module_nbytes(getattr(pipe, "vae", None)),
    }


def _format_sizes(sizes: dict[str, int]) -> str:
    return " ".join(f"{name}={nbytes / _GIB:.1f}GiB" for name, nbytes in sizes.items())


def _ensure_fp8_components(pipe: Any) -> None:
    """Quantize on CPU if pipeline load left a component in BF16."""
    from torchao.quantization import quantize_

    quant_type = _fp8_quant_type()

    def _quantize_linear(module: Any, skip_names: tuple[str, ...]) -> None:
        def filter_fn(mod: torch.nn.Module, fqn: str) -> bool:
            if not isinstance(mod, torch.nn.Linear):
                return False
            return not any(skip in fqn for skip in skip_names)

        quantize_(module, quant_type, filter_fn=filter_fn, device=torch.device("cpu"))

    sizes = _component_sizes(pipe)
    if sizes["text_encoder"] > _FP8_ENCODER_MAX_BYTES:
        print(
            "flux2_dev text_encoder still large after load; "
            f"quantizing on CPU ({sizes['text_encoder'] / _GIB:.1f}GiB)"
        )
        _quantize_linear(pipe.text_encoder, ("lm_head",))
    if sizes["transformer"] > 40 * _GIB:
        print(
            "flux2_dev transformer still large after load; "
            f"quantizing on CPU ({sizes['transformer'] / _GIB:.1f}GiB)"
        )
        _quantize_linear(pipe.transformer, tuple(FLUX2_FP8_SKIP_MODULES))


def _cuda_allocated() -> int:
    if not torch.cuda.is_available():
        return 0
    torch.cuda.synchronize()
    return int(torch.cuda.memory_allocated())


def _empty_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _module_needs_move(module: Any, device: str | torch.device) -> bool:
    if module is None:
        return False
    target = torch.empty(0, device=device).device
    for tensor in list(module.parameters()) + list(module.buffers()):
        if tensor.device != target:
            return True
    return False


def _move_module(module: Any, device: str | torch.device) -> None:
    """Move a module only when needed.

    TorchAO quantized weights cannot be rebuilt by ``Module._apply`` under
    ``inference_mode``, and a redundant ``.to()`` still walks every parameter.
    """
    if _module_needs_move(module, device):
        module.to(device)


def _enable_vae_tiling(pipe: Any) -> None:
    vae = getattr(pipe, "vae", None)
    if vae is None:
        return
    if hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    if hasattr(vae, "enable_slicing"):
        vae.enable_slicing()


def _enable_module_group_offload(module: Any, *, streamed: bool) -> None:
    onload = torch.device("cuda")
    offload = torch.device("cpu")
    kwargs = {
        "onload_device": onload,
        "offload_device": offload,
        "offload_type": "leaf_level",
        "use_stream": streamed,
        "low_cpu_mem_usage": True,
    }
    if hasattr(module, "enable_group_offload"):
        try:
            module.enable_group_offload(**kwargs)
            return
        except TypeError:
            module.enable_group_offload(
                onload_device=onload,
                offload_device=offload,
                offload_type="leaf_level",
            )
            return

    from diffusers.hooks import apply_group_offloading

    try:
        apply_group_offloading(module, **kwargs)
    except TypeError:
        apply_group_offloading(
            module,
            onload_device=onload,
            offload_device=offload,
            offload_type="leaf_level",
        )


def _enable_text_encoder_group_offload(pipe: Any) -> None:
    """Keep only active Mistral layers on the GPU during prompt encoding.

    Moving the full TorchAO transformer with ``.to("cpu")`` can leave the
    quantized storage on CUDA. Leaf offload avoids parking the 30.8 GiB
    transformer and never materializes the 23.6 GiB encoder on the L40S.
    """
    _move_module(pipe.text_encoder, "cpu")
    # Streams plus TorchAO tensor subclasses have produced device mismatches.
    _enable_module_group_offload(pipe.text_encoder, streamed=False)
    pipe._hpc_encoder_group_offload = True


def _enable_transformer_group_offload(pipe: Any) -> None:
    onload = torch.device("cuda")
    offload = torch.device("cpu")
    if hasattr(pipe.transformer, "enable_group_offload"):
        kwargs = {
            "onload_device": onload,
            "offload_device": offload,
            "offload_type": "leaf_level",
            "use_stream": True,
            "low_cpu_mem_usage": True,
        }
        try:
            pipe.transformer.enable_group_offload(**kwargs)
            return
        except TypeError:
            pipe.transformer.enable_group_offload(
                onload_device=onload,
                offload_device=offload,
                offload_type="leaf_level",
            )
            return
        except Exception as exc:
            print(f"flux2_dev group offload failed ({exc}); using sequential CPU offload")
    pipe.enable_sequential_cpu_offload()


def _transformer_fits_on_cuda(pipe: Any, vram: int) -> bool:
    """Move the transformer to CUDA and keep it only if activations still fit."""
    try:
        _move_module(pipe.transformer, "cuda")
    except torch.cuda.OutOfMemoryError:
        _move_module(pipe.transformer, "cpu")
        _empty_cuda()
        print("flux2_dev transformer CUDA move OOM; using group offload")
        return False

    used = _cuda_allocated()
    fits = used + _ACTIVATION_HEADROOM <= vram
    print(
        f"flux2_dev transformer_cuda={used / _GIB:.1f}GiB "
        f"headroom={_ACTIVATION_HEADROOM / _GIB:.1f}GiB fits={fits}"
    )
    if not fits:
        _move_module(pipe.transformer, "cpu")
        _empty_cuda()
    return fits


def _place_flux2_pipeline(pipe: Any, *, quantized: bool) -> str:
    """Place FLUX.2 from measured sizes and a live CUDA probe.

    The BF16 Mistral encoder is ~45 GiB and does not fit on a 44.4 GiB L40S.
    Flux2Pipeline.encode_prompt also forces the encoder onto CUDA, so an
    oversized encoder has to stay on CPU and run there. Model CPU offload
    still parks the whole transformer on the GPU; on L40S that leaves no
    room for the first denoise activations.
    """
    vram = _gpu_total_memory()
    sizes = _component_sizes(pipe)
    encoder = sizes["text_encoder"]
    transformer = sizes["transformer"]
    vae = sizes["vae"]
    encoder_fits = encoder + _ENCODER_HEADROOM <= vram
    transformer_fits = transformer + _ACTIVATION_HEADROOM <= vram
    all_fit = encoder + transformer + vae + _ACTIVATION_HEADROOM <= vram
    _enable_vae_tiling(pipe)

    pipe._hpc_encode_on_cpu = True
    pipe._hpc_transformer_resident = False
    placement = "cpu-text-encoder+transformer-group-offload"

    if all_fit:
        try:
            pipe.to("cuda")
            if _cuda_allocated() + _ACTIVATION_HEADROOM <= vram:
                pipe._hpc_encode_on_cpu = False
                placement = "cuda"
            else:
                pipe.to("cpu")
                _empty_cuda()
        except torch.cuda.OutOfMemoryError:
            pipe.to("cpu")
            _empty_cuda()

    if placement != "cuda" and vram >= _MODEL_OFFLOAD_MIN_VRAM and encoder_fits and transformer_fits:
        pipe.enable_model_cpu_offload()
        pipe._hpc_encode_on_cpu = False
        placement = "model-cpu-offload"
    elif placement != "cuda":
        _move_module(pipe.text_encoder, "cpu")
        _move_module(pipe.vae, "cuda")
        pipe._hpc_encode_on_cpu = True
        _enable_text_encoder_group_offload(pipe)
        if _transformer_fits_on_cuda(pipe, vram):
            pipe._hpc_transformer_resident = True
            placement = "encoder-group-offload"
        else:
            _enable_transformer_group_offload(pipe)
            pipe._hpc_transformer_resident = False
            placement = "encoder+transformer-group-offload"

    print(
        f"flux2_dev placement={placement} "
        f"gpu_vram={vram / _GIB:.1f}GiB quantization={'fp8' if quantized else 'none'} "
        f"{_format_sizes(sizes)} cuda_allocated={_cuda_allocated() / _GIB:.1f}GiB"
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
        if self.quantization == "fp8":
            _ensure_fp8_components(pipe)
        _place_flux2_pipeline(pipe, quantized=self.quantization == "fp8")
        pipe.set_progress_bar_config(disable=None)
        return pipe

    def _encode_prompt_with_swap(self, pipeline: Any, prompt: str) -> torch.Tensor:
        """Encode with the transformer resident and the encoder leaf-offloaded."""
        print(
            "flux2_dev encoding prompt with text encoder group offload "
            f"cuda_allocated={_cuda_allocated() / _GIB:.1f}GiB"
        )
        prompt_embeds, _ = pipeline.encode_prompt(
            prompt=prompt,
            device=torch.device("cuda"),
        )
        prompt_embeds = prompt_embeds.to(device="cuda", dtype=torch.bfloat16)
        _empty_cuda()
        print(
            "flux2_dev prompt encoded "
            f"cuda_allocated={_cuda_allocated() / _GIB:.1f}GiB"
        )
        return prompt_embeds

    def infer(self, pipeline: Any, payload: dict[str, Any]) -> Image.Image:
        images = payload_to_images(payload)
        device = "cuda"
        seed = int(payload.get("seed", 0))
        generator = torch.Generator(device=device).manual_seed(seed)
        kwargs: dict[str, Any] = {
            "generator": generator,
            "num_inference_steps": int(payload.get("num_inference_steps", 28)),
            "guidance_scale": float(payload.get("guidance_scale", 4.0)),
        }
        if images:
            kwargs["image"] = images[0].convert("RGB")

        # Device swaps for TorchAO weights must happen outside inference_mode.
        if getattr(pipeline, "_hpc_encode_on_cpu", False):
            kwargs["prompt_embeds"] = self._encode_prompt_with_swap(
                pipeline, payload["prompt"]
            )
        else:
            kwargs["prompt"] = payload["prompt"]

        with torch.inference_mode():
            out = pipeline(**kwargs)
        return out.images[0]
