"""FLUX.2 Dev — text-to-image and image editing.

https://huggingface.co/black-forest-labs/FLUX.2-dev
"""

from __future__ import annotations

import gc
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
_TIGHT_GPU_MAX_SIDE = 1024
_PARKED_VRAM_LIMIT = 4 * _GIB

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


def _reload_bf16_text_encoder(pipe: Any, model_path: Path) -> None:
    """Keep a BF16 Mistral encoder on CPU for 48 GB GPUs.

    TorchAO FP8 prompt encoding on CUDA left 14.5 GiB behind after the encoder
    was moved back to CPU, which then blocked restoring the transformer.
    """
    from transformers import Mistral3ForConditionalGeneration

    print("flux2_dev reloading BF16 text encoder on CPU")
    old = getattr(pipe, "text_encoder", None)
    pipe.text_encoder = None
    del old
    gc.collect()
    encoder = Mistral3ForConditionalGeneration.from_pretrained(
        str(model_path.resolve()),
        subfolder="text_encoder",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    encoder.eval()
    encoder.to("cpu")
    pipe.text_encoder = encoder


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


def _target_device(device: str | torch.device) -> torch.device:
    return torch.empty(0, device=device).device


def _tensor_storage_devices(tensor: torch.Tensor) -> list[torch.device]:
    flatten = getattr(tensor, "__tensor_flatten__", None)
    if callable(flatten):
        names = flatten()[0]
        devices: list[torch.device] = []
        for name in names:
            devices.extend(_tensor_storage_devices(getattr(tensor, name)))
        return devices or [tensor.device]
    return [tensor.device]


def _tensor_on_device(tensor: torch.Tensor, target: torch.device) -> bool:
    return all(device == target for device in _tensor_storage_devices(tensor))


def _force_tensor_device(tensor: torch.Tensor, target: torch.device) -> torch.Tensor:
    """Move a tensor, including TorchAO subclasses whose storage lives in attrs."""
    if _tensor_on_device(tensor, target):
        return tensor
    moved = tensor.to(target)
    if type(tensor) is not torch.Tensor:
        torch.utils.swap_tensors(tensor, moved)
        del moved
        return tensor
    return moved


def _module_needs_move(module: Any, device: str | torch.device) -> bool:
    if module is None:
        return False
    target = _target_device(device)
    for tensor in list(module.parameters()) + list(module.buffers()):
        if not _tensor_on_device(tensor, target):
            return True
    return False


def _move_module(module: Any, device: str | torch.device) -> None:
    """Move every parameter and buffer, including TorchAO quantized weights.

    ``Module.to()`` can update the wrapper device while leaving qdata on CUDA.
    ``swap_tensors`` replaces the live storage so CPU offload actually frees VRAM.
    """
    if module is None:
        return
    target = _target_device(device)
    for submodule in module.modules():
        for name, param in list(submodule.named_parameters(recurse=False)):
            if param is None:
                continue
            moved = _force_tensor_device(param, target)
            if moved is not param:
                setattr(submodule, name, torch.nn.Parameter(moved, requires_grad=False))
        for name, buf in list(submodule.named_buffers(recurse=False)):
            if buf is None:
                continue
            moved = _force_tensor_device(buf, target)
            if moved is not buf:
                submodule._buffers[name] = moved
        for name, value in list(vars(submodule).items()):
            if torch.is_tensor(value) and not _tensor_on_device(value, target):
                setattr(submodule, name, _force_tensor_device(value, target))
    gc.collect()
    _empty_cuda()


def _module_cuda_gib(module: Any) -> float:
    if module is None:
        return 0.0
    total = 0
    seen: set[int] = set()
    for tensor in list(module.parameters()) + list(module.buffers()):
        tensors = [tensor]
        flatten = getattr(tensor, "__tensor_flatten__", None)
        if callable(flatten):
            tensors = [getattr(tensor, name) for name in flatten()[0]]
        for item in tensors:
            if not torch.is_tensor(item) or item.device.type != "cuda":
                continue
            key = id(item)
            if key in seen:
                continue
            seen.add(key)
            total += _tensor_nbytes(item)
    return total / _GIB


def _assert_cuda_below(limit: int, label: str) -> None:
    used = _cuda_allocated()
    print(f"flux2_dev {label} cuda_allocated={used / _GIB:.1f}GiB")
    if used > limit:
        raise RuntimeError(
            f"FLUX.2 {label} left {used / _GIB:.1f}GiB on GPU; "
            f"limit is {limit / _GIB:.1f}GiB"
        )


def _restore_transformer_if_needed(pipe: Any) -> None:
    if getattr(pipe, "_hpc_transformer_resident", False):
        _move_module(pipe.transformer, "cuda")


def _park_transformer_if_needed(pipe: Any) -> bool:
    if not getattr(pipe, "_hpc_transformer_resident", False):
        return False
    _move_module(pipe.transformer, "cpu")
    _assert_cuda_below(_PARKED_VRAM_LIMIT, "transformer parked")
    return True


def _run_vae_with_transformer_parked(pipe: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Keep the resident transformer off GPU while the VAE encodes or decodes."""
    parked = _park_transformer_if_needed(pipe)
    try:
        return fn(*args, **kwargs)
    finally:
        if parked:
            _restore_transformer_if_needed(pipe)


def _install_vae_transformer_swap(pipe: Any) -> None:
    if getattr(pipe, "_hpc_vae_swap_installed", False):
        return
    orig_encode = pipe.vae.encode
    orig_decode = pipe.vae.decode

    def encode(*args: Any, **kwargs: Any) -> Any:
        return _run_vae_with_transformer_parked(pipe, orig_encode, *args, **kwargs)

    def decode(*args: Any, **kwargs: Any) -> Any:
        return _run_vae_with_transformer_parked(pipe, orig_decode, *args, **kwargs)

    pipe.vae.encode = encode
    pipe.vae.decode = decode
    pipe._hpc_vae_swap_installed = True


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
    pipe._hpc_encoder_fits_gpu = encoder + _ENCODER_HEADROOM <= vram
    pipe._hpc_tight_vram = vram < _MODEL_OFFLOAD_MIN_VRAM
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
        if _transformer_fits_on_cuda(pipe, vram):
            pipe._hpc_transformer_resident = True
            placement = "bf16-cpu-text-encoder" if pipe._hpc_tight_vram else "swap-encode"
        else:
            _enable_transformer_group_offload(pipe)
            pipe._hpc_transformer_resident = False
            placement = "swap-encode+transformer-group-offload"
        if pipe._hpc_tight_vram:
            _install_vae_transformer_swap(pipe)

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
        if _gpu_total_memory() < _MODEL_OFFLOAD_MIN_VRAM:
            _reload_bf16_text_encoder(pipe, path)
        _place_flux2_pipeline(pipe, quantized=self.quantization == "fp8")
        pipe.set_progress_bar_config(disable=None)
        return pipe

    def _encode_prompt_on_cpu(self, pipeline: Any, prompt: str) -> torch.Tensor:
        """BF16 Mistral is ~45 GiB and cannot sit on a 44.4 GiB L40S, even alone."""
        print("flux2_dev encoding prompt on CPU")
        _move_module(pipeline.text_encoder, "cpu")
        prompt_embeds, _ = pipeline.encode_prompt(
            prompt=prompt,
            device=torch.device("cpu"),
        )
        return prompt_embeds.to(device="cuda", dtype=torch.bfloat16)

    def _encode_prompt_embeds_cuda(self, pipeline: Any, prompt: str) -> torch.Tensor:
        """Encode on CUDA and drop Mistral hidden states before returning."""
        prompt_embeds = pipeline._get_mistral_3_small_prompt_embeds(
            text_encoder=pipeline.text_encoder,
            tokenizer=pipeline.tokenizer,
            prompt=[prompt],
            device=torch.device("cuda"),
            max_sequence_length=512,
            system_message=pipeline.system_message,
            hidden_states_layers=(10, 20, 30),
        )
        prompt_embeds = prompt_embeds.to(device="cuda", dtype=torch.bfloat16)
        gc.collect()
        _empty_cuda()
        return prompt_embeds

    def _park_text_encoder(self, pipeline: Any) -> int:
        _move_module(pipeline.text_encoder, "cpu")
        gc.collect()
        _empty_cuda()
        parked = _cuda_allocated()
        encoder_cuda = _module_cuda_gib(pipeline.text_encoder)
        print(
            "flux2_dev text encoder parked "
            f"cuda_allocated={parked / _GIB:.1f}GiB "
            f"encoder_cuda={encoder_cuda:.1f}GiB"
        )
        if parked > _PARKED_VRAM_LIMIT:
            _move_module(pipeline.text_encoder, "cpu")
            gc.collect()
            _empty_cuda()
            parked = _cuda_allocated()
            encoder_cuda = _module_cuda_gib(pipeline.text_encoder)
            print(
                "flux2_dev text encoder park retry "
                f"cuda_allocated={parked / _GIB:.1f}GiB "
                f"encoder_cuda={encoder_cuda:.1f}GiB"
            )
        return parked

    def _encode_prompt_with_swap(self, pipeline: Any, prompt: str) -> torch.Tensor:
        """Park the transformer, encode on GPU, then restore the transformer."""
        restore_transformer = bool(getattr(pipeline, "_hpc_transformer_resident", False))
        print(
            "flux2_dev encoding prompt on GPU; parking transformer "
            f"cuda_allocated={_cuda_allocated() / _GIB:.1f}GiB"
        )
        if restore_transformer:
            _park_transformer_if_needed(pipeline)
        _move_module(pipeline.text_encoder, "cuda")
        print(
            "flux2_dev text encoder on GPU "
            f"cuda_allocated={_cuda_allocated() / _GIB:.1f}GiB"
        )
        prompt_embeds = None
        parked = _cuda_allocated()
        try:
            prompt_embeds = self._encode_prompt_embeds_cuda(pipeline, prompt)
        finally:
            parked = self._park_text_encoder(pipeline)
            if restore_transformer and parked <= _PARKED_VRAM_LIMIT:
                _restore_transformer_if_needed(pipeline)
            elif restore_transformer:
                print("flux2_dev leaving transformer on CPU; encoder offload did not free VRAM")
            print(
                "flux2_dev prompt encoded "
                f"cuda_allocated={_cuda_allocated() / _GIB:.1f}GiB"
            )
        if parked > _PARKED_VRAM_LIMIT:
            raise RuntimeError(
                "FLUX.2 text encoder CPU offload did not free VRAM: "
                f"{parked / _GIB:.1f}GiB still allocated"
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
            "caption_upsample_temperature": None,
        }
        if getattr(pipeline, "_hpc_tight_vram", False):
            if "height" in payload or not images:
                kwargs["height"] = min(
                    int(payload.get("height", _TIGHT_GPU_MAX_SIDE) or _TIGHT_GPU_MAX_SIDE),
                    _TIGHT_GPU_MAX_SIDE,
                )
            if "width" in payload or not images:
                kwargs["width"] = min(
                    int(payload.get("width", _TIGHT_GPU_MAX_SIDE) or _TIGHT_GPU_MAX_SIDE),
                    _TIGHT_GPU_MAX_SIDE,
                )
        if images:
            kwargs["image"] = images[0].convert("RGB")

        try:
            # TorchAO swaps cannot run under inference_mode.
            if getattr(pipeline, "_hpc_encode_on_cpu", False):
                if getattr(pipeline, "_hpc_tight_vram", False):
                    kwargs["prompt_embeds"] = self._encode_prompt_on_cpu(
                        pipeline, payload["prompt"]
                    )
                elif getattr(pipeline, "_hpc_encoder_fits_gpu", False):
                    kwargs["prompt_embeds"] = self._encode_prompt_with_swap(
                        pipeline, payload["prompt"]
                    )
                else:
                    kwargs["prompt_embeds"] = self._encode_prompt_on_cpu(
                        pipeline, payload["prompt"]
                    )
            else:
                kwargs["prompt"] = payload["prompt"]

            with torch.no_grad():
                out = pipeline(**kwargs)
            return out.images[0]
        finally:
            gc.collect()
            _empty_cuda()
