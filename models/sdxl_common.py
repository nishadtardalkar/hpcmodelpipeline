"""Shared SDXL base + fp16-fix VAE for pixel-art backends.

Pixel-art adapters are not standalone pipelines. Each backend downloads its
own UNet/LoRA into ``<models-base>/<model_id>`` and reuses:

- ``<models-base>/_sdxl_pixel_shared/base`` — SDXL base 1.0 (fp16)
- ``<models-base>/_sdxl_pixel_shared/vae`` — madebyollin/sdxl-vae-fp16-fix
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from models.hf_utils import snapshot_download_repo

SDXL_BASE_ID = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_VAE_ID = "madebyollin/sdxl-vae-fp16-fix"
SHARED_DIRNAME = "_sdxl_pixel_shared"

SDXL_FP16_PATTERNS = [
    "model_index.json",
    "scheduler/*",
    "tokenizer/*",
    "tokenizer_2/*",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "text_encoder_2/config.json",
    "text_encoder_2/model.fp16.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
]

VAE_PATTERNS = [
    "config.json",
    "diffusion_pytorch_model.safetensors",
]


def shared_root(model_dest: Path) -> Path:
    """Sibling cache next to per-model weight folders."""
    return model_dest.resolve().parent / SHARED_DIRNAME


def sdxl_base_dir(model_dest: Path) -> Path:
    local = model_dest.resolve() / "base"
    if (local / "model_index.json").is_file():
        return local
    return shared_root(model_dest) / "base"


def sdxl_vae_dir(model_dest: Path) -> Path:
    local = model_dest.resolve() / "vae"
    if (local / "config.json").is_file():
        return local
    return shared_root(model_dest) / "vae"


def _sdxl_ready(base: Path) -> bool:
    return (base / "model_index.json").is_file() and (
        base / "unet" / "diffusion_pytorch_model.fp16.safetensors"
    ).is_file()


def _vae_ready(vae: Path) -> bool:
    return (vae / "config.json").is_file() and (
        vae / "diffusion_pytorch_model.safetensors"
    ).is_file()


def download_sdxl_runtime(model_dest: Path) -> None:
    """Fetch shared SDXL base + fp16-fix VAE if they are not already present."""
    root = shared_root(model_dest)
    base = root / "base"
    vae = root / "vae"
    if not _sdxl_ready(base):
        snapshot_download_repo(base, SDXL_BASE_ID, allow_patterns=SDXL_FP16_PATTERNS)
    if not _vae_ready(vae):
        snapshot_download_repo(vae, SDXL_VAE_ID, allow_patterns=VAE_PATTERNS)


def require_sdxl_runtime(model_dest: Path) -> tuple[Path, Path]:
    base = sdxl_base_dir(model_dest)
    vae = sdxl_vae_dir(model_dest)
    if not _sdxl_ready(base):
        raise FileNotFoundError(
            f"Missing SDXL base at {base}. Re-run --download-only for this pixel model."
        )
    if not _vae_ready(vae):
        raise FileNotFoundError(
            f"Missing SDXL VAE at {vae}. Re-run --download-only for this pixel model."
        )
    return base, vae


def ensure_prompt_token(prompt: str, token: str) -> str:
    text = (prompt or "").strip()
    if not token:
        return text
    if token.lower() in text.lower():
        return text
    if token.startswith("."):
        return f"{text.rstrip(' .')}{token}" if text else token.lstrip()
    return f"{text} {token}".strip()


def canvas_size(payload: dict[str, Any], default: int = 1024) -> tuple[int, int]:
    width = int(payload.get("width", default))
    height = int(payload.get("height", default))
    width = max(256, min(width, 1536))
    height = max(256, min(height, 1536))
    width -= width % 8
    height -= height % 8
    return width, height


def maybe_downscale_pixels(image: Image.Image, payload: dict[str, Any]) -> Image.Image:
    """Authors recommend 8x nearest-neighbor downscale for true pixel grids."""
    enabled = payload.get("pixel_downscale", True)
    if enabled in (False, 0, "0", "false", "False"):
        return image
    factor = int(payload.get("pixel_downscale_factor", 8))
    if factor <= 1:
        return image
    width, height = image.size
    out_w = max(1, width // factor)
    out_h = max(1, height // factor)
    return image.resize((out_w, out_h), Image.Resampling.NEAREST)


def load_sdxl_pipeline(model_dest: Path, *, unet: Any | None = None) -> Any:
    import torch
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline

    base, vae_path = require_sdxl_runtime(model_dest)
    vae = AutoencoderKL.from_pretrained(
        str(vae_path),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    kwargs: dict[str, Any] = {
        "vae": vae,
        "torch_dtype": torch.float16,
        "variant": "fp16",
        "use_safetensors": True,
        "local_files_only": True,
    }
    if unet is not None:
        kwargs["unet"] = unet
    pipe = StableDiffusionXLPipeline.from_pretrained(str(base), **kwargs)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=None)
    return pipe


def infer_sdxl_image(pipeline: Any, payload: dict[str, Any], defaults: dict[str, Any]) -> Image.Image:
    import torch

    seed = int(payload.get("seed", 0))
    generator = torch.Generator(device="cuda").manual_seed(seed)
    width, height = canvas_size(payload)
    prompt = str(payload.get("prompt") or "")
    trigger = str(defaults.get("trigger") or "")
    prompt = ensure_prompt_token(prompt, trigger)
    negative = payload.get("negative_prompt")
    if not negative:
        negative = defaults.get("negative_prompt") or ""

    with torch.inference_mode():
        out = pipeline(
            prompt=prompt,
            negative_prompt=negative or None,
            generator=generator,
            num_inference_steps=int(
                payload.get("num_inference_steps", defaults.get("num_inference_steps", 25))
            ),
            guidance_scale=float(
                payload.get("guidance_scale", defaults.get("guidance_scale", 7.0))
            ),
            width=width,
            height=height,
            num_images_per_prompt=int(payload.get("num_images_per_prompt", 1)),
        )
    return maybe_downscale_pixels(out.images[0], payload)
