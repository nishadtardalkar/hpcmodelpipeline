"""Official Qwen-Image-2.1.

https://huggingface.co/Qwen/Qwen-Image-2.1
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image

from job_crypto import payload_to_images
from models.base import ModelBackend
from models.hf_utils import snapshot_download_repo

HF_ID = "Qwen/Qwen-Image-2.1"
MAX_IMAGES = 10
# Diffusers derives edit size from the last condition image at this side length.
# L40S-class cards fit BF16 at 1024; native 2048 does not.
_TIGHT_GPU_MAX_SIDE = 1024
_RESIDENT_VRAM = 70 * 1024 ** 3


def _condition_image(image: Image.Image) -> Image.Image:
    if image.mode in ("RGB", "RGBA"):
        return image
    if "A" in image.getbands():
        return image.convert("RGBA")
    return image.convert("RGB")


def _gpu_total_memory() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen-Image-2.1 requires a CUDA GPU")
    return int(torch.cuda.get_device_properties(0).total_memory)


class QwenImage21Backend(ModelBackend):
    id = "qwen_image_21"
    display_name = "Qwen Image 2.1"
    hf_id = HF_ID
    category = "image_edit"
    image_mode = "required"
    max_images = MAX_IMAGES

    def download(self, dest: Path) -> None:
        snapshot_download_repo(dest, HF_ID)

    def load(self, path: Path) -> Any:
        try:
            from diffusers import QwenImage21Pipeline
        except ImportError as exc:
            raise ImportError(
                "Qwen-Image-2.1 needs diffusers>=0.41 and transformers>=5.17. "
                "Install GPU deps with `pip install -r requirements-gpu.txt`."
            ) from exc

        pipe = QwenImage21Pipeline.from_pretrained(
            str(path.resolve()),
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        vram = _gpu_total_memory()
        if vram < _RESIDENT_VRAM:
            # Multi-reference edits prepend condition latents; offload keeps
            # L40S headroom that a fully resident BF16 load does not.
            pipe.enable_model_cpu_offload()
            placement = "model-cpu-offload"
        else:
            pipe.to("cuda")
            placement = "cuda"
        vae = getattr(pipe, "vae", None)
        if vae is not None:
            if hasattr(vae, "enable_tiling"):
                vae.enable_tiling()
            if hasattr(vae, "enable_slicing"):
                vae.enable_slicing()
        pipe.set_progress_bar_config(disable=None)
        print(
            f"qwen_image_21 placement={placement} "
            f"gpu_vram={vram / (1024 ** 3):.1f}GiB"
        )
        return pipe

    def ui_config(self) -> dict[str, Any]:
        cfg = super().ui_config()
        cfg["hint"] = (
            "Upload 1–10 images and describe the edit. "
            "Refer to them as <image1>, <image2>, … in upload order."
        )
        cfg["defaults"] = {
            "num_inference_steps": 40,
            "guidance_scale": 1.0,
            "true_cfg_scale": 1.0,
        }
        return cfg

    def infer(self, pipeline: Any, payload: dict[str, Any]) -> Image.Image:
        images = [_condition_image(img) for img in payload_to_images(payload)]
        if not images:
            raise ValueError("Qwen Image 2.1 jobs require at least one input image")
        if len(images) > MAX_IMAGES:
            raise ValueError(
                f"Qwen Image 2.1 accepts at most {MAX_IMAGES} input images"
            )

        true_cfg = float(payload.get("true_cfg_scale", 1.0))
        negative = payload.get("negative_prompt") or ""
        if true_cfg > 1.0 and not str(negative).strip():
            negative = " "

        device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=device).manual_seed(
            int(payload.get("seed", 0))
        )
        tight = _gpu_total_memory() < _RESIDENT_VRAM
        inputs: dict[str, Any] = {
            "image": images if len(images) > 1 else images[0],
            "prompt": payload["prompt"],
            "generator": generator,
            "true_cfg_scale": true_cfg,
            "num_inference_steps": int(payload.get("num_inference_steps", 40)),
            "num_images_per_prompt": int(payload.get("num_images_per_prompt", 1)),
            "output_resolution": _TIGHT_GPU_MAX_SIDE if tight else 2048,
            "use_kv_cache": True,
        }
        if true_cfg > 1.0:
            inputs["negative_prompt"] = negative
        if "height" in payload:
            height = int(payload["height"])
            inputs["height"] = min(height, _TIGHT_GPU_MAX_SIDE) if tight else height
        if "width" in payload:
            width = int(payload["width"])
            inputs["width"] = min(width, _TIGHT_GPU_MAX_SIDE) if tight else width

        with torch.inference_mode():
            out = pipeline(**inputs)
        return out.images[0]
