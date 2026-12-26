"""Pixel Art XL — SDXL LoRA for pixel art.

https://huggingface.co/nerijs/pixel-art-xl
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from models.base import ModelBackend
from models.hf_utils import snapshot_download_repo
from models.sdxl_common import (
    download_sdxl_runtime,
    infer_sdxl_image,
    load_sdxl_pipeline,
)

HF_ID = "nerijs/pixel-art-xl"
WEIGHT_NAME = "pixel-art-xl.safetensors"

INFER_DEFAULTS = {
    "num_inference_steps": 25,
    "guidance_scale": 7.0,
    "trigger": "",
    "negative_prompt": "3d render, realistic",
}


class PixelArtXLBackend(ModelBackend):
    id = "pixel_art_xl"
    display_name = "Pixel Art XL"
    hf_id = HF_ID
    category = "text_to_image"
    image_mode = "none"
    output_kind = "image"
    output_mime = "image/png"

    def ui_config(self) -> dict[str, Any]:
        cfg = super().ui_config()
        cfg["hint"] = (
            "SDXL pixel-art LoRA. No trigger word required; 'pixel art' in the prompt helps. "
            "Output is downscaled 8x with nearest neighbor (128px from a 1024 canvas)."
        )
        cfg["defaults"]["num_inference_steps"] = INFER_DEFAULTS["num_inference_steps"]
        cfg["defaults"]["guidance_scale"] = INFER_DEFAULTS["guidance_scale"]
        return cfg

    def download(self, dest: Path) -> None:
        download_sdxl_runtime(dest)
        snapshot_download_repo(
            dest,
            HF_ID,
            allow_patterns=[WEIGHT_NAME, "README.md"],
        )

    def load(self, path: Path) -> Any:
        weight = path.resolve() / WEIGHT_NAME
        if not weight.is_file():
            raise FileNotFoundError(
                f"Missing LoRA weights at {weight}. Re-run --download-only."
            )
        pipe = load_sdxl_pipeline(path)
        pipe.load_lora_weights(str(path.resolve()), weight_name=WEIGHT_NAME)
        return pipe

    def infer(self, pipeline: Any, payload: dict[str, Any]) -> Image.Image:
        return infer_sdxl_image(pipeline, payload, INFER_DEFAULTS)
