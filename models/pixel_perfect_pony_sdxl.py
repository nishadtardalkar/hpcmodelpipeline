"""Pixel Perfect Pony/SDXL — pixel-art LoRA.

https://huggingface.co/Tech-Meld/pixel-perfect-pony-sdxl

Works with SDXL or Pony. This backend attaches the LoRA to SDXL base 1.0.
Trigger word: PXLART.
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

HF_ID = "Tech-Meld/pixel-perfect-pony-sdxl"
WEIGHT_NAME = "Pixel_Perfect___Pony__SDXL_-000016.safetensors"

INFER_DEFAULTS = {
    "num_inference_steps": 25,
    "guidance_scale": 7.0,
    "trigger": "PXLART",
    "negative_prompt": "simplified, abstract, unrealistic, impressionistic",
}


class PixelPerfectPonySdxlBackend(ModelBackend):
    id = "pixel_perfect_pony_sdxl"
    display_name = "Pixel Perfect Pony SDXL"
    hf_id = HF_ID
    category = "text_to_image"
    image_mode = "none"
    output_kind = "image"
    output_mime = "image/png"

    def ui_config(self) -> dict[str, Any]:
        cfg = super().ui_config()
        cfg["hint"] = (
            "SDXL/Pony pixel-art LoRA on SDXL base. Trigger 'PXLART' is added if missing. "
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
