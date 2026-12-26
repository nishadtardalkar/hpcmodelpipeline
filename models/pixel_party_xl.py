"""Pixel Party XL — SDXL UNet fine-tune for pixel art.

https://huggingface.co/pixelparty/pixel-party-xl

The published repo is a UNet, not a full pipeline. Loading also needs
SDXL base 1.0 and an fp16-safe VAE. The author asks that this model not
be hosted as a public service.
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

HF_ID = "pixelparty/pixel-party-xl"

INFER_DEFAULTS = {
    "num_inference_steps": 25,
    "guidance_scale": 7.0,
    "trigger": ". in pixel art style",
    "negative_prompt": "mixels. amateur. multiple",
}


class PixelPartyXLBackend(ModelBackend):
    id = "pixel_party_xl"
    display_name = "Pixel Party XL"
    hf_id = HF_ID
    category = "text_to_image"
    image_mode = "none"
    output_kind = "image"
    output_mime = "image/png"

    def ui_config(self) -> dict[str, Any]:
        cfg = super().ui_config()
        cfg["hint"] = (
            "SDXL pixel-art UNet. Prompt suffix '. in pixel art style' is added if missing. "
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
            allow_patterns=["config.json", "diffusion_pytorch_model.safetensors", "README.md"],
        )

    def load(self, path: Path) -> Any:
        import torch
        from diffusers import UNet2DConditionModel

        unet = UNet2DConditionModel.from_pretrained(
            str(path.resolve()),
            torch_dtype=torch.float16,
            local_files_only=True,
        )
        return load_sdxl_pipeline(path, unet=unet)

    def infer(self, pipeline: Any, payload: dict[str, Any]) -> Image.Image:
        return infer_sdxl_image(pipeline, payload, INFER_DEFAULTS)
