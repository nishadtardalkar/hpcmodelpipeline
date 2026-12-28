"""RD Flow 64 — native 64x64 pixel art with palette and transparency.

Weights: https://huggingface.co/Retro-Diffusion/rd-flow-64
Inference code: https://github.com/Retro-Diffusion/rd-flow-64

The drawing-model weights are non-commercial. Generated images may be used
commercially; do not train other models on those outputs.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from PIL import Image

from models.base import ModelBackend
from models.hf_utils import snapshot_download_repo

HF_ID = "Retro-Diffusion/rd-flow-64"
WEIGHTS_NAME = "rd-flow-64.safetensors"
VENDOR_ROOT = Path(__file__).resolve().parents[1] / "vendor"

INFER_DEFAULTS = {
    "num_inference_steps": 16,
    "guidance_scale": 4.0,
}


def _ensure_rdflow_on_path() -> None:
    vendor = str(VENDOR_ROOT)
    if vendor not in sys.path:
        sys.path.insert(0, vendor)


def _require_local_weights(path: Path) -> tuple[Path, Path]:
    root = path.resolve()
    weights = root / WEIGHTS_NAME
    text_dir = root / "text_encoder"
    if not weights.is_file():
        raise FileNotFoundError(
            f"Missing RD Flow 64 weights at {weights}. Re-run --download-only."
        )
    if not (text_dir / "config.json").is_file():
        raise FileNotFoundError(
            f"Missing RD Flow 64 prompt reader at {text_dir}. Re-run --download-only."
        )
    return weights, text_dir


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _palette_from_payload(payload: dict[str, Any]) -> list[str] | None:
    raw = payload.get("palette")
    if raw in (None, "", []):
        return None
    if isinstance(raw, str):
        colours = [part.strip() for part in raw.split(",") if part.strip()]
        return colours or None
    if isinstance(raw, (list, tuple)):
        colours = [str(part).strip() for part in raw if str(part).strip()]
        return colours or None
    raise ValueError("palette must be a list of hex colours or a comma-separated string")


class RdFlow64Backend(ModelBackend):
    id = "rd_flow_64"
    display_name = "RD Flow 64"
    hf_id = HF_ID
    category = "text_to_image"
    image_mode = "none"
    output_kind = "image"
    output_mime = "image/png"

    def ui_config(self) -> dict[str, Any]:
        cfg = super().ui_config()
        cfg["hint"] = (
            "Native 64x64 pixel art with a real palette and transparency. "
            "Write a long caption (about 120–200 words); prompts are capped at 512 tokens. "
            "Weights are non-commercial; generated images are yours to use."
        )
        cfg["show_negative_prompt"] = False
        cfg["defaults"]["num_inference_steps"] = INFER_DEFAULTS["num_inference_steps"]
        cfg["defaults"]["guidance_scale"] = INFER_DEFAULTS["guidance_scale"]
        return cfg

    def download(self, dest: Path) -> None:
        snapshot_download_repo(
            dest,
            HF_ID,
            ignore_patterns=["samples/**", "samples/*"],
        )
        _require_local_weights(dest)

    def load(self, path: Path) -> Any:
        weights, text_dir = _require_local_weights(path)
        _ensure_rdflow_on_path()
        from rdflow.pipeline import Pipeline
        from rdflow.text import set_local_text_dir

        set_local_text_dir(text_dir)
        pipe = Pipeline.load(str(weights), model_device="cuda")
        return pipe

    def infer(self, pipeline: Any, payload: dict[str, Any]) -> Image.Image:
        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("RD Flow 64 jobs require a prompt")
        images = pipeline(
            prompt,
            n=1,
            seed=int(payload.get("seed", 0)),
            transparent=_as_bool(payload.get("transparent"), True),
            palette=_palette_from_payload(payload),
            steps=int(
                payload.get("num_inference_steps", INFER_DEFAULTS["num_inference_steps"])
            ),
            guidance=float(
                payload.get("guidance_scale", INFER_DEFAULTS["guidance_scale"])
            ),
        )
        return images[0]
