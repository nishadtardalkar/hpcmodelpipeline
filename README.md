# HPC Encrypted Model Pipeline

Encrypted GPU inference: browser encrypts jobs; login node stores ciphertext; GPU worker decrypts, runs the selected model, encrypts results.

## Architecture

```
models/
  base.py              # ModelBackend interface
  registry.py          # register backends, list_models()
  qwen_edit_2511.py    # official Qwen Image Edit 2511
  flux2_dev.py         # FLUX.2 Dev
  trellis2_4b.py       # TRELLIS.2 4B image-to-3D
  hunyuan3d_paint.py   # Hunyuan3D Paint PBR
  ace_step.py          # ACE-Step 1.5 text-to-music
  stable_audio.py      # Stable Audio Open 1.0
  sdxl_common.py       # shared SDXL base + fp16 VAE for pixel models
  pixel_party_xl.py    # Pixel Party XL (SDXL UNet)
  pixel_art_xl.py      # Pixel Art XL (SDXL LoRA)
  pixel_perfect_pony_sdxl.py  # Pixel Perfect Pony/SDXL LoRA

inference.py           # GPU worker CLI (--model, --session-key, …)
gpu_worker.sh          # Slurm GPU job: bash gpu_worker.sh <model> <session-key>
login_node_server.py   # blind gateway + /api/models
job_crypto.py          # AES-GCM envelopes
templates/index.html   # model picker + encrypt in browser
```

| Component | Role |
|-----------|------|
| **Browser** | Pick model, encrypt payload (includes `model` id and `variants`) |
| **Login node** | Store `.job.enc`, serve model list |
| **GPU worker** | `--model` must match job; one backend loaded per process |

## Models

| ID | Name | Images | Default path |
|----|------|--------|--------------|
| `qwen_edit_2511` | Qwen Image Edit 2511 | Required (1–2) | `./models/qwen_edit_2511` |
| `flux2_dev` | FLUX.2 Dev | Optional (0–2) | `./models/flux2_dev` |
| `pixel_party_xl` | Pixel Party XL | None | `./models/pixel_party_xl` |
| `pixel_art_xl` | Pixel Art XL | None | `./models/pixel_art_xl` |
| `pixel_perfect_pony_sdxl` | Pixel Perfect Pony SDXL | None | `./models/pixel_perfect_pony_sdxl` |
| `trellis2_4b` | TRELLIS.2 4B | Required (1) | `./models/trellis2_4b` |
| `hunyuan3d_paintpbr` | Hunyuan3D Paint PBR | Required + mesh | `./models/hunyuan3d_paintpbr` |
| `ace_step_15` | ACE-Step 1.5 | None | `./models/ace_step_15` |
| `stable_audio_open` | Stable Audio Open 1.0 | None | `./models/stable_audio_open` |

Weights:

- [Qwen/Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
- [black-forest-labs/FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev)
- [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B)
- [tencent/Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) (`hunyuan3d-paintpbr-v2-1`)
- [ACE-Step/Ace-Step1.5](https://huggingface.co/ACE-Step/Ace-Step1.5)
- [stabilityai/stable-audio-open-1.0](https://huggingface.co/stabilityai/stable-audio-open-1.0)
- [pixelparty/pixel-party-xl](https://huggingface.co/pixelparty/pixel-party-xl)
- [nerijs/pixel-art-xl](https://huggingface.co/nerijs/pixel-art-xl)
- [Tech-Meld/pixel-perfect-pony-sdxl](https://huggingface.co/Tech-Meld/pixel-perfect-pony-sdxl)

Official models download the full HF snapshot into `./models/<model_id>`.

Pixel-art models also download shared SDXL runtime weights into `./models/_sdxl_pixel_shared` (`stabilityai/stable-diffusion-xl-base-1.0` fp16 + `madebyollin/sdxl-vae-fp16-fix`). Pixel Party XL is a UNet fine-tune; the other two are LoRAs. Generated 1024 canvases are downscaled 8× with nearest neighbor unless the job sets `pixel_downscale` to false. Pixel Party XL’s author asks that the model not be hosted as a public service.

Qwen Image Edit 2511 defaults to **40 steps** and **true CFG = 4**. FLUX.2 Dev defaults to **28 steps** and **guidance = 4**. Pixel-art SDXL models default to **25 steps** and **guidance = 7**.

Paths are `<models-base>/<model_id>` (default base: `./models`). Override with `--models-base`, `--model-path`, or `--download-path`.

List models: `python inference.py --list-models`

## Quick start

### 1) Login node

```bash
python login_node_server.py --pipeline-root ./jobs/
```

Copy the printed **session key**.

SSH tunnel from laptop:

```bash
ssh -L 8080:localhost:8080 <user>@<login-node>
```

Open `http://localhost:8080`, paste session key, choose a model, submit a job.

### 2) Download weights (internet node, no CUDA)

**Qwen Image Edit 2511:**

```bash
python inference.py --download-only --model qwen_edit_2511
# saves to ./models/qwen_edit_2511
```

**FLUX.2 Dev:**

```bash
python inference.py --download-only --model flux2_dev
# saves to ./models/flux2_dev
```

**Pixel-art SDXL models** (also fills `./models/_sdxl_pixel_shared` on first download):

```bash
python inference.py --download-only --model pixel_party_xl
python inference.py --download-only --model pixel_art_xl
python inference.py --download-only --model pixel_perfect_pony_sdxl
```

Custom base directory:

```bash
python inference.py --download-only --model qwen_edit_2511 \
  --models-base /path/to/weights
```

### 3) GPU worker

Start one worker per model (same session key, matching `--model` in UI). From the login node, submit the batch job instead of `salloc` + `python inference.py`:

```bash
bash gpu_worker.sh pixel_art_xl "<key>"
bash gpu_worker.sh qwen_edit_2511 "<key>"
bash gpu_worker.sh flux2_dev "<key>"
```

The script submits itself with `sbatch` (`--partition=gpu --gres=gpu:l40s:1` by default) and then runs:

```bash
python inference.py --model <model> --session-key "<key>" --pipeline-root ./jobs/
```

Override the GPU type when needed:

```bash
GPU_TYPE=a100 bash gpu_worker.sh flux2_dev "<key>"
```

Logs go to `logs/gpu_worker.<model>.<jobid>.out`. Interactive fallback:

```bash
python inference.py --model qwen_edit_2511 --session-key "<key>" --pipeline-root ./jobs/
```

## Adding a model

1. Subclass `ModelBackend` in `models/your_model.py`
2. Register in `models/registry.py`
3. UI picks it up via `/api/models` automatically

## Security

- Prompts and images encrypted before upload (`HPCENC02` envelope)
- Login node never decrypts
- GPU sees plaintext only in RAM during inference
- Session key: copy from login console to browser + GPU `--session-key`
