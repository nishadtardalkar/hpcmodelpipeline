# HPC Encrypted Model Pipeline

Encrypted GPU inference: browser encrypts jobs; login node stores ciphertext; GPU worker decrypts, runs the selected model, encrypts results.

## Architecture

```
models/
  base.py              # ModelBackend interface
  registry.py          # register backends, list_models()
  qwen_image_21.py     # official Qwen-Image-2.1
  flux2_dev.py         # FLUX.2 Dev
  trellis2_4b.py       # TRELLIS.2 4B image-to-3D
  hunyuan3d_paint.py   # Hunyuan3D Paint PBR
  ace_step.py          # ACE-Step 1.5 text-to-music
  stable_audio.py      # Stable Audio Open 1.0
  rd_flow_64.py        # RD Flow 64 native 64x64 pixel art
vendor/rdflow/         # RD Flow 64 inference code (MIT)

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
| `qwen_image_21` | Qwen Image 2.1 | Required (1–10) | `./models/qwen_image_21` |
| `flux2_dev` | FLUX.2 Dev | Optional (0–2) | `./models/flux2_dev` |
| `rd_flow_64` | RD Flow 64 | None | `./models/rd_flow_64` |
| `trellis2_4b` | TRELLIS.2 4B | Required (1) | `./models/trellis2_4b` |
| `hunyuan3d_paintpbr` | Hunyuan3D Paint PBR | Required + mesh | `./models/hunyuan3d_paintpbr` |
| `ace_step_15` | ACE-Step 1.5 | None | `./models/ace_step_15` |
| `stable_audio_open` | Stable Audio Open 1.0 | None | `./models/stable_audio_open` |

Weights:

- [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1)
- [black-forest-labs/FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev)
- [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B)
- [tencent/Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) (`hunyuan3d-paintpbr-v2-1`)
- [ACE-Step/Ace-Step1.5](https://huggingface.co/ACE-Step/Ace-Step1.5)
- [stabilityai/stable-audio-open-1.0](https://huggingface.co/stabilityai/stable-audio-open-1.0)
- [Retro-Diffusion/rd-flow-64](https://huggingface.co/Retro-Diffusion/rd-flow-64)

Official models download the full HF snapshot into `./models/<model_id>`.

RD Flow 64 draws native 64×64 RGBA pixel art with its own palette. It is trained on long captions (about 120–200 words) and caps prompts at 512 tokens. Defaults are **16 steps** and **guidance = 4**. Optional payload fields: `transparent` (default `true`) and `palette` (hex colours). The drawing-model weights are **non-commercial**; generated images may be used commercially, and must not be used to train other models.

Qwen Image 2.1 defaults to **40 steps** and **true CFG = 1** (Qwen samples this model without guidance). Pass a negative prompt with **true CFG > 1** to turn classifier-free guidance on. Refer to inputs in the prompt as `<image1>`, `<image2>`, and so on. L40S / 48 GB-class cards run the pipeline with model CPU offload and cap output at **1024** on the long side derived by Diffusers. Weights are under the **Qwen Research License** (non-commercial). FLUX.2 Dev defaults to **28 steps** and **guidance = 4**.

FLUX.2 Dev can load in BF16 (default) or FP8. FP8 is a **worker load option**, not a job payload field: start the FLUX worker with `--quantization fp8` or `--fp8`. Jobs still use model id `flux2_dev`. FP8 quantizes the transformer and Mistral text encoder with TorchAO; the VAE stays BF16. L40S / H100 (`compute capability >= 8.9`) use dynamic FP8 activations and weights. Older GPUs such as A100 use FP8 weight-only. Install `torchao` from `requirements-gpu.txt`.

The worker places FLUX.2 from measured component sizes and a live CUDA probe. Cards that can hold the transformer, text encoder, and VAE together keep the full pipeline on the GPU. 80 GB-class cards use model CPU offload. A 44.4 GiB L40S keeps a BF16 Mistral encoder on CPU and encodes the prompt there, while the FP8 transformer stays on the GPU. TorchAO FP8 encoder offload left **14.5 GiB** on the card after encoding, so that encoder is not used on L40S. The transformer is also parked for VAE encode/decode, including image-edit conditioning. Output is capped at **1024×1024** on that card. The transformer is group-offloaded when a resident copy would leave less than **8 GiB** for activations. Model CPU offload is not used on L40S. Offload and the BF16 encoder keep weights in host RAM; request about **160G** for FLUX.2 Dev.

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

**Qwen Image 2.1:**

```bash
python inference.py --download-only --model qwen_image_21
# saves to ./models/qwen_image_21
```

**FLUX.2 Dev:**

```bash
python inference.py --download-only --model flux2_dev
# saves to ./models/flux2_dev
```

**RD Flow 64:**

```bash
python inference.py --download-only --model rd_flow_64
# saves to ./models/rd_flow_64
```

Custom base directory:

```bash
python inference.py --download-only --model qwen_image_21 \
  --models-base /path/to/weights
```

### 3) GPU worker

Start one worker per model (same session key, matching `--model` in UI). From the login node, submit the batch job instead of `salloc` + `python inference.py`:

```bash
bash gpu_worker.sh rd_flow_64 "<key>"
bash gpu_worker.sh qwen_image_21 "<key>"
bash gpu_worker.sh flux2_dev "<key>"
```

The script submits itself with `sbatch` (`--partition=gpu --gres=gpu:l40s:1 --mem=64G` by default, **160G** for `flux2_dev`) and then runs:

```bash
python inference.py --model <model> --session-key "<key>" --pipeline-root ./jobs/
```

Override the GPU type when needed:

```bash
GPU_TYPE=a100 bash gpu_worker.sh flux2_dev "<key>"
```

Load FLUX.2 Dev in FP8:

```bash
QUANTIZATION=fp8 bash gpu_worker.sh flux2_dev "<key>"
python inference.py --model flux2_dev --quantization fp8 --session-key "<key>" --pipeline-root ./jobs/
```

Logs go to `logs/gpu_worker.<model>.<jobid>.out`. Interactive fallback:

```bash
python inference.py --model qwen_image_21 --session-key "<key>" --pipeline-root ./jobs/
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
