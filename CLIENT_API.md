# HPCModelPipeline — Client API Spec

Hand this document to another model (or developer) to implement scripts that submit jobs to this pipeline. It is the contract for HTTP + encryption; server ops are out of scope except where they affect clients.

---

## 1. What this system is

Encrypted GPU inference gateway:

1. **Client** builds a JSON job payload, AES-256-GCM-encrypts it, POSTs raw bytes.
2. **Login node** (`login_node_server.py`) stores ciphertext only — never decrypts.
3. **GPU worker** (`inference.py`) decrypts, runs one model, writes an encrypted result.
4. **Client** polls status, downloads ciphertext, decrypts locally.

There is **no HTTP auth**, no API keys, no OpenAPI. Access control is: reach the login node (usually via SSH tunnel) + share the **session key**.

Default base URL: `http://127.0.0.1:8080`  
Max body size: **200 MB**

---

## 2. Prerequisites for a client script

| Need | Source |
|------|--------|
| Base URL | Tunnel / host where login node runs |
| Session key | Printed once when login node starts (base64 of 32 random bytes) |
| Matching GPU worker | A worker must be running with `--model <same id>` and the **same** `--session-key` |

If the session key is wrong, submit still returns a `job_id` (login node is blind); the job later fails on the worker, or decryption of the result fails client-side.

Reuse crypto from this repo when writing Python clients:

- `job_crypto.py` — `parse_session_key`, `pack_job_envelope`, `unpack_output_png`
- Reference UI: `templates/index.html` (Web Crypto, same envelope format)

---

## 3. Encryption contract (mandatory)

### Session key

- Format: base64 string
- Decoded length: **exactly 32 bytes**
- Cipher: **AES-256-GCM**, no AAD (`associated_data=None`)

### Job envelope (client → `/api/submit`)

```
JOB_MAGIC (8 bytes) || nonce (12 bytes) || ciphertext
```

- `JOB_MAGIC = b"HPCENC02"` (ASCII, 8 bytes)
- Plaintext = UTF-8 JSON of the job payload (see §5)
- Ciphertext = AES-GCM encrypt of plaintext (includes 16-byte GCM tag at end, as usual)

### Output envelope (`/api/result` → client)

```
OUT_MAGIC (8 bytes) || nonce (12 bytes) || ciphertext
```

- `OUT_MAGIC = b"HPCOUT01"` (ASCII, 8 bytes)
- Decrypted plaintext = **raw output bytes** (PNG / WAV / GLB / UTF-8 text) — **not** JSON
- Function names `pack_output_png` / `unpack_output_png` are historical; they work for any bytes

### Python packing (canonical)

```python
from job_crypto import parse_session_key, pack_job_envelope, unpack_output_png

key = parse_session_key(SESSION_KEY_B64)
blob = pack_job_envelope(key, payload_dict)   # POST this as body
# ...
raw = unpack_output_png(key, result_bytes)    # PNG/WAV/GLB/text bytes
```

### Minimal Python crypto without importing the repo

```python
import base64, json, os
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

JOB_MAGIC, OUT_MAGIC, NONCE_LEN = b"HPCENC02", b"HPCOUT01", 12

def parse_key(b64: str) -> bytes:
    raw = base64.b64decode(b64.strip(), validate=True)
    if len(raw) != 32:
        raise ValueError("key must be 32 bytes")
    return raw

def pack_job(key: bytes, payload: dict) -> bytes:
    nonce = os.urandom(NONCE_LEN)
    ct = AESGCM(key).encrypt(nonce, json.dumps(payload).encode(), None)
    return JOB_MAGIC + nonce + ct

def unpack_out(key: bytes, blob: bytes) -> bytes:
    assert blob[:8] == OUT_MAGIC
    nonce, ct = blob[8:20], blob[20:]
    return AESGCM(key).decrypt(nonce, ct, None)
```

---

## 4. HTTP API

All JSON responses use standard Flask `jsonify`. Submit/result bodies are **binary**.

### `GET /api/models`

List registered backends and UI/defaults hints.

**Response `200`:**

```json
{
  "models": [
    {
      "id": "qwen_edit_2511",
      "display_name": "Qwen Image Edit 2511",
      "category": "image_edit",
      "requires_images": true,
      "image_mode": "required",
      "requires_mesh": false,
      "output_kind": "image",
      "output_mime": "image/png",
      "ui": {
        "hint": "...",
        "show_negative_prompt": true,
        "show_true_cfg": true,
        "show_audio_duration": false,
        "show_resolution": false,
        "show_mesh": false,
        "image_mode": "required",
        "requires_mesh": false,
        "defaults": {
          "num_inference_steps": 40,
          "guidance_scale": 1.0,
          "true_cfg_scale": 4.0
        }
      },
      "default_path": "models/qwen_edit_2511",
      "hf_id": "Qwen/Qwen-Image-Edit-2511"
    }
  ]
}
```

**Client rule:** Prefer `ui.defaults` and `image_mode` / `requires_mesh` from this endpoint over hardcoding.

---

### `POST /api/submit`

Submit an encrypted job blob.

| Item | Value |
|------|--------|
| Content-Type | `application/octet-stream` |
| Body | Raw `HPCENC02` envelope bytes (not JSON, not multipart) |

**Success `200`:**

```json
{ "job_id": "<32 hex chars>", "status": "queued" }
```

`job_id` is `uuid.uuid4().hex` (32 lowercase hex chars, no dashes).

**Error `400`:**

```json
{ "error": "Empty encrypted payload." }
```

Login node does **not** validate ciphertext or payload fields.

---

### `GET /api/status/<job_id>`

**Success `200`:** contents of `status.json` (see §6).

**Error `404`:**

```json
{ "error": "Job not found." }
```

---

### `GET /api/result/<job_id>`

Variant `0` (also the only file when `variants` is 1).

**Success `200`:**

- Body: raw `HPCOUT01` envelope bytes
- `Content-Type: application/octet-stream`
- `Content-Disposition: attachment; filename="{job_id}.output.enc"`

**Error `404`:**

```json
{ "error": "Result not ready." }
```

Only request after status is `done`.

### `GET /api/result/<job_id>/<variant>`

Same envelope as above for variant index `0 .. variants-1`. Index `0` is identical to `GET /api/result/<job_id>`.

---

### Other

- `GET /` — HTML UI (not needed for scripts)
- No cancel, webhook, or websocket APIs
- No CORS customization; scripts should hit the tunneled localhost URL

---

## 5. Decrypted job payload (JSON before encryption)

### Common fields

| Field | Type | Required | Notes |
|-------|------|----------|--------|
| `model` | string | **yes** | Must equal a registered id **and** the worker's `--model` |
| `prompt` | string | usually yes | Optional only for `mesh_texture` |
| `negative_prompt` | string | no | Empty → backend-specific default |
| `seed` | int | no | default `0`; first variant seed |
| `variants` | int | no | default `1`; range `1–8`. Worker reruns with seeds `seed .. seed+variants-1` |
| `guidance_scale` | float | no | |
| `true_cfg_scale` | float | no | Qwen edit models |
| `num_images_per_prompt` | int | no | default `1` |
| `images` | array | per `image_mode` | see below |
| `audio_duration_s` | float | audio models | seconds |
| `resolution` | int | TRELLIS | `512`, `1024`, or `1536` |
| `texture_size` | int | paint | typically `2048` or `4096` |
| `width` / `height` | int | pixel-art SDXL | default `1024`; clamped 256–1536, multiples of 8 |
| `pixel_downscale` | bool | pixel-art SDXL | default `true`; 8× nearest-neighbor shrink |
| `pixel_downscale_factor` | int | pixel-art SDXL | default `8` |
| `mesh` | object | Hunyuan paint | see below |

### `images[]` entry

```json
{ "data_b64": "<base64 of file bytes>", "mime": "image/png" }
```

- `image_mode: "required"` → send 1–2 images (UI enforces this)
- `image_mode: "optional"` → 0–2 images (e.g. FLUX img2img if present)
- `image_mode: "none"` → `[]` or omit

### `mesh` object (when `requires_mesh`)

```json
{
  "data_b64": "<base64>",
  "mime": "application/octet-stream",
  "filename": "mesh.glb"
}
```

Acceptable mesh inputs: GLB / GLTF / OBJ (as used by UI).

---

## 6. Job lifecycle and status JSON

```
queued → processing → done | failed
```

Poll `GET /api/status/{job_id}` every ~2 seconds (UI default).

### `queued` (login node)

```json
{ "job_id": "...", "status": "queued" }
```

### `processing` (worker claimed job)

```json
{ "job_id": "...", "status": "processing" }
```

### `done`

```json
{
  "job_id": "...",
  "status": "done",
  "output_kind": "image|audio|model3d|text",
  "output_mime": "image/png|audio/wav|model/gltf-binary|...",
  "variants": 4,
  "seeds": [0, 1, 2, 3]
}
```

Then fetch each variant: `GET /api/result/{job_id}` for index 0, and `GET /api/result/{job_id}/{i}` for `i = 1 .. variants-1`. Decrypt each blob → interpret by `output_kind` / `output_mime`.

| `output_kind` | Decrypted bytes |
|---------------|-----------------|
| `image` | PNG file bytes |
| `audio` | WAV file bytes |
| `model3d` | GLB (gltf-binary) bytes |
| `text` | UTF-8 text |

### `failed`

```json
{
  "job_id": "...",
  "status": "failed",
  "error": "<ExceptionType: message, max 2000 chars>"
}
```

Common failure: `Job model 'x' does not match worker --model 'y'` — no worker for that model is running, or wrong worker picked it up.

**Stuck in `queued`:** no worker is polling, or workers are for other models (mismatched jobs fail when a wrong worker claims them; if no worker claims them they sit in pending forever).

---

## 7. Registered models (payload cheat sheet)

Use `/api/models` at runtime; this table is for offline script authoring.

| `model` id | Category | Images | Mesh | Output | Recommended defaults |
|------------|----------|--------|------|--------|----------------------|
| `qwen_edit_2511` | image_edit | required | no | PNG | steps=40, guidance=1, true_cfg=4 |
| `flux2_dev` | text_to_image | optional | no | PNG | steps=28, guidance=4 |
| `pixel_party_xl` | text_to_image | none | no | PNG | steps=25, guidance=7; auto-appends `. in pixel art style`; 1024 canvas then 8× nearest downscale |
| `pixel_art_xl` | text_to_image | none | no | PNG | steps=25, guidance=7; 1024 canvas then 8× nearest downscale |
| `pixel_perfect_pony_sdxl` | text_to_image | none | no | PNG | steps=25, guidance=7; auto-appends `PXLART`; 1024 canvas then 8× nearest downscale |
| `trellis2_4b` | image_to_3d | required | no | GLB | `resolution` ∈ {512,1024,1536}, default 1024 |
| `hunyuan3d_paintpbr` | mesh_texture | required | **required** | GLB | `texture_size` default 4096; prompt optional |
| `ace_step_15` | text_to_audio | none | no | WAV | steps=8; UI default duration 60s (**note:** duration is read but not currently passed into the ACE pipeline call) |
| `stable_audio_open` | text_to_audio | none | no | WAV | steps=100, guidance=7; `audio_duration_s` clamped to **1–47** |

---

## 8. Example payloads (plaintext JSON)

### Image edit

```json
{
  "model": "qwen_edit_2511",
  "prompt": "make the sky sunset orange",
  "negative_prompt": "",
  "seed": 42,
  "num_inference_steps": 40,
  "guidance_scale": 1.0,
  "true_cfg_scale": 4.0,
  "num_images_per_prompt": 1,
  "images": [
    { "data_b64": "<...>", "mime": "image/jpeg" }
  ]
}
```

### Pixel-art SDXL

Optional fields: `width`, `height` (default 1024, clamped 256–1536, multiples of 8), `pixel_downscale` (default true), `pixel_downscale_factor` (default 8).

```json
{
  "model": "pixel_art_xl",
  "prompt": "pixel art planet icon, top-down rocky world",
  "negative_prompt": "",
  "seed": 0,
  "num_inference_steps": 25,
  "guidance_scale": 7.0,
  "true_cfg_scale": 1.0,
  "num_images_per_prompt": 1,
  "images": [],
  "width": 1024,
  "height": 1024,
  "pixel_downscale": true
}
```

### Text-to-image / optional img2img (FLUX)

```json
{
  "model": "flux2_dev",
  "prompt": "a red fox in snow",
  "negative_prompt": "",
  "seed": 0,
  "num_inference_steps": 28,
  "guidance_scale": 4.0,
  "true_cfg_scale": 1.0,
  "num_images_per_prompt": 1,
  "images": []
}
```

### Image-to-3D (TRELLIS)

```json
{
  "model": "trellis2_4b",
  "prompt": "generate mesh",
  "seed": 0,
  "num_inference_steps": 50,
  "guidance_scale": 1.0,
  "true_cfg_scale": 1.0,
  "num_images_per_prompt": 1,
  "images": [{ "data_b64": "<...>", "mime": "image/png" }],
  "resolution": 1024
}
```

### Mesh paint

```json
{
  "model": "hunyuan3d_paintpbr",
  "prompt": "weathered bronze",
  "negative_prompt": "",
  "seed": 0,
  "num_inference_steps": 50,
  "guidance_scale": 1.0,
  "true_cfg_scale": 1.0,
  "num_images_per_prompt": 1,
  "images": [{ "data_b64": "<ref>", "mime": "image/png" }],
  "texture_size": 4096,
  "mesh": {
    "data_b64": "<glb bytes>",
    "mime": "model/gltf-binary",
    "filename": "mesh.glb"
  }
}
```

### Text-to-audio

```json
{
  "model": "stable_audio_open",
  "prompt": "rain on a tin roof",
  "negative_prompt": "Low quality.",
  "seed": 0,
  "num_inference_steps": 100,
  "guidance_scale": 7.0,
  "true_cfg_scale": 1.0,
  "num_images_per_prompt": 1,
  "images": [],
  "audio_duration_s": 30
}
```

---

## 9. Canonical client algorithm

```
1. SESSION_KEY = <base64 from login-node console>
2. BASE = http://127.0.0.1:8080   # or tunneled URL
3. GET BASE/api/models → pick model id; copy ui.defaults
4. Build payload dict (embed binaries as base64 in images/mesh)
5. blob = AES-GCM pack with JOB_MAGIC (see §3)
6. POST BASE/api/submit
     Content-Type: application/octet-stream
     body = blob
   → { job_id, status: "queued" }
7. Loop every 2s:
     GET BASE/api/status/{job_id}
     if status == "failed": raise with error
     if status == "done": break
8. Read variants from status (default 1)
9. For i in 0 .. variants-1:
     GET BASE/api/result/{job_id}      if i == 0
     GET BASE/api/result/{job_id}/{i}  otherwise
     raw = AES-GCM unpack with OUT_MAGIC
     Save raw using output_mime / output_kind
     (e.g. .png, .wav, .glb)
```

### Minimal `requests` sketch

```python
import base64, time, requests
from job_crypto import parse_session_key, pack_job_envelope, unpack_output_png

BASE = "http://127.0.0.1:8080"
KEY = parse_session_key("PASTE_SESSION_KEY_HERE")

with open("input.png", "rb") as f:
    img_b64 = base64.b64encode(f.read()).decode("ascii")

payload = {
    "model": "qwen_edit_2511",
    "prompt": "remove the background",
    "negative_prompt": "",
    "seed": 0,
    "variants": 1,
    "num_inference_steps": 40,
    "guidance_scale": 1.0,
    "true_cfg_scale": 4.0,
    "num_images_per_prompt": 1,
    "images": [{"data_b64": img_b64, "mime": "image/png"}],
}

r = requests.post(
    f"{BASE}/api/submit",
    data=pack_job_envelope(KEY, payload),
    headers={"Content-Type": "application/octet-stream"},
    timeout=120,
)
r.raise_for_status()
job_id = r.json()["job_id"]

while True:
    st = requests.get(f"{BASE}/api/status/{job_id}", timeout=30).json()
    if st.get("status") == "done":
        break
    if st.get("status") == "failed":
        raise RuntimeError(st.get("error"))
    time.sleep(2)

count = int(st.get("variants") or 1)
for i in range(count):
    path = f"{BASE}/api/result/{job_id}" if i == 0 else f"{BASE}/api/result/{job_id}/{i}"
    enc = requests.get(path, timeout=120).content
    png = unpack_output_png(KEY, enc)
    open(f"out_{i}.png", "wb").write(png)
```

Dependencies for that sketch: `requests`, `cryptography` (and `job_crypto.py` + its `Pillow` import if you import the module as-is; the standalone crypto snippet in §3 avoids Pillow).

---

## 10. Hard constraints / pitfalls

1. **Submit body must be binary ciphertext**, never plaintext JSON.
2. **`model` must match a live worker's `--model`**, or the job fails (or never runs).
3. **Same session key** on client and every GPU worker for that login-node session.
4. Login node **cannot** check encryption; bad keys fail late (`failed` status or decrypt error).
5. Result plaintext is **raw media bytes**, not a JSON wrapper.
6. One worker process loads **one** model; run multiple workers for multiple models.
7. No job cancellation API.
8. Ensure images/mesh base64 is of **raw file bytes**, not data-URLs (no `data:image/png;base64,` prefix).

---

## 11. Source of truth in this repo

| File | Role |
|------|------|
| `login_node_server.py` | HTTP routes |
| `job_crypto.py` | Envelope format |
| `templates/index.html` | Canonical client behavior |
| `inference.py` | Worker status writes + output packing |
| `models/registry.py` | Model ids |
| `models/base.py` | `public_spec` / category UI defaults |
| `models/*.py` | Per-model payload field consumption |

When in doubt, match `templates/index.html` payload shape and `job_crypto.py` byte layout.
