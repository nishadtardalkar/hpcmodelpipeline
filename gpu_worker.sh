#!/bin/bash
# GPU worker job: submit from the login node, or run the worker inside a Slurm allocation.
#
#   bash gpu_worker.sh <model> <session-key>
#
# Optional environment overrides:
#   GPU_TYPE=l40s|a100|h100|...   (default: l40s)
#   PARTITION=gpu                (default: gpu)
#   TIME_LIMIT=08:00:00
#   MEM=64G                      (flux2_dev default: 160G)
#   PIPELINE_ROOT=./jobs/
#   MODELS_BASE=./models
#   QUANTIZATION=fp8             (flux2_dev only)
#   CONDA_ENV=<name-or-path>
#   VENV=<path-to-venv>

#SBATCH --job-name=hpc-gpu-worker
#SBATCH --output=logs/gpu_worker.%j.out
#SBATCH --error=logs/gpu_worker.%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00

set -euo pipefail

usage() {
  echo "Usage: bash gpu_worker.sh <model> <session-key>" >&2
  echo "Example: bash gpu_worker.sh rd_flow_64 '<session-key>'" >&2
  exit 1
}

if [[ $# -lt 2 ]]; then
  usage
fi

MODEL="$1"
SESSION_KEY="$2"

if [[ -z "${MODEL}" || -z "${SESSION_KEY}" ]]; then
  usage
fi

GPU_TYPE="${GPU_TYPE:-l40s}"
PARTITION="${PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-08:00:00}"
if [[ -z "${MEM:-}" ]]; then
  if [[ "${MODEL}" == "flux2_dev" ]]; then
    MEM=160G
  else
    MEM=64G
  fi
fi
PIPELINE_ROOT="${PIPELINE_ROOT:-./jobs/}"
MODELS_BASE="${MODELS_BASE:-./models}"
QUANTIZATION="${QUANTIZATION:-none}"

# Login node: submit this same script instead of holding an interactive salloc.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  mkdir -p logs
  exec sbatch \
    --partition="${PARTITION}" \
    --gres="gpu:${GPU_TYPE}:1" \
    --time="${TIME_LIMIT}" \
    --mem="${MEM}" \
    --qos="short_gpu" \
    --output="logs/gpu_worker.${MODEL}.%j.out" \
    --error="logs/gpu_worker.${MODEL}.%j.err" \
    --export=ALL \
    "$0" "${MODEL}" "${SESSION_KEY}"
fi

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "${ROOT}"

if command -v module >/dev/null 2>&1; then
  module load cuda || true
fi

if [[ -n "${CONDA_ENV:-}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    eval "$(conda shell.bash hook)"
    conda activate "${CONDA_ENV}"
  elif [[ -f "${CONDA_ENV}/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${CONDA_ENV}/bin/activate"
  else
    echo "CONDA_ENV is set but conda/activate was not found." >&2
    exit 1
  fi
elif [[ -n "${VENV:-}" ]]; then
  # shellcheck disable=SC1091
  source "${VENV}/bin/activate"
fi

echo "GPU worker job ${SLURM_JOB_ID} on $(hostname)"
echo "model=${MODEL} pipeline_root=${PIPELINE_ROOT} models_base=${MODELS_BASE} quantization=${QUANTIZATION}"
nvidia-smi || true

exec python inference.py \
  --model "${MODEL}" \
  --session-key "${SESSION_KEY}" \
  --pipeline-root "${PIPELINE_ROOT}" \
  --models-base "${MODELS_BASE}" \
  --quantization "${QUANTIZATION}"
