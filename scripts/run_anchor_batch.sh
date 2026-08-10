#!/usr/bin/env bash
set -euo pipefail

REPOSITORY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/Node10_nvme/iat2/miniconda3/envs/quantum_env/bin/python}"
DATA_DIR="${DATA_DIR:-/essfs10/daicheng/datasets/FAUSTLR}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPOSITORY_ROOT}/results/faust_anchor_0_shapes_0_9_sa}"
SHAPE_IDS="${SHAPE_IDS:-0,1,2,3,4,5,6,7,8,9}"
ANCHOR_ID="${ANCHOR_ID:-0}"
NR_WORST="${NR_WORST:-4}"
STEPS="${STEPS:-1}"
READS="${READS:-8}"
SWEEPS="${SWEEPS:-5}"
SEED="${SEED:-0}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

if [[ ! -d "${DATA_DIR}" ]]; then
  echo "FAUSTLR directory not found: ${DATA_DIR}" >&2
  exit 1
fi

cd "${REPOSITORY_ROOT}"

exec "${PYTHON_BIN}" scripts/match_anchor_batch.py \
  --data-dir "${DATA_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --shape-ids "${SHAPE_IDS}" \
  --anchor-id "${ANCHOR_ID}" \
  --nr-worst "${NR_WORST}" \
  --steps "${STEPS}" \
  --reads "${READS}" \
  --sweeps "${SWEEPS}" \
  --seed "${SEED}"
