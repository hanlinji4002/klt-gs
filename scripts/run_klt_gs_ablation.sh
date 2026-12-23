#!/usr/bin/env bash
# KLT-GS Table 4 Ablation & Full Training Runner (Linux + NVIDIA GPU Server / Colab)
# Usage:
#   bash scripts/run_klt_gs_ablation.sh /path/to/nerf_synthetic/lego lego 0 0.001
# Arguments:
#   $1: Scene source_path (e.g., /content/data/nerf_synthetic/lego)
#   $2: Scene short name (e.g., lego)
#   $3: GPU ID (default: 0)
#   $4: Lambda rate weight (default: 0.001, matching run_shell_blender.py)

set -e

SCENE_PATH=${1:?"Please provide scene source_path as arg 1"}
SCENE_NAME=${2:-"scene"}
GPU_ID=${3:-"0"}
LMBDA=${4:-"0.001"}
MASK_LR_FINAL=$(python3 -c "print(f'{0.00008 * float(${LMBDA}) / 0.001:.8f}')")
LMAP_DIR="${SCENE_PATH}/klt_lmaps"
OUT_ROOT="outputs_klt_gs/${SCENE_NAME}"
COMMON_ARGS="--eval --lod 0 --voxel_size 0.001 --update_init_factor 4 --iterations 30000 --gpu ${GPU_ID} --lmbda ${LMBDA} --mask_lr_final ${MASK_LR_FINAL}"

echo "============================================================"
echo "KLT-GS Reproduction Runner | Scene: ${SCENE_NAME} | GPU: ${GPU_ID} | lmbda: ${LMBDA}"
echo "============================================================"

# 1. Baseline (HAC++)
echo "[1/4] Running Baseline (HAC++)..."
python train.py \
  -s "${SCENE_PATH}" \
  -m "${OUT_ROOT}/01_baseline_hacpp" \
  ${COMMON_ARGS}

# 2. Baseline + DDT only (Dynamic Dimension Truncation)
echo "[2/4] Running Baseline + DDT..."
python train.py \
  -s "${SCENE_PATH}" \
  -m "${OUT_ROOT}/02_baseline_ddt" \
  ${COMMON_ARGS} \
  --enable_ddt \
  --klt_beta 0.1 \
  --klt_alpha 0.2 \
  --klt_lmap_dir "${LMAP_DIR}"

# 3. Baseline + AAP only (Adaptive Anchor Pruning)
echo "[3/4] Running Baseline + AAP..."
python train.py \
  -s "${SCENE_PATH}" \
  -m "${OUT_ROOT}/03_baseline_aap" \
  ${COMMON_ARGS} \
  --enable_aap \
  --klt_beta 0.1 \
  --klt_eta 0.9 \
  --klt_lmap_dir "${LMAP_DIR}"

# 4. Full KLT-GS (Baseline + DDT + AAP)
echo "[4/4] Running Full KLT-GS (DDT + AAP)..."
python train.py \
  -s "${SCENE_PATH}" \
  -m "${OUT_ROOT}/04_klt_gs_full" \
  ${COMMON_ARGS} \
  --use_klt_gs \
  --klt_beta 0.1 \
  --klt_eta 0.9 \
  --klt_alpha 0.2 \
  --klt_lmap_dir "${LMAP_DIR}"

echo "All 4 Table 4 ablation experiments completed! Logs in ${OUT_ROOT}/*/outputs.log"
