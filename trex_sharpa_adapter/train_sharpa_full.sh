#!/usr/bin/env bash
# Eight-GPU full-parameter post-training entry point (RTX PRO 5000 72GB ready).
# Defaults to a 20-batch smoke run exercising production batch/grad-accum/GC settings.
# Install both install_adapter.py and install_lora.py first; rank 0 disables LoRA.
#
# Recommended full run override example (run inside tmux with tee log):
#   N_EPOCHS=10 MAX_TRAIN_BATCHES=0 TRAIN_BSZ=4 GRAD_ACCUM=4 \
#   LEARNING_RATE=1e-4 WARMUP_RATES=0.03 SAVE_FREQ=1 MAX_CKPTS=12 \
#   VAL_FREQ=200 MAX_VAL_BATCHES=20 RGB_AUG_STRENGTH=0.15 \
#   RUN_NAME=sharpa_full_8gpu_e10_bs128 bash train_sharpa_full.sh
set -euo pipefail

: "${TREX_ROOT:?Set the patched T-Rex checkout path}"
: "${PREPARED_ROOT:?Set the prepared Sharpa cache path}"
: "${ORIGIN_MODEL_PATH:?Set the Qwen3-VL-2B-Instruct directory}"
: "${RESUME_CHECKPOINT:?Set the official T-Rex midtrain checkpoint directory}"
: "${OUTPUT_DIR:?Set a new output directory}"

export NUM_PROCESSES="${NUM_PROCESSES:-8}"
export ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-${TREX_ROOT}/config/sft_qwen.yaml}"
export TRAIN_BSZ="${TRAIN_BSZ:-4}"
export GRAD_ACCUM="${GRAD_ACCUM:-4}"
export RUN_NAME="${RUN_NAME:-sharpa_full_smoke}"

bash "$(dirname "$0")/train_sharpa.sh" \
  --lora_rank 0 \
  --gradient_checkpointing "${GRADIENT_CHECKPOINTING:-1}" \
  --sdpa_math "${SDPA_MATH:-0}" \
  --rgb_aug_strength "${RGB_AUG_STRENGTH:-0.0}" \
  --n_epochs "${N_EPOCHS:-1}" \
  --max_train_batches "${MAX_TRAIN_BATCHES:-20}" \
  --save_freq "${SAVE_FREQ:-1}" \
  --save_steps "${SAVE_STEPS:-0}" \
  --max_ckpts "${MAX_CKPTS:-12}" \
  --learning_rate "${LEARNING_RATE:-1e-4}" \
  --min_lr_ratio "${MIN_LR_RATIO:-0.0}" \
  --warmup_rates "${WARMUP_RATES:-0.03}" \
  --weight_decay "${WEIGHT_DECAY:-0.0}" \
  --train_bsz_per_gpu "$TRAIN_BSZ" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --val_freq "${VAL_FREQ:-20}" \
  --max_val_batches "${MAX_VAL_BATCHES:-8}" \
  --val_windows_per_episode "${VAL_WINDOWS_PER_EPISODE:-0}" \
  --save_best_ckpts "${SAVE_BEST_CKPTS:-1}" \
  "$@"
