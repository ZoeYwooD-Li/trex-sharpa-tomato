#!/usr/bin/env bash
# Plan-1 4-GPU full-FT launcher for ab311 (295 real) + sim_replay30 (29 sim) with F6 zeroing,
# source-mother grouping, stratified fixed-noise real/sim validation, and protected 3-way best checkpoints.
#
# Usage:
#   bash run_sim30_zeroed.sh smoke   # 20-batch 4-GPU smoke + automated contract/deploy audit
#   bash run_sim30_zeroed.sh train   # detached tmux 4-GPU 4-epoch full training (SOP-004 compliant)
set -euo pipefail

MODE="${1:-}"
if [[ "$MODE" != "smoke" && "$MODE" != "train" ]]; then
  echo "Usage: bash $0 <smoke|train>" >&2
  exit 2
fi

WORK_ROOT="${WORK_ROOT:-/home/fanghao/workspace/ab311-sim30-zeroed}"
export TREX_ROOT="${TREX_ROOT:-${WORK_ROOT}/T-Rex}"
export ADAPTER_DIR="${ADAPTER_DIR:-${WORK_ROOT}/trex_sharpa_adapter}"
export PREPARED_ROOT="${PREPARED_ROOT:-/home/fanghao/workspace/data/prepared_sharpa_ab311_sim30_zeroed}"
export ORIGIN_MODEL_PATH="${ORIGIN_MODEL_PATH:-/home/fanghao/workspace/checkpoints/qwen3vl_2b}"
export RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-/home/fanghao/workspace/checkpoints/trex_midtrain}"
# /mnt/data is >99% full (227G/28T); write real checkpoints to /mnt/ai_data (15T free) and symlink into ~/workspace/outputs/ab311.
export OUTPUT_DIR="${OUTPUT_DIR:-/mnt/ai_data/users/fanghao/outputs/ab311}"
LEGACY_OUTPUT_PARENT="/home/fanghao/workspace/outputs/ab311/trex_sharpa_tomato"
export ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-${TREX_ROOT}/config/sft_qwen.yaml}"

PY_BIN="${PY_BIN:-/home/fanghao/workspace/ab311-431710722b48/python-runtime/bin/python3.12}"
SITE_PKGS="${SITE_PKGS:-/home/fanghao/workspace/scratch/trex_full_env/lib/python3.12/site-packages}"
SHIM_BIN="${WORK_ROOT}/bin"
LOG_DIR="${WORK_ROOT}/logs"
SHM_CACHE="/dev/shm/fanghao_trex_cache"
AI_CACHE="/mnt/ai_data/users/fanghao/.cache_tmp"

mkdir -p "$SHIM_BIN" "$LOG_DIR" "$OUTPUT_DIR/trex_sharpa_tomato" \
  "$SHM_CACHE/triton" "$SHM_CACHE/torch_ext" \
  "$AI_CACHE/hf" "$AI_CACHE/wandb"

# Keep TMPDIR on local /tmp (avoids NFS pymp-* EBUSY), Triton/torch_ext on 1.5TB /dev/shm, HF/wandb on 15TB /mnt/ai_data.
export TMPDIR="/tmp"
export TRITON_CACHE_DIR="$SHM_CACHE/triton"
export TORCH_EXTENSIONS_DIR="$SHM_CACHE/torch_ext"
export HF_HOME="$AI_CACHE/hf"
export WANDB_DIR="$AI_CACHE/wandb"
export WANDB_CACHE_DIR="$AI_CACHE/wandb"
export WANDB_MODE="${WANDB_MODE:-offline}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# Hardware & Plan-1 confirmed hyperparameters (from official trex_midtrain).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export NUM_PROCESSES="${NUM_PROCESSES:-4}"
export TRAIN_BSZ="${TRAIN_BSZ:-16}"
export GRAD_ACCUM="${GRAD_ACCUM:-2}"
export LEARNING_RATE="${LEARNING_RATE:-5e-5}"
export N_EPOCHS="${N_EPOCHS:-4}"
export WARMUP_RATES="${WARMUP_RATES:-0.05}"
export MIN_LR_RATIO="${MIN_LR_RATIO:-0.1}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
export RGB_AUG_STRENGTH="${RGB_AUG_STRENGTH:-0.15}"
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-1}"
export SDPA_MATH="${SDPA_MATH:-0}"
export VAL_FREQ="${VAL_FREQ:-500}"
export VAL_WINDOWS_PER_EPISODE="${VAL_WINDOWS_PER_EPISODE:-32}"
export MAX_VAL_BATCHES="${MAX_VAL_BATCHES:-100}"
export SAVE_FREQ="${SAVE_FREQ:-1}"
export SAVE_STEPS="${SAVE_STEPS:-1000}"
export MAX_CKPTS="${MAX_CKPTS:-8}"
export SAVE_BEST_CKPTS="${SAVE_BEST_CKPTS:-1}"
export MASTER_PORT="${MASTER_PORT:-29647}"

# Build clean shims so train_sharpa.sh's `accelerate launch` invokes our working Python 3.12 + site-packages.
cat > "${SHIM_BIN}/python" <<EOF
#!/usr/bin/env bash
exec "${PY_BIN}" "\$@"
EOF
cat > "${SHIM_BIN}/accelerate" <<EOF
#!/usr/bin/env bash
if [[ "\${1:-}" == "launch" ]]; then
  shift
  exec "${PY_BIN}" -m accelerate.commands.accelerate_cli launch --main_process_port "${MASTER_PORT}" "\$@"
fi
exec "${PY_BIN}" -m accelerate.commands.accelerate_cli "\$@"
EOF
chmod +x "${SHIM_BIN}/python" "${SHIM_BIN}/accelerate"
export PATH="${SHIM_BIN}:${PATH}"
export PYTHONPATH="${TREX_ROOT}:${SITE_PKGS}:${PYTHONPATH:-}"

check_preflight() {
  echo "[preflight] Checking bash syntax and Python/CUDA stack..."
  bash -n "${ADAPTER_DIR}/train_sharpa.sh" "${ADAPTER_DIR}/train_sharpa_full.sh"
  "${PY_BIN}" -c "import torch, accelerate, deepspeed, pyarrow, cv2, transformers; assert torch.cuda.is_available(), 'CUDA unavailable'; print('[preflight] python stack OK:', torch.__version__, 'deepspeed', deepspeed.__version__)"
  for p in "${TREX_ROOT}/scripts/train.py" "${PREPARED_ROOT}/manifest.json" "${PREPARED_ROOT}/adapter_metadata.json" "${RESUME_CHECKPOINT}/model.pt" "${ORIGIN_MODEL_PATH}/config.json" "${ACCELERATE_CONFIG}"; do
    if [[ ! -e "$p" ]]; then
      echo "[preflight] FATAL: missing required path: $p" >&2
      exit 1
    fi
  done
  echo "[preflight] Checking free VRAM on CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}..."
  IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES}"
  if [[ "${#GPUS[@]}" -ne "${NUM_PROCESSES}" ]]; then
    echo "[preflight] FATAL: NUM_PROCESSES=${NUM_PROCESSES} != len(CUDA_VISIBLE_DEVICES)=${#GPUS[@]}" >&2
    exit 1
  fi
  for g in "${GPUS[@]}"; do
    free_mib=$(nvidia-smi --id="$g" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    echo "[preflight]   GPU ${g}: ${free_mib} MiB free"
    if [[ "$free_mib" -lt 60000 ]]; then
      echo "[preflight] FATAL: GPU ${g} has only ${free_mib} MiB free (< 60000 MiB required)" >&2
      exit 1
    fi
  done
  free_out_gb=$(df -BG "${OUTPUT_DIR}" | awk 'NR==2 {gsub(/G/,"",$4); print $4}')
  echo "[preflight] Output filesystem (${OUTPUT_DIR}) free: ${free_out_gb} GiB"
  if [[ "$free_out_gb" -lt 150 ]]; then
    echo "[preflight] FATAL: ${OUTPUT_DIR} has only ${free_out_gb} GiB free (< 150 GiB safety floor)" >&2
    exit 1
  fi
}

check_preflight

if [[ "$MODE" == "smoke" ]]; then
  SMOKE_RUN_NAME="${RUN_NAME:-smoke-sim30-zeroed-midtrain-$(date +%Y%m%d-%H%M%S)}"
  SMOKE_LOG="${LOG_DIR}/${SMOKE_RUN_NAME}.log"
  SMOKE_OUT="${OUTPUT_DIR}/trex_sharpa_tomato/${SMOKE_RUN_NAME}"
  echo "[smoke] Starting 20-batch 4-GPU smoke: ${SMOKE_RUN_NAME}"
  echo "[smoke] Log: ${SMOKE_LOG}"
  RUN_NAME="${SMOKE_RUN_NAME}" \
  N_EPOCHS=1 \
  MAX_TRAIN_BATCHES=20 \
  VAL_FREQ=10 \
  SAVE_STEPS=10 \
  SAVE_FREQ=1 \
  MAX_CKPTS=1 \
  VAL_WINDOWS_PER_EPISODE="${VAL_WINDOWS_PER_EPISODE}" \
  MAX_VAL_BATCHES="${MAX_VAL_BATCHES}" \
  SAVE_BEST_CKPTS=1 \
    bash "${ADAPTER_DIR}/train_sharpa_full.sh" \
    --min_lr_ratio "${MIN_LR_RATIO}" \
    2>&1 | tee "${SMOKE_LOG}"

  echo "[smoke] Running automated post-smoke audit on ${SMOKE_OUT}..."
  "${PY_BIN}" - "${SMOKE_OUT}" "${RESUME_CHECKPOINT}" "${LEARNING_RATE}" "${MIN_LR_RATIO}" "${WARMUP_RATES}" "${WEIGHT_DECAY}" "${RGB_AUG_STRENGTH}" "${VAL_WINDOWS_PER_EPISODE}" "${ADAPTER_DIR}" "${LOG_DIR}/${SMOKE_RUN_NAME}.verify.json" <<'PYEOF'
import json, sys
from pathlib import Path

smoke_out = Path(sys.argv[1])
exp_resume = str(Path(sys.argv[2]).resolve())
exp_lr = float(sys.argv[3])
exp_min_lr = float(sys.argv[4])
exp_warmup = float(sys.argv[5])
exp_wd = float(sys.argv[6])
exp_aug = float(sys.argv[7])
exp_val_w = int(sys.argv[8])
adapter_dir = Path(sys.argv[9])
report_path = Path(sys.argv[10])

sys.path.insert(0, str(adapter_dir))
import check_deploy_checkpoint

periodic = sorted(p.name for p in smoke_out.iterdir() if p.is_dir() and p.name.startswith("checkpoint-"))
assert periodic == ["checkpoint-0-20"], f"Expected max_ckpts=1 rotation leaving only checkpoint-0-20, got {periodic}"

report = {"smoke_out": str(smoke_out), "periodic_ckpts": periodic, "best_ckpts": {}}
for tag in ("best-action", "best-tactile", "best-joint"):
    d = smoke_out / tag
    assert d.is_dir(), f"Missing protected {tag} directory!"
    ta = json.loads((d / "training_args.json").read_text())
    bm = json.loads((d / "best_metrics.json").read_text())
    meta = json.loads((d / "adapter_metadata.json").read_text())
    assert str(Path(ta["resume_checkpoint"]).resolve()) == exp_resume, f"{tag} resume mismatch: {ta['resume_checkpoint']}"
    assert ta["resume_source"] == "midtrain", f"{tag} resume_source={ta['resume_source']}"
    assert ta["effective_batch_size"] == 128, f"{tag} eff_bs={ta['effective_batch_size']}"
    assert abs(float(ta["learning_rate"]) - exp_lr) < 1e-12
    assert abs(float(ta["min_lr_ratio"]) - exp_min_lr) < 1e-12
    assert abs(float(ta["warmup_rates"]) - exp_warmup) < 1e-12
    assert abs(float(ta["weight_decay"]) - exp_wd) < 1e-12
    assert abs(float(ta["rgb_aug_strength"]) - exp_aug) < 1e-12
    assert int(ta["val_windows_per_episode"]) == exp_val_w
    assert ta["best_tag"] == tag
    assert meta["f6_baseline_mode"] == "unloaded_or_initial"
    vm = bm["val_metrics"]
    assert "val/real_action_loss" in vm and "val/sim_action_loss" in vm, f"Missing real/sim split in {vm}"
    deploy_chk = check_deploy_checkpoint.check(d)
    report["best_ckpts"][tag] = {
        "global_step": ta["global_step"],
        "opt_step": ta["opt_step"],
        "metric_name": bm["metric_name"],
        "metric_value": bm["metric_value"],
        "val_metrics": vm,
        "deploy_check": deploy_chk,
    }

report_path.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print("[smoke] ALL SMOKE AUDITS PASSED!")
PYEOF

  if [[ "${CLEANUP_SMOKE_WEIGHTS:-1}" == "1" ]]; then
    echo "[smoke] Removing bulky smoke checkpoints (${SMOKE_OUT}) to preserve CPFS free space (audit JSON kept at ${LOG_DIR}/${SMOKE_RUN_NAME}.verify.json)..."
    rm -rf "${SMOKE_OUT}"
  fi
  exit 0
fi

# MODE == train: detached tmux session with EXIT trap + tee log
TRAIN_RUN_NAME="${RUN_NAME:-train-sim30-zeroed-midtrain-lr5e5-e4-$(date +%Y%m%d-%H%M%S)}"
TMUX_SESSION="${TMUX_SESSION:-trex_sim30_zeroed}"
TRAIN_LOG="${LOG_DIR}/${TRAIN_RUN_NAME}.log"
EXIT_FILE="${LOG_DIR}/${TRAIN_RUN_NAME}.exitcode"
RUNNER_SH="${LOG_DIR}/${TRAIN_RUN_NAME}.runner.sh"

if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
  echo "[train] FATAL: tmux session '${TMUX_SESSION}' already exists!" >&2
  exit 1
fi

cat > "${RUNNER_SH}" <<EOF
#!/usr/bin/env bash
set -uo pipefail
cleanup() {
  local rc=\$?
  echo "\$rc" > "${EXIT_FILE}"
  tmux wait-for -S "${TMUX_SESSION}_done" 2>/dev/null || true
}
trap cleanup EXIT

export PATH="${SHIM_BIN}:\${PATH}"
export PYTHONPATH="${TREX_ROOT}:${SITE_PKGS}"
export TMPDIR="${TMPDIR}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR}"
export HF_HOME="${HF_HOME}"
export WANDB_DIR="${WANDB_DIR}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR}"
export WANDB_MODE="${WANDB_MODE}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

export TREX_ROOT="${TREX_ROOT}"
export PREPARED_ROOT="${PREPARED_ROOT}"
export ORIGIN_MODEL_PATH="${ORIGIN_MODEL_PATH}"
export RESUME_CHECKPOINT="${RESUME_CHECKPOINT}"
export OUTPUT_DIR="${OUTPUT_DIR}"
export ACCELERATE_CONFIG="${ACCELERATE_CONFIG}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}"
export NUM_PROCESSES="${NUM_PROCESSES}"
export TRAIN_BSZ="${TRAIN_BSZ}"
export GRAD_ACCUM="${GRAD_ACCUM}"
export LEARNING_RATE="${LEARNING_RATE}"
export N_EPOCHS="${N_EPOCHS}"
export MAX_TRAIN_BATCHES=0
export WARMUP_RATES="${WARMUP_RATES}"
export MIN_LR_RATIO="${MIN_LR_RATIO}"
export WEIGHT_DECAY="${WEIGHT_DECAY}"
export RGB_AUG_STRENGTH="${RGB_AUG_STRENGTH}"
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING}"
export SDPA_MATH="${SDPA_MATH}"
export VAL_FREQ="${VAL_FREQ}"
export VAL_WINDOWS_PER_EPISODE="${VAL_WINDOWS_PER_EPISODE}"
export MAX_VAL_BATCHES="${MAX_VAL_BATCHES}"
export SAVE_FREQ="${SAVE_FREQ}"
export SAVE_STEPS="${SAVE_STEPS}"
export MAX_CKPTS="${MAX_CKPTS}"
export SAVE_BEST_CKPTS="${SAVE_BEST_CKPTS}"
export RUN_NAME="${TRAIN_RUN_NAME}"

echo "[train] Launching \${RUN_NAME} on GPUs \${CUDA_VISIBLE_DEVICES} at \$(date -Iseconds)"
bash "${ADAPTER_DIR}/train_sharpa_full.sh" --min_lr_ratio "${MIN_LR_RATIO}" 2>&1 | tee -a "${TRAIN_LOG}"
rc=\${PIPESTATUS[0]}
echo "[train] Finished with exit code \${rc} at \$(date -Iseconds)"
exit "\$rc"
EOF
chmod +x "${RUNNER_SH}"
bash -n "${RUNNER_SH}"

mkdir -p "${OUTPUT_DIR}/trex_sharpa_tomato/${TRAIN_RUN_NAME}"
if [[ -d "${LEGACY_OUTPUT_PARENT}" && ! -e "${LEGACY_OUTPUT_PARENT}/${TRAIN_RUN_NAME}" ]]; then
  ln -s "${OUTPUT_DIR}/trex_sharpa_tomato/${TRAIN_RUN_NAME}" "${LEGACY_OUTPUT_PARENT}/${TRAIN_RUN_NAME}"
fi

tmux new-session -d -s "${TMUX_SESSION}" "bash '${RUNNER_SH}'"
echo "[train] Launched tmux session '${TMUX_SESSION}'"
echo "[train] Run name: ${TRAIN_RUN_NAME}"
echo "[train] Output dir: ${OUTPUT_DIR}/trex_sharpa_tomato/${TRAIN_RUN_NAME}"
echo "[train] Symlink: ${LEGACY_OUTPUT_PARENT}/${TRAIN_RUN_NAME}"
echo "[train] Log file: ${TRAIN_LOG}"
echo "[train] Exitcode file: ${EXIT_FILE}"
