#!/usr/bin/env bash
# Run upload on the source machine. All other actions run on the training node.
set -euo pipefail
batches=(A/54_120_data_lerobot A/121_430_data_lerobot B/56_106_data_lerobot B/130_423_data_lerobot)
extra=(A/444_513_data_lerobot B/446_510_data_lerobot)
work="$HOME/workspace"
adapter=$(cd "$(dirname "$0")" && pwd)
job=$(dirname "$adapter")
shared="/mnt/data/train_platform/datasets/tomato_sharpa/tactile"
export PREPARED_ROOT="$work/data/prepared_sharpa_ab311"
export TREX_ROOT="$job/T-Rex"
export ORIGIN_MODEL_PATH="$work/checkpoints/qwen3vl_2b" RESUME_CHECKPOINT="$work/checkpoints/trex_midtrain"
export PY="${AB311_PYTHON:-$work/scratch/trex_full_env/bin/python}"
export OMP_NUM_THREADS=4 TRITON_CACHE_DIR="${TMPDIR:-/tmp}/triton_cache_$USER"
mode=${1:-help}

case "$mode" in
upload)
    target=${SSH_TARGET:?set SSH_TARGET}
    port=${SSH_PORT:-26}
    [[ "$port" =~ ^[0-9]+$ ]]
    repo=$(git -C "$adapter" rev-parse --show-toplevel)
    revision=$(git -C "$repo" rev-parse HEAD)
    remote_job="workspace/ab311-${revision:0:12}"
    remote_script="$remote_job/trex_sharpa_adapter/run_ab311.sh"
    ssh_cmd=(ssh -p "$port" "$target")
    "${ssh_cmd[@]}" "mkdir -p $remote_job"
    git -C "$repo" archive "$revision" trex_sharpa_adapter |
        "${ssh_cmd[@]}" "tar -xf - -C $remote_job"
    echo "Server directory: ~/$remote_job"
    staging=$("${ssh_cmd[@]}" "bash $remote_script stage")
    if [[ "$staging" == published ]]; then
        echo "Reusing $shared/ab311; prepare will verify its manifest."
        exit 0
    fi
    [[ "$staging" =~ ^\.ab311-[[:alnum:]]+$ ]]
    src=${SOURCE_ROOT:?set SOURCE_ROOT to the local Sharpa A/B parent}
    for batch in "${extra[@]}"; do test -s "$src/$batch/meta/info.json"; done
    (cd "$src" && rsync -rLtcR --partial --chmod=Dg+rx,Fg+r --info=progress2 -e "ssh -p $port" "${extra[@]}" "$target:$shared/$staging/")
    "${ssh_cmd[@]}" "bash $remote_script publish $staging"
    exit 0 ;;
stage)
    if [[ -d "$shared/ab311" ]]; then echo published; exit 0; fi
    mkdir -p "$shared"
    incoming=$(mktemp -d "$shared/.ab311-XXXXXXXX")
    # mktemp creates a private staging directory; publish with team read access.
    chmod 2750 "$incoming"
    basename "$incoming"
    exit 0 ;;
publish)
    [[ "${2:-}" =~ ^\.ab311-[[:alnum:]]+$ ]]
    incoming="$shared/$2"
    cd "$work/data/sharpa"
    rsync -rLtcR --partial --chmod=Dg+rx,Fg+r --info=progress2 "${batches[@]}" "$incoming/"
    for batch in "${batches[@]}" "${extra[@]}"; do
        test -s "$incoming/$batch/meta/info.json"
        test -d "$incoming/$batch/conversion/records"
    done
    mv -Tn "$incoming" "$shared/ab311"
    test ! -e "$incoming" || { echo "Already published; retained staging directory $incoming" >&2; exit 1; }
    echo "$shared/ab311"
    exit 0 ;;
prepare|smoke-a|smoke-b|train-a|train-b) ;;
*) echo 'Usage: bash run_ab311.sh upload|prepare|smoke-a|smoke-b|train-a|train-b'; exit 2 ;;
esac

mkdir -p "$job/logs" "$TRITON_CACHE_DIR"
run=$(mktemp -d "$job/logs/$mode-XXXXXXXX")
trap 'echo "$?" > "$run/exitcode"' EXIT
exec > >(tee "$run/run.log") 2>&1
echo "Log: $run/run.log"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$TREX_ROOT:${PYTHONPATH:-}"
"$PY" -c 'import accelerate, deepspeed, torch, transformers, pyarrow, cv2; print(torch.__version__, torch.version.cuda, accelerate.__version__, deepspeed.__version__, transformers.__version__)'
if [[ "$mode" == prepare ]]; then
    mkdir -p "$TREX_ROOT"
    git -C "$work/code/T-Rex" archive ba4047c config qwen_vla scripts tactile_vqvae utils | tar -xf - -C "$TREX_ROOT"
    "$PY" "$adapter/install_adapter.py" --repo "$TREX_ROOT"
    "$PY" "$adapter/install_lora.py" --repo "$TREX_ROOT"
    "$PY" "$adapter/test_sharpa_lora.py"
    bash -n "$adapter/train_sharpa_full.sh"
    "$PY" -m py_compile "$TREX_ROOT/scripts/train.py"
    "$PY" "$TREX_ROOT/scripts/train.py" --help >/dev/null
    "$PY" -c 'import qwen_vla.sharpa_dataset; from tactile_vqvae.models.tactile_vqvae import TactileVQVAE'
    "$PY" - "$adapter" "$shared/ab311" <<'PY'
import json, sys
from pathlib import Path
adapter, root = map(Path, sys.argv[1:])
cfg = json.loads((adapter / "config.ab311.json").read_text())
cfg["dataset_roots"] = [str(root.resolve().joinpath(*p.split("/")[-2:])) for p in cfg["dataset_roots"]]
(adapter / "config.ab311.server.json").write_text(json.dumps(cfg, indent=2))
PY
    pending="$run/prepared"
    if [[ ! -e "$PREPARED_ROOT" ]]; then
        "$PY" "$adapter/prepare_sharpa.py" --config "$adapter/config.ab311.server.json" --output "$pending"
    else
        pending="$PREPARED_ROOT"
    fi
    "$PY" - "$pending" "$adapter/config.ab311.server.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
m = json.loads((p / "manifest.json").read_text())
expected = json.loads(Path(sys.argv[2]).read_text())["dataset_roots"]
assert m["config"]["dataset_roots"] == expected
rows = m["episodes"]
tr, va = ([e for e in rows if e["split"] == split] for split in ("train","val"))
assert (len(rows), len(tr), len(va)) == (311, 295, 16)
assert [sum(e["length"] for e in part) for part in (tr, va)] == [279402, 14804]
assert len({e["group"] for e in rows}) == 311
s = json.loads((p / "stats_data.json").read_text())["rlbench"]
assert (s["num_trajectories"], s["num_transitions"]) == (295, 279402)
print("AB311 verified: 295 train / 16 val, 279402 / 14804 frames")
PY
    if [[ "$pending" != "$PREPARED_ROOT" ]]; then mv -Tn "$pending" "$PREPARED_ROOT"; test ! -e "$pending"; fi
    exit 0
fi

test -s "$PREPARED_ROOT/stats_data.json"
export NUM_PROCESSES="${NUM_PROCESSES:-8}"
case "$NUM_PROCESSES" in
    8|4|2) scale=$((8 / NUM_PROCESSES)) ;;
    *) echo "NUM_PROCESSES must be 8, 4, or 2" >&2; exit 2 ;;
esac
gpu_query=()
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    gpu_query=(-i "$CUDA_VISIBLE_DEVICES")
elif (( NUM_PROCESSES < 8 )); then
    echo 'Set CUDA_VISIBLE_DEVICES to the chosen cards for a partial-node run' >&2
    exit 2
fi
visible=$("$PY" -c 'import torch; print(torch.cuda.device_count())')
if [[ "$visible" != "$NUM_PROCESSES" ]]; then
    echo "Visible CUDA devices ($visible) must match NUM_PROCESSES ($NUM_PROCESSES)" >&2
    exit 2
fi

export LEARNING_RATE=1e-4 WARMUP_RATES=0.03 WEIGHT_DECAY=0.01 RGB_AUG_STRENGTH=0.15
export MAX_CKPTS=10 SAVE_FREQ=1 SAVE_STEPS=0
export RUN_NAME="$(basename "$run")" OUTPUT_DIR="$work/outputs/ab311"
case "$mode" in
    *-a) export TRAIN_BSZ=4 GRAD_ACCUM=$((4 * scale)) GRADIENT_CHECKPOINTING=0 ;;
    *-b) export TRAIN_BSZ=8 GRAD_ACCUM=$((2 * scale)) GRADIENT_CHECKPOINTING=1 ;;
esac
# Match the original server launcher's Python even when accelerate is installed globally.
accelerate() { "$PY" -m accelerate.commands.accelerate_cli "$@"; }
export -f accelerate
echo "gpus=$NUM_PROCESSES batch=$TRAIN_BSZ accum=$GRAD_ACCUM gc=$GRADIENT_CHECKPOINTING sdpa_math=${SDPA_MATH:-0}"
nvidia-smi "${gpu_query[@]}" --query-gpu=index,name,memory.free --format=csv
if [[ "$mode" == smoke-* ]]; then
    export N_EPOCHS=1 MAX_TRAIN_BATCHES=$((20 * scale))
    export VAL_FREQ="$MAX_TRAIN_BATCHES" MAX_VAL_BATCHES=$((2 * scale))
    export SMOKE_WARMUP_BATCHES=$((4 * scale))
    nvidia-smi "${gpu_query[@]}" --query-gpu=index,memory.used --format=csv,noheader,nounits -l 1 > "$run/gpu-mib.csv" &
    sampler=$!
    trap 'rc=$?; kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true; echo "$rc" > "$run/exitcode"' EXIT
    # Observe optimizer boundaries from line-buffered or carriage-return tqdm output.
    # The timing window ends before validation and checkpoint I/O.
    if bash "$adapter/train_sharpa_full.sh" 2>&1 | "$PY" -u "$adapter/measure_smoke.py"; then
        :
    else
        status=("${PIPESTATUS[@]}")
        echo "Smoke failed (trainer=${status[0]}, metrics=${status[1]}). See $run/run.log." >&2
        exit 1
    fi
    awk -F, '$2+0>peak {peak=$2+0} END {print "Peak sampled GPU memory:", peak, "MiB"}' "$run/gpu-mib.csv"
    ckpt="$OUTPUT_DIR/trex_sharpa_tomato/$RUN_NAME/checkpoint-0-$MAX_TRAIN_BATCHES"
    "$PY" "$adapter/check_deploy_checkpoint.py" --checkpoint "$ckpt"
    "$PY" - "$ckpt/training_args.json" "$GRAD_ACCUM" "$MAX_TRAIN_BATCHES" "$NUM_PROCESSES" <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))
accum, batches, devices = map(int, sys.argv[2:])
assert (a["effective_batch_size"], a["global_step"], a["opt_step"]) == (128, batches, batches // accum)
assert a["num_processes"] == devices
PY
else
    # Preserve the original A/B validation cadence and global validation sample budget.
    export N_EPOCHS=8 MAX_TRAIN_BATCHES=0 VAL_FREQ=$((500 * scale))
    export MAX_VAL_BATCHES=$((20 * scale))
    bash "$adapter/train_sharpa_full.sh"
    ckpts=("$OUTPUT_DIR/trex_sharpa_tomato/$RUN_NAME"/checkpoint-*)
    test "${#ckpts[@]}" -eq 8
    for ckpt in "${ckpts[@]}"; do "$PY" "$adapter/check_deploy_checkpoint.py" --checkpoint "$ckpt"; done
fi
