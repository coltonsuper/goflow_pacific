#!/bin/bash
# Submit a 2x2 comparison video: raw ROMS vs stage 0 (top), raw ROMS vs stage 1 (bottom).

#SBATCH --job-name=goflow-vort-video
#SBATCH --partition=uri-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=colton.super@uri.edu
#SBATCH --output=goflow-vort-video-%j.out

module load ffmpeg/7.0.2
set -euo pipefail

REGIONS_FILE="${REGIONS_FILE:-/project/pi_nicholas_pizzo_uri_edu/colton_goflow/training/training/goflow_training_runs/regions_roms.json}"
FOLD="${FOLD:-0}"
export REGIONS_FILE FOLD

PROJECT_DIR="${PROJECT_DIR:-$HOME/goflow_pacific}"
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-/project/pi_nicholas_pizzo_uri_edu/colton_goflow/training/training/goflow_training_runs/ncfiles}"
TRAIN_RUN_DIR="${TRAIN_RUN_DIR:-/project/pi_nicholas_pizzo_uri_edu/colton_goflow/training/training/goflow_training_runs}"
PYTHON="${PYTHON:-$HOME/goflow/.venv/bin/python}"
SCRIPT="${SCRIPT:-$PROJECT_DIR/roms_test_vorticity_video.py}"
EVAL_SCRIPT="${EVAL_SCRIPT:-$PROJECT_DIR/export_goflow_test_predictions.py}"
ROMS_FILE="${ROMS_FILE:-/project/pi_nicholas_pizzo_uri_edu/colton_goflow/training/training/roms_goflow.nc}"
STAGE0_TEST_FILE="${STAGE0_TEST_FILE:-$TRAIN_OUTPUT_DIR/test_lgt_unet16_0.0cspec.nc}"
STAGE1_TEST_FILE="${STAGE1_TEST_FILE:-$TRAIN_OUTPUT_DIR/test_lgt_unet16_0.2cspec.nc}"
STAGE0_CHECKPOINT="${STAGE0_CHECKPOINT:-$TRAIN_RUN_DIR/lgt_unet16_1_3_0.0cs.pth}"
STAGE1_CHECKPOINT="${STAGE1_CHECKPOINT:-$TRAIN_RUN_DIR/lgt_unet16_1_3_0.2cs.pth}"
OUTPUT_FILE="${OUTPUT_FILE:-/project/pi_nicholas_pizzo_uri_edu/colton_goflow/output/roms_stage0_stage1_relative_vorticity.mp4}"
INFERENCE_DEVICE="${INFERENCE_DEVICE:-cpu}"
MODEL="${MODEL:-unet}"
NBASE="${NBASE:-16}"
KERNEL_SIZE="${KERNEL_SIZE:-5}"
USE_GRAD_LOSS="${USE_GRAD_LOSS:-0}"
STEP0="${STEP0:-1}"
NFRAMES="${NFRAMES:-3}"
PM="${PM:-5.0}"
PN="${PN:-5.0}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"

if [[ ! -x "$PYTHON" ]]; then
    echo "Python environment not found or not executable: $PYTHON" >&2
    exit 1
fi
if [[ ! -f "$SCRIPT" ]]; then
    echo "Video script not found: $SCRIPT" >&2
    echo "Copy roms_test_vorticity_video.py into $PROJECT_DIR first." >&2
    exit 1
fi
cd "$PROJECT_DIR"
if [[ ! -f "$EVAL_SCRIPT" ]]; then
    echo "Evaluation script not found: $EVAL_SCRIPT" >&2
    echo "Copy export_goflow_test_predictions.py into $PROJECT_DIR first." >&2
    exit 1
fi
if [[ ! -f "$ROMS_FILE" ]]; then
    echo "ROMS file not found: $ROMS_FILE" >&2
    exit 1
fi

REGION_ARGS=()
if [[ -n "${REGIONS_FILE:-}" ]]; then
    REGION_ARGS=(--regions-file "$REGIONS_FILE" --fold "${FOLD:-0}")
elif [[ -n "${REGION:-}" ]]; then
    read -r Y0 Y1 X0 X1 <<< "$REGION"
    REGION_ARGS=(--region "$Y0" "$Y1" "$X0" "$X1")
else
    echo 'Set REGION="y0 y1 x0 x1" or REGIONS_FILE=/path/to/regions.json before submitting.' >&2
    exit 1
fi

export_test_file() {
    local label="$1" checkpoint="$2" c_spec="$3" test_file="$4"
    if [[ -s "$test_file" ]]; then
        echo "Using existing $label export: $test_file"
        return
    fi
    if [[ ! -f "$checkpoint" ]]; then
        echo "$label checkpoint not found: $checkpoint" >&2
        echo "Set STAGE0_CHECKPOINT or STAGE1_CHECKPOINT to the correct checkpoint path." >&2
        exit 1
    fi
    echo "Creating $label export: $test_file"
    local eval_args=(
        --roms-file "$ROMS_FILE"
        --checkpoint "$checkpoint"
        --output-dir "$TRAIN_OUTPUT_DIR"
        --model "$MODEL"
        --nbase "$NBASE"
        --kernel-size "$KERNEL_SIZE"
        --c-spec "$c_spec"
        --step0 "$STEP0"
        --nframes "$NFRAMES"
        --pm "$PM"
        --pn "$PN"
        --device "$INFERENCE_DEVICE"
        "${REGION_ARGS[@]}"
    )
    if [[ "$USE_GRAD_LOSS" == "1" ]]; then
        eval_args+=(--use-grad-loss)
    fi
    PYTHONUNBUFFERED=1 "$PYTHON" -u "$EVAL_SCRIPT" "${eval_args[@]}" --batch-size "$EVAL_BATCH_SIZE"
    if [[ ! -s "$test_file" ]]; then
        echo "$label exporter returned without creating $test_file" >&2
        exit 1
    fi
}

export_test_file "stage 0" "$STAGE0_CHECKPOINT" "0.0" "$STAGE0_TEST_FILE"
export_test_file "stage 1" "$STAGE1_CHECKPOINT" "0.2" "$STAGE1_TEST_FILE"

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "ffmpeg is not on PATH. On Unity, inspect available modules with:" >&2
    echo "  module --show_hidden spider ffmpeg" >&2
    echo "Then load the listed ffmpeg module near the top of this script." >&2
    exit 1
fi

ROMS_MAP_ARGS=()
if [[ -n "${ROMS_INDICES:-}" ]]; then
    ROMS_MAP_ARGS=(--roms-indices "$ROMS_INDICES")
else
    ROMS_MAP_ARGS=(--roms-start "${ROMS_START:-0}")
fi

echo "Job running on $(hostname)"
"$PYTHON" -c 'import sys, torch; print("PyTorch:", torch.__version__, "CUDA available:", torch.cuda.is_available(), "Requested device:", sys.argv[1])' "$INFERENCE_DEVICE"

"$PYTHON" "$SCRIPT" \
    --roms-file "$ROMS_FILE" \
    --stage0-test-file "$STAGE0_TEST_FILE" \
    --stage1-test-file "$STAGE1_TEST_FILE" \
    --output "$OUTPUT_FILE" \
    "${REGION_ARGS[@]}" \
    "${ROMS_MAP_ARGS[@]}" \
    --device "$INFERENCE_DEVICE" \
    --threads "${SLURM_CPUS_PER_TASK:-8}" \
    --stride "${STRIDE:-1}"
