#!/bin/bash

set -euo pipefail
shopt -s nullglob

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENTS_DIR="$SCRIPT_DIR/outputs/experiments"
CHECKPOINT_DIR="${1:-$EXPERIMENTS_DIR/AnciDev/moe_hindi}"
BASE_TRAINEDDATA="${2:-$EXPERIMENTS_DIR/synth_printed/moe_hindi/moe_hindi/moe_hindi.traineddata}"
SAVED_DIR="${3:-$CHECKPOINT_DIR/moe_hindi}"
checkpoints=("$CHECKPOINT_DIR"/*.checkpoint)
if (( ${#checkpoints[@]} == 0 )); then
    echo "No .checkpoint files in $CHECKPOINT_DIR" >&2
    exit 1
fi
mkdir -p "$SAVED_DIR"

# Loop over all checkpoint files
for ckpt in "${checkpoints[@]}"; do
    echo "Processing: $ckpt"

    # Extract filename without extension
    base_name=$(basename "$ckpt" .checkpoint)

    # Define output traineddata path
    output_traineddata="$SAVED_DIR/${base_name}.traineddata"

    echo "Generating traineddata: $output_traineddata"

    # Run lstmtraining
    "${MOE_LSTMTRAINING:-/usr/local/tesseract-moe/bin/lstmtraining}" \
        --stop_training \
        --continue_from "$ckpt" \
        --traineddata "$BASE_TRAINEDDATA" \
        --model_output "$output_traineddata"

    echo "Evaluating model: $output_traineddata"

    # Run evaluation
    python3 "$SCRIPT_DIR/04_evaluate_ancidev.py" \
        --model-path "$output_traineddata"

    echo "Done: $base_name"
    echo "-------------------------------------"
done
