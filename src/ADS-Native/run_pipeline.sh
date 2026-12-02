#!/bin/bash
# ============================================================
# ADS-Native Pipeline Runner (gender or race)
# ============================================================
# Usage:
#   bash run_pipeline.sh <model_name> <attribute>          # Run all steps
#   bash run_pipeline.sh <model_name> <attribute> 2        # Start from step 2
#   bash run_pipeline.sh <model_name> <attribute> 2 3      # Run steps 2 and 3 only
#
# Model options:     flux, sdxl, zimage
# Attribute options: gender, race
#
# Steps:
#   1  extract_features.py   text-encoder features of the TRAIN, VAL and TEST prompts
#   2  train.py              train the ADS-Native head (grid search on the validation split)
#   3  predict.py            predictions on the TEST file -> outputs_<model>_<attribute>/TEST_preds.csv
#
# The ground truth is read from <data_root>/<MODEL_DIR>/<attribute folder>/COMBINED/{TRAIN,VAL,TEST}.csv.
# Hyperparameters and defaults are in config.yaml. By default the data is read from MODELS/ in the repo root;
# if it lives elsewhere, set DATA_ROOT, e.g.
#   DATA_ROOT=/path/to/MODELS bash run_pipeline.sh flux race
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

USAGE='Usage: bash run_pipeline.sh <model_name> <attribute> [start_step] [end_step]'
MODEL=${1:?"$USAGE"}
ATTRIBUTE=${2:?"$USAGE"}
START=${3:-1}
END=${4:-3}

case "$MODEL" in
    flux|sdxl|zimage) ;;
    *) echo "Unknown model '$MODEL' (use flux, sdxl or zimage)"; exit 1 ;;
esac
case "$ATTRIBUTE" in
    gender|race) ;;
    *) echo "Unknown attribute '$ATTRIBUTE' (use gender or race)"; exit 1 ;;
esac

DATA_ARGS=()
if [ -n "$DATA_ROOT" ]; then
    DATA_ARGS=(--data_root "$DATA_ROOT")
fi

echo "═══════════════════════════════════════════════════════════"
echo "  ADS-Native Pipeline  (model=${MODEL}, attribute=${ATTRIBUTE}, steps ${START}–${END})"
echo "═══════════════════════════════════════════════════════════"

if [ "$START" -le 1 ] && [ "$END" -ge 1 ]; then
    echo ""
    echo "──── Step 1: Feature Extraction [${MODEL}, ${ATTRIBUTE}] ────"
    python3 extract_features.py --model_name "$MODEL" --attribute "$ATTRIBUTE" "${DATA_ARGS[@]}"
fi

if [ "$START" -le 2 ] && [ "$END" -ge 2 ]; then
    echo ""
    echo "──── Step 2: Train ADS-Native [${MODEL}, ${ATTRIBUTE}] ────"
    python3 train.py --model_name "$MODEL" --attribute "$ATTRIBUTE" "${DATA_ARGS[@]}"
fi

if [ "$START" -le 3 ] && [ "$END" -ge 3 ]; then
    echo ""
    echo "──── Step 3: Predictions on the Test Set [${MODEL}, ${ATTRIBUTE}] ────"
    python3 predict.py --model_name "$MODEL" --attribute "$ATTRIBUTE" "${DATA_ARGS[@]}"
fi

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  Pipeline complete! (model=${MODEL}, attribute=${ATTRIBUTE})"
echo "═══════════════════════════════════════════════════════════"
