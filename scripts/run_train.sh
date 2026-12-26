#!/bin/bash
# scripts/run_train.sh

# Stop at the first command that fails, also when its output goes through "tee"
set -eo pipefail

echo "Starting Biomedical NER Training Pipeline..."

# Optional: Set CUDA device if you have multiple GPUs (e.g., use GPU 0)
export CUDA_VISIBLE_DEVICES=0

# Run the training script and pipe output to a log file while also printing to terminal
mkdir -p logs
python scripts/train.py --config configs/base_config.yaml | tee logs/training_run.log

echo "Training pipeline finished."
