#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
pollen-ai-predict-v2 \
  --checkpoint results/triporate_torch_v2/best_model.pt \
  --input-dir ../fossil_test_sample \
  --output-csv results/triporate_torch_v2/fossil_predictions.csv
