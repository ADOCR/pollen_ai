#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
pollen-ai-evaluate-v2 \
  --config configs/train_torch_wsl_v2.yaml \
  --checkpoint results/triporate_torch_v2/best_model.pt
