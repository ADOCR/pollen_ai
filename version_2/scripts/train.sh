#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
pollen-ai-train-v2 --config configs/train_torch_wsl_v2.yaml
