#!/usr/bin/env bash
# Optional extension: attack one metric, score the result with the other one.
# Usage (from the repo root):  bash scripts/run_transfer.sh [device]
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE=${1:-cuda:0}
mkdir -p logs
for pair in "paq2piq topiq" "topiq paq2piq"; do
    set -- $pair
    for a in fgsm ifgsm masked_fgsm uap; do
        python test.py --metric "$1" --eval_metric "$2" --attack "$a" --device "$DEVICE" \
            2>&1 | tee "logs/transfer_${1}_to_${2}_${a}.log"
    done
done
python summarize_results.py
