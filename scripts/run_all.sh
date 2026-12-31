#!/usr/bin/env bash
# Full pipeline: train both UAPs, evaluate the 8 (metric x attack) pairs, build tables, plots and examples.
# Usage (from the repo root):  bash scripts/run_all.sh [device]   e.g. bash scripts/run_all.sh cuda:0
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE=${1:-cuda:0}
METRICS="paq2piq topiq"
ATTACKS="fgsm ifgsm masked_fgsm uap"
mkdir -p logs

# 1. Train one UAP per metric
for m in $METRICS; do
    python uap_train_script.py --metric "$m" --device "$DEVICE" 2>&1 | tee "logs/train_uap_${m}.log"
done

# 2. Evaluate every attack on every metric
for m in $METRICS; do
    for a in $ATTACKS; do
        python test.py --metric "$m" --attack "$a" --device "$DEVICE" 2>&1 | tee "logs/test_${m}_${a}.log"
    done
done

# 3. Tables, plots, examples
python summarize_results.py
python plot_results.py
python visualize_examples.py --device "$DEVICE"

