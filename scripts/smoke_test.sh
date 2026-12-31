#!/usr/bin/env bash
# Quick end-to-end check on a few images (uses prey_images for both train and test, so the numbers mean nothing).
# Usage (from the repo root):  bash scripts/smoke_test.sh [device]
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE=${1:-cpu}
OUT=./results/smoke
for m in paq2piq topiq; do
    python uap_train_script.py --metric "$m" --path_train ./data/prey_images --n_epoch 1 --batch_size 2 \
        --num_workers 0 --save_path "$OUT/uap/uap_${m}.npy" --device "$DEVICE"
    for a in fgsm ifgsm masked_fgsm uap; do
        python test.py --metric "$m" --attack "$a" --dataset_path ./data/prey_images --max_images 2 \
            --uap_path "$OUT/uap/uap_${m}.npy" --csv_results_dir "$OUT/csv" --device "$DEVICE"
    done
done
python summarize_results.py --csv_results_dir "$OUT/csv" --uap_dir "$OUT/uap" --out_dir "$OUT/tables"
python plot_results.py --csv_results_dir "$OUT/csv" --out_dir "$OUT/plots"
