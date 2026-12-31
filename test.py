import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import auc
from torchmetrics.functional.image import peak_signal_noise_ratio, structural_similarity_index_measure
from tqdm import tqdm

from attacks import GRADIENT_ATTACKS, ATTACK_NAMES, uap_attack, read_uap_patch
from metrics import load_metric, METRIC_NAMES
from utils.common import compress, list_images, read_image, sync_time
from utils.diffjpeg import JpegAwareMetric, parse_qualities

EPS = 1e-6
QFS = np.array([5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
EPSILONS = np.array([2, 4, 8, 10]) / 255.0


# Main test function
def test_attack(attack_callback, model, eval_model=None, dataset_path='./data/NIPS_Adversarial',
                qfs=QFS, epsilons=EPSILONS, device='cuda:0', attack_type='gradient',
                metric_range=100, uap_patch=None, max_images=None):
    """
    Main test function.\n
    Args:\n
    attack_callback (callable): Function that takes clear image (torch.Tensor of shape [1,3,H,W]) and returns corresponding adversarial example (same type and shape).\n
    model: (PyTorch model): Metric model to be attacked (gradients are taken from it).\n
    eval_model: (PyTorch model or None): Metric model used to score the images. None = same as model; a different one gives a transfer test.\n
    dataset_path: (str) Path to directory with images to test attack on.\n
    qfs: (np.ndarray of ints) JPEG quality factors for the rel.gain/qf curve, ascending.\n
    epsilons: (np.ndarray of floats) maximum allowed pixel-wise differences (0-1 scale).\n
    device (str or torch.device()): Device to use in computaions.\n
    attack_type: ('gradient' or 'uap') whether attack_callback needs the model or a pretrained patch.\n
    metric_range: (float) range of the attacked metric.\n
    uap_patch: (np.ndarray [H,W,3]) pretrained patch, required for attack_type='uap'.\n
    max_images: (int or None) evaluate only the first max_images images.\n
    Returns:\n
        pd.DataFrame: one row per (image, eps) with AUC score, SSIM, PSNR, attack time and relative gain per qf.
    """
    assert attack_type in ['gradient', 'uap']
    if attack_type == 'uap':
        assert uap_patch is not None, 'uap_patch is required for UAP attack'
    eval_model = model if eval_model is None else eval_model

    image_paths = list_images(dataset_path)[:max_images]
    rows = []

    # Iterate over image dataset
    for image_path in tqdm(image_paths):
        im_tensor = read_image(image_path, device=device)
        with torch.no_grad():
            # Clear compressed metric values
            compressed_clear_vals = np.array(
                [eval_model(compress(im_tensor, q, return_torch=True).to(device)).item() for q in qfs])

        for eps in epsilons:
            start = sync_time(device)
            if attack_type == 'gradient':
                im_attacked = attack_callback(im_tensor, model, metric_range=metric_range, device=device, eps=eps)
            else:
                im_attacked = attack_callback(image=im_tensor, uap_patch=uap_patch, device=device, eps=eps)
            attack_time = sync_time(device) - start

            with torch.no_grad():
                # Enforce [-eps, eps] limit on differences
                diff = torch.clamp(im_attacked.detach() - im_tensor, min=-eps, max=eps)
                im_attacked = torch.clamp(im_tensor + diff, 0, 1)

                attacked_vals = np.array(
                    [eval_model(compress(im_attacked, q, return_torch=True).to(device)).item() for q in qfs])
                rel_gains = (attacked_vals - compressed_clear_vals) / (compressed_clear_vals + EPS)
                # AUC of G(q) for current image-eps pair
                score = auc(qfs, rel_gains)

                ssim = structural_similarity_index_measure(im_attacked, im_tensor, data_range=1.0).item()
                psnr = peak_signal_noise_ratio(im_attacked, im_tensor, data_range=1.0).item()

            row = {'image_name': Path(image_path).stem, 'eps': int(round(eps * 255)), 'score': score,
                   'ssim': ssim, 'psnr': psnr, 'time': attack_time,
                   'mean_abs_diff': torch.abs(diff).mean().item(),
                   'clear_val': compressed_clear_vals[-1], 'attacked_val': attacked_vals[-1]}
            row.update({f'gain_q{q}': g for q, g in zip(qfs, rel_gains)})
            rows.append(row)

    return pd.DataFrame(rows)


def print_summary(results, title):
    print(f'\n=== {title} ===')
    per_eps = results.groupby('eps')[['score', 'ssim', 'psnr', 'time', 'mean_abs_diff']].mean()
    print(per_eps.to_string(float_format=lambda x: f'{x:.4f}'))
    # Mean over all images and epsilons
    total_score = results.groupby('image_name')['score'].mean().mean()
    print(f'Total score: {total_score:.4f} (mean relative gain: {total_score / 95:.4f})')
    return total_score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate one attack on one metric.')
    parser.add_argument("--metric", type=str, default="paq2piq", choices=["paq2piq", "topiq"],
                        help="Metric to attack")
    parser.add_argument("--attack", type=str, default="ifgsm", choices=list(ATTACK_NAMES.keys()))
    parser.add_argument("--eval_metric", type=str, default=None, choices=["paq2piq", "topiq"],
                        help="Metric used for scoring (transfer test). Default: same as --metric")
    parser.add_argument("--uap_path", type=str, default=None,
                        help="Default: ./models/uap/uap_<metric>.npy (./models/uap_diffjpeg/... with --diffjpeg)")
    parser.add_argument("--csv_results_dir", type=str, default=None,
                        help="Default: ./results/csv, or ./results/diffjpeg/csv with --diffjpeg")
    parser.add_argument("--model_weights", type=str, default='./models/weights/RoIPoolModel.pth')
    parser.add_argument("--dataset_path", type=str, default='./data/NIPS_Adversarial/')
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--device", type=str, default='cuda:0')
    parser.add_argument("--diffjpeg", action='store_true',
                        help="Attack the metric through differentiable JPEG (gradient attacks; for UAP it only "
                             "changes the default patch to the one trained with --diffjpeg)")
    parser.add_argument("--jpeg_qualities", type=str, default='0,10,30,50,70,90',
                        help="Qualities averaged in the loss with --diffjpeg; 0 = uncompressed image")
    parser.add_argument("--jpeg_rounding", type=str, default='cubic', choices=['cubic', 'ste'])

    args = parser.parse_args()
    device = args.device
    eval_metric = args.eval_metric or args.metric
    csv_dir = args.csv_results_dir or ('./results/diffjpeg/csv' if args.diffjpeg else './results/csv')
    uap_dir = './models/uap_diffjpeg' if args.diffjpeg else './models/uap'

    model, metric_range = load_metric(args.metric, device=device, paq2piq_weights=args.model_weights)
    # Scoring always uses the plain metric and real (OpenCV) JPEG
    eval_model = model
    if eval_metric != args.metric:
        eval_model, _ = load_metric(eval_metric, device=device, paq2piq_weights=args.model_weights)
    if args.diffjpeg:
        model = JpegAwareMetric(model, parse_qualities(args.jpeg_qualities), args.jpeg_rounding).to(device)

    if args.attack == 'uap':
        uap_path = args.uap_path or f'{uap_dir}/uap_{args.metric}.npy'
        results = test_attack(uap_attack, model=model, eval_model=eval_model, dataset_path=args.dataset_path,
                              device=device, attack_type='uap', metric_range=metric_range,
                              uap_patch=read_uap_patch(uap_path), max_images=args.max_images)
    else:
        results = test_attack(GRADIENT_ATTACKS[args.attack], model=model, eval_model=eval_model,
                              dataset_path=args.dataset_path, device=device, attack_type='gradient',
                              metric_range=metric_range, max_images=args.max_images)

    results.insert(0, 'attack', args.attack)
    results.insert(0, 'eval_metric', eval_metric)
    results.insert(0, 'metric', args.metric)

    # Save raw results to <metric>_<attack>[_on_<eval_metric>].csv
    os.makedirs(csv_dir, exist_ok=True)
    name = f'{args.metric}_{args.attack}' + ('' if eval_metric == args.metric else f'_on_{eval_metric}')
    csv_path = os.path.join(csv_dir, f'{name}.csv')
    results.to_csv(csv_path, index=False)
    print(f'Results saved to {csv_path}')

    title = f'{ATTACK_NAMES[args.attack]} on {METRIC_NAMES[args.metric]}' + (' (DiffJPEG)' if args.diffjpeg else '')
    if eval_metric != args.metric:
        title += f', scored by {METRIC_NAMES[eval_metric]}'
    print_summary(results, title)
