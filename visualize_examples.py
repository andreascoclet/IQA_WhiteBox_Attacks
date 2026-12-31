import argparse
import os
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt
from torchmetrics.functional.image import structural_similarity_index_measure

from attacks import GRADIENT_ATTACKS, ATTACK_NAMES, uap_attack, read_uap_patch
from metrics import load_metric, METRIC_NAMES
from utils.common import image_to_numpy, list_images, read_image, save_image
from utils.masks import make_mask
from utils.diffjpeg import JpegAwareMetric, parse_qualities


def run_attacks(im_tensor, model, metric_range, uap_patch, eps, device):
    attacked = {}
    for name, attack_func in GRADIENT_ATTACKS.items():
        attacked[name] = attack_func(im_tensor, model, metric_range=metric_range, device=device, eps=eps)
    if uap_patch is not None:
        attacked['uap'] = uap_attack(image=im_tensor, uap_patch=uap_patch, device=device, eps=eps)
    return attacked


def plot_example(im_tensor, attacked, model, metric, eps, save_path):
    """Row 1: clean + attacked images. Row 2: Sobel mask + differences (amplified to the full range)."""
    with torch.no_grad():
        clear_val = model(im_tensor).item()
        vals = {k: model(v).item() for k, v in attacked.items()}
        ssims = {k: structural_similarity_index_measure(v, im_tensor, data_range=1.0).item()
                 for k, v in attacked.items()}

    n_cols = len(attacked) + 1
    fig, axes = plt.subplots(2, n_cols, figsize=(4.5 * n_cols, 9))
    axes[0][0].imshow(image_to_numpy(im_tensor), interpolation='none')
    axes[0][0].set_title(f'Clean, {METRIC_NAMES[metric]}={clear_val:.3f}')
    axes[1][0].imshow(make_mask(im_tensor), cmap='gray', vmin=0, vmax=1)
    axes[1][0].set_title('Dilated Sobel mask')
    for i, (name, adv) in enumerate(attacked.items(), start=1):
        axes[0][i].imshow(image_to_numpy(adv), interpolation='none')
        axes[0][i].set_title(f'{ATTACK_NAMES[name]}, {METRIC_NAMES[metric]}={vals[name]:.3f}\nSSIM={ssims[name]:.3f}')
        diff = (adv - im_tensor) * (0.5 / eps) + 0.5
        axes[1][i].imshow(image_to_numpy(diff), interpolation='none')
        axes[1][i].set_title(f'{ATTACK_NAMES[name]} difference (x{0.5 / eps:.0f})')
    for ax in axes.flat:
        ax.axis('off')
    fig.suptitle(f'{METRIC_NAMES[metric]}, $\\epsilon$={round(eps * 255)}/255')
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Clean / attacked / difference examples on prey images.')
    parser.add_argument("--metrics", type=str, nargs='+', default=["paq2piq", "topiq"])
    parser.add_argument("--images_path", type=str, default='./data/prey_images')
    parser.add_argument("--uap_dir", type=str, default=None, help="Default: ./models/uap (or uap_diffjpeg)")
    parser.add_argument("--model_weights", type=str, default='./models/weights/RoIPoolModel.pth')
    parser.add_argument("--eps", type=int, default=8, help="eps in x/255")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Default: ./results/examples, or ./results/diffjpeg/examples with --diffjpeg")
    parser.add_argument("--save_images", action='store_true', help="Also save every attacked image as png")
    parser.add_argument("--device", type=str, default='cuda:0')
    parser.add_argument("--diffjpeg", action='store_true', help="Attack through differentiable JPEG")
    parser.add_argument("--jpeg_qualities", type=str, default='0,10,30,50,70,90')
    args = parser.parse_args()
    device = args.device
    eps = args.eps / 255.
    uap_dir = args.uap_dir or ('./models/uap_diffjpeg' if args.diffjpeg else './models/uap')
    out_root = args.out_dir or ('./results/diffjpeg/examples' if args.diffjpeg else './results/examples')

    for metric in args.metrics:
        model, metric_range = load_metric(metric, device=device, paq2piq_weights=args.model_weights)
        uap_path = os.path.join(uap_dir, f'uap_{metric}.npy')
        uap_patch = read_uap_patch(uap_path) if os.path.exists(uap_path) else None
        if uap_patch is None:
            print(f'No UAP found at {uap_path}, UAP is skipped for {metric}')

        out_dir = os.path.join(out_root, metric)
        # Gradients go through DiffJPEG if asked; the shown scores always use the plain metric
        attack_model = JpegAwareMetric(model, parse_qualities(args.jpeg_qualities)).to(device) \
            if args.diffjpeg else model
        os.makedirs(out_dir, exist_ok=True)
        for image_path in list_images(args.images_path):
            im_tensor = read_image(image_path, device=device)
            attacked = run_attacks(im_tensor, attack_model, metric_range, uap_patch, eps, device)
            stem = Path(image_path).stem
            plot_example(im_tensor, attacked, model, metric, eps,
                         os.path.join(out_dir, f'{stem}_eps{args.eps}.png'))
            if args.save_images:
                for name, adv in attacked.items():
                    save_image(adv, os.path.join(out_dir, f'{stem}_{name}_eps{args.eps}.png'))
        print(f'Saved examples for {metric} to {out_dir}')


if __name__ == "__main__":
    main()
