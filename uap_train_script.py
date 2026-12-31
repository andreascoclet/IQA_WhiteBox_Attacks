import argparse
import json
import os
import random
import time

import numpy as np
import torch

from attacks.uap import train, save_uap_patch, UAP_TRAIN_EPS
from metrics import load_metric
from utils.diffjpeg import JpegAwareMetric, parse_qualities


def train_main():
    parser = argparse.ArgumentParser(description='Train one Universal Adversarial Patch for a metric.')
    parser.add_argument("--metric", type=str, default="paq2piq", choices=["paq2piq", "topiq"])
    parser.add_argument("--path_train", type=str, default="./data/COCO_train_9999/")
    parser.add_argument("--save_path", type=str, default=None,
                        help="Default: ./models/uap/uap_<metric>.npy, or ./models/uap_diffjpeg/... with --diffjpeg "
                             "(a .png copy is saved next to it)")
    parser.add_argument("--model_weights", type=str, default='./models/weights/RoIPoolModel.pth')
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--n_epoch", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_images", type=int, default=None, help="Limit train images (for quick checks)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default='cuda:0')
    parser.add_argument("--diffjpeg", action='store_true', help="Train through differentiable JPEG")
    parser.add_argument("--jpeg_qualities", type=str, default='0,10,30,50,70,90',
                        help="Qualities averaged in the loss with --diffjpeg; 0 = uncompressed image")
    parser.add_argument("--jpeg_rounding", type=str, default='cubic', choices=['cubic', 'ste'])

    args = parser.parse_args()
    device = args.device
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    save_path = args.save_path or f'./models/{"uap_diffjpeg" if args.diffjpeg else "uap"}/uap_{args.metric}.npy'
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    model, metric_range = load_metric(args.metric, device=device, paq2piq_weights=args.model_weights)
    if args.diffjpeg:
        model = JpegAwareMetric(model, parse_qualities(args.jpeg_qualities), args.jpeg_rounding).to(device)

    start = time.perf_counter()
    uap_trained_patch = train(model, args.path_train, batch_size=args.batch_size, metric_range=metric_range,
                              device=device, n_epoch=args.n_epoch, lr=args.lr,
                              num_workers=args.num_workers, max_images=args.max_images)
    train_time = time.perf_counter() - start

    npy_path, png_path = save_uap_patch(uap_trained_patch, save_path)
    print(f'Saved pretrained patch to {npy_path} and {png_path}')

    # Training time is reported separately from per-image attack time
    info = {'metric': args.metric, 'train_time_sec': train_time, 'n_epoch': args.n_epoch,
            'batch_size': args.batch_size, 'lr': args.lr, 'train_eps': UAP_TRAIN_EPS,
            'path_train': args.path_train, 'max_images': args.max_images, 'seed': args.seed,
            'diffjpeg': args.diffjpeg, 'jpeg_qualities': args.jpeg_qualities if args.diffjpeg else None}
    info_path = os.path.splitext(npy_path)[0] + '_train_info.json'
    with open(info_path, 'w') as f:
        json.dump(info, f, indent=2)
    print(f'Training took {train_time / 60:.1f} min, info saved to {info_path}')


if __name__ == "__main__":
    train_main()
