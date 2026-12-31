import argparse
import os

import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns

from attacks import ATTACK_NAMES
from metrics import METRIC_NAMES
from summarize_results import load_results

sns.set(style='whitegrid')


def gain_columns(df):
    cols = [c for c in df.columns if c.startswith('gain_q')]
    qfs = np.array([int(c[len('gain_q'):]) for c in cols])
    order = np.argsort(qfs)
    return [cols[i] for i in order], qfs[order]


def plot_gain_vs_quality(results, out_dir, baseline=None, labels=('DiffJPEG', 'no DiffJPEG')):
    """Relative gain G(q) against JPEG quality, mean over images and epsilons, one panel per metric.
    With baseline (results of the plain attacks), it is drawn dashed in the same colour."""
    cols, qfs = gain_columns(results)
    metrics = [m for m in METRIC_NAMES if m in results['metric'].unique()]
    fig, axes = plt.subplots(1, len(metrics), figsize=(7 * len(metrics), 5), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        df = results[results['metric'] == metric]
        for attack in [a for a in ATTACK_NAMES if a in df['attack'].unique()]:
            g = df[df['attack'] == attack][cols].mean().values
            name = ATTACK_NAMES[attack] + (f' ({labels[0]})' if baseline is not None else '')
            line, = ax.plot(qfs, g, marker='o', label=name)
            if baseline is not None:
                b = baseline[(baseline['metric'] == metric) & (baseline['attack'] == attack)]
                if len(b):
                    ax.plot(qfs, b[cols].mean().values, marker='.', linestyle='--', color=line.get_color(),
                            alpha=0.6, label=f'{ATTACK_NAMES[attack]} ({labels[1]})')
        ax.axhline(0, color='red', linestyle='--', linewidth=1)
        ax.set_title(f'{METRIC_NAMES[metric]}: relative gain vs JPEG quality')
        ax.set_xlabel('JPEG quality q')
        ax.set_ylabel('G(q)')
        ax.legend(fontsize=8 if baseline is not None else None)
    fig.tight_layout()
    path = os.path.join(out_dir, 'gain_vs_jpeg_quality' + ('_vs_baseline' if baseline is not None else '') + '.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_gain_vs_quality_per_eps(results, out_dir):
    """Same curves split by eps: rows = metrics, columns = eps."""
    cols, qfs = gain_columns(results)
    metrics = [m for m in METRIC_NAMES if m in results['metric'].unique()]
    epsilons = sorted(results['eps'].unique())
    fig, axes = plt.subplots(len(metrics), len(epsilons), figsize=(4.5 * len(epsilons), 4 * len(metrics)),
                             squeeze=False, sharey='row')
    for i, metric in enumerate(metrics):
        for j, eps in enumerate(epsilons):
            ax = axes[i][j]
            df = results[(results['metric'] == metric) & (results['eps'] == eps)]
            for attack in [a for a in ATTACK_NAMES if a in df['attack'].unique()]:
                ax.plot(qfs, df[df['attack'] == attack][cols].mean().values, marker='.', label=ATTACK_NAMES[attack])
            ax.axhline(0, color='red', linestyle='--', linewidth=1)
            ax.set_title(f'{METRIC_NAMES[metric]}, $\\epsilon$={eps}/255')
            ax.set_xlabel('JPEG quality q')
            if j == 0:
                ax.set_ylabel('G(q)')
                ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, 'gain_vs_jpeg_quality_per_eps.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_vs_eps(results, out_dir):
    """Score, SSIM and PSNR against eps for every metric/attack pair."""
    fig, axes = plt.subplots(1, 3, figsize=(19, 5))
    styles = {'paq2piq': '-', 'topiq': '--'}
    for (metric, attack), df in results.groupby(['metric', 'attack']):
        mean = df.groupby('eps')[['score', 'ssim', 'psnr']].mean()
        label = f'{METRIC_NAMES[metric]}, {ATTACK_NAMES[attack]}'
        for ax, col in zip(axes, ['score', 'ssim', 'psnr']):
            ax.plot(mean.index, mean[col], marker='o', linestyle=styles.get(metric, '-'), label=label)
    for ax, title in zip(axes, ['Score (AUC of G(q))', 'SSIM', 'PSNR, dB']):
        ax.set_title(title)
        ax.set_xlabel('$\\epsilon$, x/255')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, 'score_ssim_psnr_vs_eps.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description='Plot relative gain vs JPEG quality and score vs eps.')
    parser.add_argument("--csv_results_dir", type=str, default='./results/csv')
    parser.add_argument("--out_dir", type=str, default='./results/plots')
    parser.add_argument("--baseline_csv_dir", type=str, default=None,
                        help="Also plot G(q) of these results dashed (e.g. ./results/csv when plotting DiffJPEG runs)")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    results = load_results(args.csv_results_dir)
    results = results[results['metric'] == results['eval_metric']]
    for path in [plot_gain_vs_quality(results, args.out_dir),
                 plot_gain_vs_quality_per_eps(results, args.out_dir),
                 plot_vs_eps(results, args.out_dir)] + (
                    [plot_gain_vs_quality(results, args.out_dir, baseline=load_results(args.baseline_csv_dir))]
                    if args.baseline_csv_dir else []):
        print(f'Saved {path}')


if __name__ == "__main__":
    main()
