import argparse
import json
import os
from pathlib import Path

import pandas as pd

from attacks import ATTACK_NAMES
from metrics import METRIC_NAMES

ATTACK_ORDER = list(ATTACK_NAMES.keys())
METRIC_ORDER = list(METRIC_NAMES.keys())


def load_results(csv_dir):
    frames = [pd.read_csv(p) for p in sorted(Path(csv_dir).glob('*.csv'))]
    if not frames:
        raise FileNotFoundError(f'No result csvs in {csv_dir}. Run test.py first.')
    return pd.concat(frames, ignore_index=True)


def sort_table(df):
    df = df.copy()
    df['_m'] = df['metric'].map(METRIC_ORDER.index)
    df['_a'] = df['attack'].map(ATTACK_ORDER.index)
    return df.sort_values(['_m', '_a'] + [c for c in ['eps'] if c in df.columns]).drop(columns=['_m', '_a'])


def pretty(df):
    df = df.copy()
    df['metric'] = df['metric'].map(METRIC_NAMES)
    df['attack'] = df['attack'].map(ATTACK_NAMES)
    if 'eval_metric' in df.columns:
        df['eval_metric'] = df['eval_metric'].map(METRIC_NAMES)
    return df


def uap_train_times(uap_dir):
    rows = []
    for p in sorted(Path(uap_dir).glob('*_train_info.json')):
        with open(p) as f:
            info = json.load(f)
        rows.append({'metric': info['metric'], 'train_time_min': info['train_time_sec'] / 60,
                     'n_epoch': info['n_epoch'], 'max_images': info.get('max_images')})
    return pd.DataFrame(rows)


def latex_rows(table, value_cols, fmts):
    """Body rows for the paper's booktabs tables: metric name once per block, \\midrule between metrics."""
    lines = []
    for i, metric in enumerate([m for m in METRIC_ORDER if m in table['metric'].unique()]):
        block = table[table['metric'] == metric]
        if i > 0:
            lines.append('\\midrule')
        for j, (_, row) in enumerate(block.iterrows()):
            name = f'\\multirow{{{len(block)}}}{{*}}{{{METRIC_NAMES[metric]}}}' if j == 0 else ''
            values = [fmt.format(row[c]) if pd.notna(row[c]) else '--' for c, fmt in zip(value_cols, fmts)]
            lines.append(' & '.join([name, ATTACK_NAMES[row['attack']]] + values) + ' \\\\')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description='Build the results tables from the raw test.py csvs.')
    parser.add_argument("--csv_results_dir", type=str, default='./results/csv')
    parser.add_argument("--uap_dir", type=str, default='./models/uap')
    parser.add_argument("--out_dir", type=str, default='./results/tables')
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    results = load_results(args.csv_results_dir)
    own = results[results['metric'] == results['eval_metric']]
    transfer = results[results['metric'] != results['eval_metric']]
    cols = ['score', 'ssim', 'psnr', 'time']

    # Main table: mean over images and epsilons
    main_table = sort_table(own.groupby(['metric', 'attack'])[cols].mean().reset_index())
    main_table['mean_rel_gain'] = main_table['score'] / 95
    main_table = main_table.rename(columns={'time': 'time_per_image_sec'})

    # Score for each eps
    per_eps = sort_table(own.groupby(['metric', 'attack', 'eps'])[cols].mean().reset_index())
    per_eps_wide = sort_table(per_eps.pivot_table(index=['metric', 'attack'], columns='eps', values='score')
                              .add_prefix('score_eps').reset_index())

    tables = {'results_table': main_table, 'results_per_eps': per_eps, 'score_per_eps': per_eps_wide}
    if len(transfer):
        tables['transfer_table'] = sort_table(
            transfer.groupby(['metric', 'eval_metric', 'attack'])[cols].mean().reset_index())
    train_times = uap_train_times(args.uap_dir)
    if len(train_times):
        tables['uap_train_time'] = train_times

    md = []
    for name, table in tables.items():
        table.to_csv(os.path.join(args.out_dir, f'{name}.csv'), index=False)
        shown = pretty(table) if 'attack' in table.columns else table
        md.append(f'## {name}\n\n' + shown.to_markdown(index=False, floatfmt='.4f') + '\n')
        print(f'\n=== {name} ===')
        print(shown.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    md_path = os.path.join(args.out_dir, 'results_tables.md')
    with open(md_path, 'w') as f:
        f.write('\n'.join(md))

    # LaTeX rows read by reports/paper/sec/4_experiments.tex
    eps_cols = [c for c in per_eps_wide.columns if c.startswith('score_eps')]
    with open(os.path.join(args.out_dir, 'results_table_rows.tex'), 'w') as f:
        f.write(latex_rows(main_table, ['score', 'ssim', 'psnr', 'time_per_image_sec'],
                           ['{:.2f}', '{:.3f}', '{:.2f}', '{:.3f}']))
    with open(os.path.join(args.out_dir, 'score_per_eps_rows.tex'), 'w') as f:
        f.write(latex_rows(per_eps_wide, eps_cols, ['{:.2f}'] * len(eps_cols)))
    print(f'\nTables saved to {args.out_dir} (markdown: {md_path}, LaTeX rows: *_rows.tex)')


if __name__ == "__main__":
    main()
