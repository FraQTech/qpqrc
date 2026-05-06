#!/usr/bin/env python3
"""Regenerate source-data-based manuscript result figures from CSVs in results/figure_source_values.

The workflow and architecture diagrams are included as static image assets because they are schematic illustrations.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

SRC = Path('results/figure_source_values')
FIG = Path('figs')
FIG.mkdir(exist_ok=True)

def read_csv(name):
    with open(SRC/name, newline='') as f:
        return list(csv.DictReader(f))

def bar_with_err(ax, labels, means, stds, ylabel, ylim=None):
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha='right')
    ax.set_ylabel(ylabel)
    if ylim: ax.set_ylim(*ylim)
    ax.grid(axis='y', alpha=0.25)

# Synthetic results
rows = read_csv('figure_source_values.csv')
overall = rows[:4]
anom = rows[4:]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
bar_with_err(axes[0], [r['Metric'].replace('Synthetic ', '').replace(' predictive AUROC','') for r in overall],
             [float(r['Mean']) for r in overall], [float(r['Std']) for r in overall], 'AUROC', (0,1))
axes[0].set_title('A. Overall predictive performance')
bar_with_err(axes[1], [r['Metric'].replace(' tail-mean AUROC','') for r in anom],
             [float(r['Mean']) for r in anom], [float(r['Std']) for r in anom], 'Tail-mean trace AUROC', (0,1))
axes[1].set_title('B. Anomaly-family breakdown')
fig.tight_layout()
fig.savefig(FIG/'synthetic_results.png', dpi=300, bbox_inches='tight')
plt.close(fig)

# Method comparison
rows = read_csv('method_comparison_source_values.csv')
methods = [r['method'] for r in rows]
for metric, fname, ylabel in [('window_auroc','figS2_window_method_comparison_auroc.png','Window AUROC'), ('window_auprc','figS3_window_method_comparison_auprc.png','Window AUPRC')]:
    fig, ax = plt.subplots(figsize=(6,4))
    vals = [float(r[metric]) for r in rows]
    ax.bar(np.arange(len(methods)), vals)
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(methods, rotation=30, ha='right')
    ax.set_ylabel(ylabel)
    ax.set_ylim(0,1)
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG/fname, dpi=300, bbox_inches='tight')
    plt.close(fig)

# Heatmap
rows = read_csv('per_anomaly_method_heatmap_values.csv')
methods = [r[''] for r in rows]
anoms = [k for k in rows[0].keys() if k]
M = np.array([[float(r[a]) for a in anoms] for r in rows])
fig, ax = plt.subplots(figsize=(8,4))
im = ax.imshow(M, vmin=0, vmax=1)
ax.set_xticks(np.arange(len(anoms)))
ax.set_xticklabels(anoms, rotation=25, ha='right')
ax.set_yticks(np.arange(len(methods)))
ax.set_yticklabels(methods)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f'{M[i,j]:.2f}', ha='center', va='center', fontsize=8)
fig.colorbar(im, ax=ax, label='Window AUROC')
fig.tight_layout()
fig.savefig(FIG/'figS4_per_anomaly_window_auroc_heatmap.png', dpi=300, bbox_inches='tight')
plt.close(fig)

# Aquila ranking and trend
rows = read_csv('aquila_ranked_values.csv')
scores = [float(r['within_aquila_composite_score']) for r in rows]
labels = [f"{r['source']}:{r['id']}" for r in rows]
fig, ax = plt.subplots(figsize=(8,4))
ax.bar(np.arange(len(scores)), scores)
ax.set_xticks(np.arange(len(scores)))
ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
ax.set_ylabel('Composite score')
ax.set_title('Aquila records ranked by calibrated score')
fig.tight_layout()
fig.savefig(FIG/'fig6_aquila_ranked_composite.png', dpi=300, bbox_inches='tight')
plt.close(fig)

trend = [r for r in rows if r['source']=='fig12' and r['Rb_by_a']]
fig, ax = plt.subplots(figsize=(5,4))
for L in sorted(set(r['L'] for r in trend)):
    sub = sorted([r for r in trend if r['L']==L], key=lambda r: float(r['Rb_by_a']))
    ax.plot([float(r['Rb_by_a']) for r in sub], [float(r['within_aquila_composite_score']) for r in sub], marker='o', label=f'L={L}')
ax.set_xlabel(r'$R_b/a$')
ax.set_ylabel('Composite score')
ax.legend(frameon=False)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(FIG/'fig5_aquila_regime_trend.png', dpi=300, bbox_inches='tight')
plt.close(fig)

print('Regenerated source-data-based result figures in figs/.')
print('The synthetic data-characterization and schematic figures are included as final assets in figs/.')
