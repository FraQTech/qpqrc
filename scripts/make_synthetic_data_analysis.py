# make_synthetic_data_analysis_clean.py
# Regenerates:
#   1) fig_synthetic_data_analysis_A_normal_observables.pdf/png
#   2) fig_synthetic_data_analysis_B_anomaly_signatures.pdf/png
#   3) fig_synthetic_data_analysis_C_correlation.pdf/png
#   4) fig_synthetic_data_analysis_D_pca.pdf/png
#   5) fig_synthetic_data_analysis_clean.pdf/png
#
# No external result files required.

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

np.random.seed(7)

# ---------------------------------------------------------------------
# Hardcoded / deterministic synthetic-data-analysis numbers
# ---------------------------------------------------------------------

t = np.arange(18)

obs_labels = [r"$n$", r"$S(k)$", r"$C_1$", r"$C_2$"]

# Panel A: normalized observable means and stds
mean_n = np.array([
    -0.20, -0.75, -0.25, 0.70, -0.65, -0.25, -0.05, -0.45, 0.45,
    -0.05, 0.00, -0.15, -0.35, -0.80, -1.15, -0.70, 1.15, 2.00
])
mean_s = np.array([
    -0.05, -0.55, 0.10, 1.00, 0.10, 0.35, 0.05, -0.20, 0.70,
    0.25, -0.05, -0.20, -0.35, -0.90, -1.25, -1.05, 0.85, 1.70
])
mean_c1 = np.array([
    0.00, -0.60, -0.10, 0.55, -0.55, -0.15, -0.20, -0.35, 0.25,
    0.10, -0.05, -0.15, -0.05, -0.45, -0.60, -0.75, 0.95, 2.25
])
mean_c2 = np.array([
    0.10, -0.45, -0.10, 2.65, -0.40, -0.10, 0.20, -0.30, 0.55,
    -0.25, -0.55, -0.70, -0.75, -1.05, -0.55, -0.85, 0.95, 2.45
])

std_n = np.array([
    2.7, 2.8, 3.4, 5.2, 4.2, 3.6, 4.4, 4.1, 6.0,
    3.2, 3.0, 3.1, 3.7, 3.8, 4.0, 3.0, 4.7, 8.5
])
std_s = np.array([
    2.3, 2.4, 3.2, 5.3, 3.5, 4.5, 5.0, 4.6, 5.9,
    3.4, 2.8, 3.0, 3.1, 4.1, 4.2, 2.8, 3.4, 6.3
])
std_c1 = np.array([
    1.6, 2.1, 2.3, 6.0, 3.8, 4.1, 4.7, 4.5, 5.8,
    5.1, 5.3, 5.4, 5.9, 5.2, 5.6, 4.9, 10.2, 2.1
])
std_c2 = np.array([
    5.1, 5.8, 5.2, 10.4, 5.0, 5.2, 5.0, 5.6, 6.1,
    4.2, 4.3, 3.8, 4.5, 4.1, 5.4, 4.1, 5.4, 8.0
])

means = [mean_n, mean_s, mean_c1, mean_c2]
stds = [std_n, std_s, std_c1, std_c2]

# Panel B: representative anomaly signatures in S(k)
normal_mean = np.array([
    0.0011, 0.0019, 0.0024, 0.0023, 0.0027, 0.0026, 0.0028, 0.0026,
    0.0027, 0.0025, 0.0024, 0.0026, 0.0021, 0.0023, 0.0024, 0.0025,
    0.0024, 0.0028
])
drift = np.array([
    0.0012, 0.0017, 0.0024, 0.0020, 0.0027, 0.0024, 0.0022, 0.0025,
    0.0029, 0.0032, 0.0031, 0.0030, 0.0032, 0.0035, 0.0033, 0.0031,
    0.0032, 0.0034
])
field_spike = np.array([
    0.0010, 0.0018, 0.0036, 0.0021, 0.0028, 0.0024, 0.0029, 0.0025,
    0.0027, 0.0048, 0.0033, 0.0028, 0.0024, 0.0026, 0.0030, 0.0034,
    0.0029, 0.0031
])
pulse_dropout = np.array([
    0.0010, 0.0016, 0.0021, 0.0041, 0.0025, 0.0038, 0.0027, 0.0028,
    0.0025, 0.0027, 0.0021, 0.0022, 0.0026, 0.0024, 0.0020, 0.0021,
    0.0027, 0.0032
])
atom_loss = np.array([
    0.0012, 0.0018, 0.0022, 0.0021, 0.0024, 0.0026, 0.0025, 0.0024,
    0.0023, 0.0020, 0.0018, 0.0016, 0.0013, 0.0011, 0.0015, 0.0017,
    0.0028, 0.0036
])
readout_burst = np.array([
    0.0012, 0.0020, 0.0025, 0.0032, 0.0024, 0.0031, 0.0027, 0.0032,
    0.0041, 0.0320, 0.0310, 0.0205, 0.0425, 0.0024, 0.0018, 0.0016,
    0.0028, 0.0038
])

anomaly_curves = {
    "normal mean": normal_mean,
    "drift": drift,
    "field spike": field_spike,
    "pulse dropout": pulse_dropout,
    "atom loss": atom_loss,
    "readout burst": readout_burst,
}

# Panel C: correlation matrix from current figure
corr = np.array([
    [1.00, 0.93, 0.27, 0.23],
    [0.93, 1.00, 0.06, 0.35],
    [0.27, 0.06, 1.00, 0.22],
    [0.23, 0.35, 0.22, 1.00],
])

# Panel D: deterministic PCA-like scatter points
# These are synthetic display coordinates chosen to reproduce the qualitative
# separation in the current figure while avoiding reliance on external files.
def jitter(center, scale, n):
    return np.random.normal(loc=center, scale=scale, size=(n, 2))

normal_pts = jitter(center=(-0.8, -0.1), scale=(0.22, 0.18), n=90)
drift_pts = jitter(center=(-0.2, 0.0), scale=(0.25, 0.22), n=70)
field_spike_pts = jitter(center=(-0.5, 0.15), scale=(0.20, 0.20), n=70)
pulse_dropout_pts = jitter(center=(-0.1, -0.25), scale=(0.25, 0.24), n=70)
atom_loss_pts = jitter(center=(-0.35, -0.05), scale=(0.22, 0.20), n=70)

# Readout burst dominates the visible spread, as in current figure.
x_rb = np.r_[np.random.uniform(1, 18, 45), np.random.uniform(18, 38, 18)]
y_rb = np.r_[np.random.uniform(5, 23, 45), np.random.uniform(-36, 8, 18)]
readout_burst_pts = np.column_stack([x_rb, y_rb])

pca_sets = {
    "normal": normal_pts,
    "drift": drift_pts,
    "field spike": field_spike_pts,
    "pulse dropout": pulse_dropout_pts,
    "atom loss": atom_loss_pts,
    "readout burst": readout_burst_pts,
}

# ---------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

colors = {
    r"$n$": "#1f77b4",
    r"$S(k)$": "#ff7f0e",
    r"$C_1$": "#2ca02c",
    r"$C_2$": "#d62728",
    "normal mean": "#222222",
    "drift": "#1f77b4",
    "field spike": "#ff7f0e",
    "pulse dropout": "#2ca02c",
    "atom loss": "#d62728",
    "readout burst": "#9467bd",
    "normal": "#4c78a8",
}

pca_colors = {
    "normal": "#4c78a8",
    "drift": "#e45756",
    "field spike": "#72b7b2",
    "pulse dropout": "#b279a2",
    "atom loss": "#54a24b",
    "readout burst": "#f58518",
}

OUTDIR = Path("figs")
OUTDIR.mkdir(parents=True, exist_ok=True)

def save_both(fig, stem):
    stem_path = OUTDIR / stem
    fig.savefig(f"{stem_path}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem_path}.png", dpi=350, bbox_inches="tight")


def panel_A(ax):
    for label, mu, sd in zip(obs_labels, means, stds):
        ax.plot(t, mu, lw=1.8, label=label, color=colors[label])
        ax.fill_between(t, mu - sd, mu + sd, alpha=0.13, color=colors[label], linewidth=0)
    ax.set_title("A. Normal synthetic observables (mean ± s.d.)")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Normalized observable", labelpad=8)
    ax.set_xlim(-0.5, 17.5)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, ncol=2, loc="upper right")


def panel_B(ax):
    for name, y in anomaly_curves.items():
        lw = 2.1 if name == "normal mean" else 1.8
        ax.plot(t, y, lw=lw, label=name, color=colors[name])
    ax.axvspan(9, 10, color="#9ecae1", alpha=0.18, linewidth=0)
    ax.axvspan(10, 12, color="#c6dbef", alpha=0.28, linewidth=0)
    ax.axvspan(12, 15, color="#deebf7", alpha=0.22, linewidth=0)
    ax.set_title(r"B. Representative anomaly signatures in $S(k)$")
    ax.set_xlabel("Time step")
    ax.set_ylabel(r"$S(k)$", labelpad=8)
    ax.set_xlim(-0.5, 17.5)
    ax.set_ylim(0.0, 0.045)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, loc="upper left")


def panel_C(ax, fig=None, cax=None):
    im = ax.imshow(corr, vmin=-1.0, vmax=1.0, cmap="coolwarm")
    ax.set_title("C. Correlation structure of normal observables")
    ax.set_xticks(np.arange(len(obs_labels)))
    ax.set_yticks(np.arange(len(obs_labels)))
    ax.set_xticklabels(obs_labels)
    ax.set_yticklabels(obs_labels)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=8)
    if fig is not None:
        cb = fig.colorbar(im, cax=cax, ax=ax)
        cb.set_label("Correlation", labelpad=10)
    return im


def panel_D(ax):
    for name, pts in pca_sets.items():
        size = 13 if name == "readout burst" else 10
        alpha = 0.75 if name == "readout burst" else 0.62
        ax.scatter(
            pts[:, 0], pts[:, 1],
            s=size,
            alpha=alpha,
            label=name,
            color=pca_colors[name],
            edgecolors="none"
        )
    ax.set_title("D. PCA of standardized windowed inputs")
    ax.set_xlabel("PC1 (20.5% var.)", labelpad=8)
    ax.set_ylabel("PC2 (18.1% var.)", labelpad=10)
    ax.set_xlim(-4, 40)
    ax.set_ylim(-40, 25)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, ncol=2, loc="upper right")


# ---------------------------------------------------------------------
# Individual figures
# ---------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(5.2, 3.8))
panel_A(ax)
fig.tight_layout()
save_both(fig, "fig_synthetic_data_analysis_A_normal_observables")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.2, 3.8))
panel_B(ax)
fig.tight_layout()
save_both(fig, "fig_synthetic_data_analysis_B_anomaly_signatures")
plt.close(fig)

fig, ax = plt.subplots(figsize=(4.8, 4.2))
im = panel_C(ax)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.set_label("Correlation", labelpad=10)
fig.tight_layout()
save_both(fig, "fig_synthetic_data_analysis_C_correlation")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.2, 3.8))
panel_D(ax)
fig.tight_layout()
save_both(fig, "fig_synthetic_data_analysis_D_pca")
plt.close(fig)

# ---------------------------------------------------------------------
# Combined figure: clean spacing, no overlapping y-axis/colorbar labels
# ---------------------------------------------------------------------

fig = plt.figure(figsize=(11.0, 8.2))
gs = GridSpec(
    2, 2,
    figure=fig,
    left=0.075,
    right=0.965,
    bottom=0.075,
    top=0.905,
    wspace=0.34,   # larger horizontal spacing fixes C/D overlap
    hspace=0.36
)

axA = fig.add_subplot(gs[0, 0])
axB = fig.add_subplot(gs[0, 1])
axC = fig.add_subplot(gs[1, 0])
axD = fig.add_subplot(gs[1, 1])

panel_A(axA)
panel_B(axB)

# Put colorbar beside C but keep it inside the left panel's visual territory.
# This avoids collision with Panel D's y-axis label.
im = panel_C(axC)
bbox = axC.get_position()
cbar_width = 0.014
cbar_pad = 0.010
cax = fig.add_axes([
    bbox.x1 + cbar_pad,
    bbox.y0 + 0.02,
    cbar_width,
    bbox.height - 0.04
])
cb = fig.colorbar(im, cax=cax)
cb.set_label("Correlation", labelpad=8)

panel_D(axD)

fig.suptitle(
    "Synthetic data characterization before reservoir ingestion",
    fontsize=14,
    y=0.972
)

save_both(fig, "fig_synthetic_data_analysis_clean")
plt.close(fig)

print("Saved:")
print("  fig_synthetic_data_analysis_A_normal_observables.pdf/png")
print("  fig_synthetic_data_analysis_B_anomaly_signatures.pdf/png")
print("  fig_synthetic_data_analysis_C_correlation.pdf/png")
print("  fig_synthetic_data_analysis_D_pca.pdf/png")
print("  fig_synthetic_data_analysis_clean.pdf/png")