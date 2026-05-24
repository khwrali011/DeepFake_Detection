import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.25,
    "grid.linestyle":    "--",
    "axes.labelsize":    10,
    "axes.titlesize":    11,
    "axes.titleweight":  "bold",
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "legend.framealpha": 0.6,
    "figure.dpi":        150,
})

BLUE        = "#378ADD"
PURPLE      = "#534AB7"
GREEN       = "#1D9E75"
CORAL       = "#D85A30"
GRAY        = "#888780"
AMBER       = "#BA7517"
DARK_GREEN  = "#0F6E56"

# ── Data ───────────────────────────────────────────────────────────────────────
epochs = [1, 2, 3, 4, 5]

# CNN per-epoch
dev_eer        = [6.60, 3.14, 2.87, 3.02, 2.39]
train_bal_err  = [10.81, 2.48, 1.37, 1.04, 0.86]
train_loss     = [0.3037, 0.1688, 0.1542, 0.1475, 0.1428]
dev_loss       = [0.1951, 0.1548, 0.1606, 0.1696, 0.1746]
dev_spoof_err  = [0.46, 0.28, 0.12, 0.07, 0.06]
dev_bona_raw   = [29.67, 12.40, 19.11, 21.59, 25.67]
dev_bona_tuned = [7.65, 2.90, 3.96, 3.22, 2.79]

# SVM vs CNN comparison
metrics  = ["Dev EER", "Raw bal. err", "Tuned bal. err"]
svm_vals = [21.47, 27.42, 21.25]
cnn_vals = [2.39, 12.86, 2.33]

# =============================================================================
# PLOT 1 — Dev EER across epochs
# =============================================================================
fig1, ax1 = plt.subplots(figsize=(6, 4))

ax1.plot(
    epochs,
    dev_eer,
    marker="o",
    color=BLUE,
    linewidth=2,
    markersize=6,
    label="Dev EER",
    zorder=3
)

ax1.plot(
    epochs,
    train_bal_err,
    marker="s",
    color=GRAY,
    linewidth=1.5,
    linestyle="--",
    markersize=5,
    label="Train balanced err",
    zorder=2
)

best_idx = dev_eer.index(min(dev_eer))

ax1.annotate(
    f"Best: {dev_eer[best_idx]:.2f}%",
    xy=(epochs[best_idx], dev_eer[best_idx]),
    xytext=(epochs[best_idx] - 0.7, dev_eer[best_idx] + 0.8),
    fontsize=8,
    color=BLUE,
    arrowprops=dict(
        arrowstyle="->",
        color=BLUE,
        lw=1.2
    )
)

ax1.set_title("CNN — Dev EER across epochs")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Error (%)")
ax1.set_xticks(epochs)
ax1.yaxis.set_major_formatter(
    mticker.FormatStrFormatter("%.1f%%")
)

ax1.legend()

fig1.savefig(
    "plot1_dev_eer.png",
    dpi=150,
    bbox_inches="tight"
)

# =============================================================================
# PLOT 2 — Train vs Dev Loss
# =============================================================================
fig2, ax2 = plt.subplots(figsize=(6, 4))

ax2.plot(
    epochs,
    train_loss,
    marker="o",
    color=GREEN,
    linewidth=2,
    markersize=6,
    label="Train loss",
    zorder=3
)

ax2.plot(
    epochs,
    dev_loss,
    marker="s",
    color=CORAL,
    linewidth=2,
    markersize=6,
    label="Dev loss",
    zorder=2
)

ax2.fill_between(
    epochs,
    train_loss,
    dev_loss,
    where=[d > t for d, t in zip(dev_loss, train_loss)],
    alpha=0.08,
    color=CORAL
)

min_dev_idx = dev_loss.index(min(dev_loss))

ax2.annotate(
    f"Dev min\n{dev_loss[min_dev_idx]:.4f}",
    xy=(epochs[min_dev_idx], dev_loss[min_dev_idx]),
    xytext=(
        epochs[min_dev_idx] + 0.4,
        dev_loss[min_dev_idx] + 0.018
    ),
    fontsize=8,
    color=CORAL,
    arrowprops=dict(
        arrowstyle="->",
        color=CORAL,
        lw=1.2
    )
)

ax2.set_title("CNN — Train vs Dev loss")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.set_xticks(epochs)

ax2.yaxis.set_major_formatter(
    mticker.FormatStrFormatter("%.3f")
)

ax2.legend()

fig2.savefig(
    "plot2_train_dev_loss.png",
    dpi=150,
    bbox_inches="tight"
)

# =============================================================================
# PLOT 3 — SVM vs CNN comparison
# =============================================================================
fig3, ax3 = plt.subplots(figsize=(6, 4))

x = np.arange(len(metrics))
width = 0.32

bars_svm = ax3.bar(
    x - width / 2,
    svm_vals,
    width,
    color=PURPLE,
    label="SVM",
    zorder=3,
    linewidth=0
)

bars_cnn = ax3.bar(
    x + width / 2,
    cnn_vals,
    width,
    color=BLUE,
    label="CNN",
    zorder=3,
    linewidth=0
)

for bar in bars_svm:
    ax3.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f"{bar.get_height():.1f}%",
        ha="center",
        va="bottom",
        fontsize=8,
        color=PURPLE,
        fontweight="bold"
    )

for bar in bars_cnn:
    ax3.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f"{bar.get_height():.2f}%",
        ha="center",
        va="bottom",
        fontsize=8,
        color=BLUE,
        fontweight="bold"
    )

ax3.set_title("SVM vs CNN — key metrics (dev set)")
ax3.set_ylabel("Error (%)")
ax3.set_xticks(x)
ax3.set_xticklabels(metrics)

ax3.yaxis.set_major_formatter(
    mticker.FormatStrFormatter("%.0f%%")
)

ax3.legend()

fig3.savefig(
    "plot3_svm_vs_cnn.png",
    dpi=150,
    bbox_inches="tight"
)

# =============================================================================
# PLOT 4 — Spoof vs Bonafide error
# =============================================================================
fig4, ax4 = plt.subplots(figsize=(6, 4))

ax4.plot(
    epochs,
    dev_bona_raw,
    marker="o",
    color=CORAL,
    linewidth=2,
    markersize=6,
    label="Bonafide err (raw)",
    zorder=3
)

ax4.plot(
    epochs,
    dev_spoof_err,
    marker="s",
    color=DARK_GREEN,
    linewidth=2,
    markersize=6,
    label="Spoof err (raw)",
    zorder=3
)

ax4.plot(
    epochs,
    dev_bona_tuned,
    marker="^",
    color=AMBER,
    linewidth=1.5,
    linestyle="--",
    markersize=6,
    label="Bonafide err (tuned)",
    zorder=2
)

ax4.set_title("CNN — Spoof vs Bonafide error per epoch (dev)")
ax4.set_xlabel("Epoch")
ax4.set_ylabel("Error (%)")
ax4.set_xticks(epochs)

ax4.yaxis.set_major_formatter(
    mticker.FormatStrFormatter("%.1f%%")
)

ax4.legend()

fig4.savefig(
    "plot4_spoof_vs_bonafide.png",
    dpi=150,
    bbox_inches="tight"
)

# =============================================================================
# SHOW ALL PLOTS
# =============================================================================
print("Saved all four plots successfully.")

plt.show()