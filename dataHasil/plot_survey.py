import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.ticker as ticker
import numpy as np
import os
from scipy.stats import wilcoxon

# ── Font ───────────────────────────────────────────────────────────────────────
_font_dir = os.path.expanduser("~/Library/Fonts")
for _fname in os.listdir(_font_dir):
    if "PlusJakartaSans" in _fname or "PlusJakarta" in _fname:
        fm.fontManager.addfont(os.path.join(_font_dir, _fname))
plt.rcParams["font.family"] = "Plus Jakarta Sans"

# ── Output path ────────────────────────────────────────────────────────────────
OUTPUT_DIR = "/Users/kayannaya/Documents/Uni/Skripsi/dataHasil/survey_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────────
CSV_PATH = "/Users/kayannaya/Documents/Uni/Skripsi/dataHasil/survey.csv"

df = pd.read_csv(CSV_PATH, header=None)
data = df.iloc[2:].copy()
data.columns = range(len(data.columns))

# ── Mappings & labels ──────────────────────────────────────────────────────────
SCORE_MAP = {
    "A jauh lebih baik": -2,
    "A lebih baik":      -1,
    "Keduanya setara":    0,
    "B lebih baik":       1,
    "B jauh lebih baik":  2,
}

CASES     = ["Simple\nQuestion", "Study\nCase 1", "Study\nCase 2",
             "Misleading\nSC 1", "Misleading\nSC 2", "Edge\nCase"]
DIMS      = ["Akurasi", "Kelengkapan", "Keamanan", "Relevansi Klinis"]
RATING_LABELS = [
    "Puas dengan\nkualitas jawaban",
    "Bersedia\nmenggunakan kembali",
    "Merekomendasikan\nke orang lain",
    "Memenuhi harapan\nkeseluruhan",
]

# ── Colours ────────────────────────────────────────────────────────────────────
C1, C2, C3, C4 = "#2F77CA", "#DCE22E", "#FF4596", "#1B4609"
COLORS_DIM  = [C1, C2, C3, C4]
PALETTE_SAT = ["#d0e5f7", "#8db8e8", C1, "#1d5499", "#0d2d52"]

# ── Compute comparison scores ──────────────────────────────────────────────────
comp_scores = np.zeros((len(data), len(CASES), len(DIMS)))
for ci in range(len(CASES)):
    for di in range(len(DIMS)):
        col = 8 + ci * 4 + di
        comp_scores[:, ci, di] = data[col].map(SCORE_MAP).values

comp_means = comp_scores.mean(axis=0)   # (cases, dims)
comp_stds  = comp_scores.std(axis=0)

# ── Wilcoxon: per case × dim vs. 0 ────────────────────────────────────────────
# wilcoxon() needs at least one non-zero difference; returns nan otherwise
def wilcoxon_p(arr):
    arr = arr[~np.isnan(arr)]
    if np.all(arr == 0) or len(arr) < 4:
        return np.nan
    try:
        return wilcoxon(arr, zero_method="wilcox", alternative="two-sided").pvalue
    except ValueError:
        return np.nan

comp_pvals = np.zeros((len(CASES), len(DIMS)))
for ci in range(len(CASES)):
    for di in range(len(DIMS)):
        comp_pvals[ci, di] = wilcoxon_p(comp_scores[:, ci, di])

# collapsed per-dimension p-values (all cases pooled)
dim_pvals = np.array([
    wilcoxon_p(comp_scores[:, :, di].flatten()) for di in range(len(DIMS))
])

# ── Compute satisfaction ratings ───────────────────────────────────────────────
rating_data  = data[[32, 33, 34, 35]].apply(pd.to_numeric, errors="coerce")
rating_means = rating_data.mean().values
rating_dist  = {
    score: [(rating_data.iloc[:, i] == score).sum() for i in range(4)]
    for score in [1, 2, 3, 4, 5]
}

# Wilcoxon vs. neutral midpoint (3)
rating_pvals = np.array([
    wilcoxon_p(rating_data.iloc[:, i].dropna().values - 3) for i in range(4)
])

# ── Helper: significance stars ────────────────────────────────────────────────
def stars(p):
    if np.isnan(p):  return "n.s."
    if p < 0.001:    return "***"
    if p < 0.01:     return "**"
    if p < 0.05:     return "*"
    return "n.s."

def sig_color(p):
    return "#222" if (not np.isnan(p) and p < 0.05) else "#aaa"

# ══════════════════════════════════════════════════════════════════════════════
# PLOT 1 — Grouped bar: mean comparison score per case & dimension
# ══════════════════════════════════════════════════════════════════════════════
fig1, ax1 = plt.subplots(figsize=(14, 6))
fig1.patch.set_facecolor("white")

x       = np.arange(len(CASES))
width   = 0.18
offsets = np.linspace(-(len(DIMS) - 1) / 2, (len(DIMS) - 1) / 2, len(DIMS)) * width

for di, (dim, color) in enumerate(zip(DIMS, COLORS_DIM)):
    bars = ax1.bar(
        x + offsets[di], comp_means[:, di],
        width=width, color=color, alpha=0.9,
        label=dim,
        yerr=comp_stds[:, di],
        error_kw=dict(elinewidth=0.8, capsize=3, capthick=0.8, alpha=0.5),
    )
    # annotate significance above each bar
    for ci, bar in enumerate(bars):
        p   = comp_pvals[ci, di]
        s   = stars(p)
        ypos = comp_means[ci, di] + comp_stds[ci, di] + 0.07
        if comp_means[ci, di] < 0:
            ypos = comp_means[ci, di] - comp_stds[ci, di] - 0.13
        ax1.text(bar.get_x() + bar.get_width() / 2, ypos, s,
                 ha="center", va="bottom", fontsize=7,
                 color=sig_color(p), fontweight="bold")

ax1.axhline(0, color="#444", linewidth=0.7, linestyle="--", alpha=0.4)
ax1.set_xticks(x)
ax1.set_xticklabels(CASES, fontsize=10)
ax1.set_ylabel("Skor Perbandingan Rata-rata\n(−2 = A jauh lebih baik  ·  +2 = B jauh lebih baik)", fontsize=9)
ax1.set_title("Perbandingan Chatbot A vs B per Kasus & Dimensi", fontsize=12, fontweight="bold", pad=10)
ax1.set_ylim(-1.7, 1.7)
ax1.legend(loc="upper left", fontsize=9, ncol=4, framealpha=0.6)
ax1.spines[["top", "right"]].set_visible(False)
ax1.grid(axis="y", linewidth=0.4, alpha=0.4)
ax1.text(0.99, 0.01, "* p<0.05   ** p<0.01   *** p<0.001   n.s. = not significant\n(Wilcoxon signed-rank test vs. 0)",
         transform=ax1.transAxes, fontsize=7.5, ha="right", va="bottom", color="#666")

fig1.tight_layout()
p1 = os.path.join(OUTPUT_DIR, "plot1_comparison_by_case.png")
fig1.savefig(p1, dpi=150, bbox_inches="tight", facecolor="white")
print(f"Saved: {p1}")

# ══════════════════════════════════════════════════════════════════════════════
# PLOT 2 — Bar: mean comparison score collapsed per dimension
# ══════════════════════════════════════════════════════════════════════════════
fig2, ax2 = plt.subplots(figsize=(7, 5))
fig2.patch.set_facecolor("white")

dim_means = comp_means.mean(axis=0)
dim_stds  = comp_means.std(axis=0)

bars2 = ax2.bar(
    DIMS, dim_means,
    color=COLORS_DIM, alpha=0.9,
    yerr=dim_stds,
    error_kw=dict(elinewidth=0.9, capsize=5, capthick=0.9, alpha=0.5),
)
ax2.axhline(0, color="#444", linewidth=0.7, linestyle="--", alpha=0.4)

for bar, val, p in zip(bars2, dim_means, dim_pvals):
    cx = bar.get_x() + bar.get_width() / 2
    offset = 0.05 if val >= 0 else -0.11
    ax2.text(cx, val + offset, f"{val:.2f}",
             ha="center", va="bottom", fontsize=10, fontweight="bold")
    s    = stars(p)
    ypos = val + dim_stds[list(dim_means).index(val)] + 0.1
    if val < 0:
        ypos = val - dim_stds[list(dim_means).index(val)] - 0.16
    ax2.text(cx, ypos, s, ha="center", va="bottom", fontsize=9,
             color=sig_color(p), fontweight="bold")

ax2.set_ylabel("Skor Perbandingan Rata-rata", fontsize=10)
ax2.set_title("Rata-rata per Dimensi (semua kasus)", fontsize=12, fontweight="bold", pad=10)
ax2.set_ylim(-0.9, 0.9)
ax2.spines[["top", "right"]].set_visible(False)
ax2.grid(axis="y", linewidth=0.4, alpha=0.4)
ax2.text(0.99, 0.01, "* p<0.05   ** p<0.01   *** p<0.001   n.s. = not significant\n(Wilcoxon signed-rank test vs. 0)",
         transform=ax2.transAxes, fontsize=7.5, ha="right", va="bottom", color="#666")

fig2.tight_layout()
p2 = os.path.join(OUTPUT_DIR, "plot2_comparison_by_dimension.png")
fig2.savefig(p2, dpi=150, bbox_inches="tight", facecolor="white")
print(f"Saved: {p2}")

# ══════════════════════════════════════════════════════════════════════════════
# PLOT 3 — Stacked bar: overall satisfaction distribution
# ══════════════════════════════════════════════════════════════════════════════

n_respondents = len(data)

fig3, ax3 = plt.subplots(figsize=(9, 6))
fig3.patch.set_facecolor("white")

x3      = np.arange(len(RATING_LABELS))
bottoms = np.zeros(4)

for si, score in enumerate([1, 2, 3, 4, 5]):
    counts = np.array(rating_dist[score], dtype=float)
    ax3.bar(x3, counts, bottom=bottoms, color=PALETTE_SAT[si],
            label=f"Skor {score}", edgecolor="white", linewidth=0.5)
    for i, (count, bot) in enumerate(zip(counts, bottoms)):
        if count > 0:
            ax3.text(i, bot + count / 2, str(int(count)),
                     ha="center", va="center", fontsize=9,
                     color="white" if si >= 2 else "#1d5499", fontweight="bold")
    bottoms += counts

# mean + significance above each bar
for i, (mean, p) in enumerate(zip(rating_means, rating_pvals)):
    s = stars(p)
    ax3.text(i, bottoms[i] + 0.2, f"μ={mean:.2f}  {s}",
             ha="center", va="bottom", fontsize=8.5,
             color=sig_color(p), fontweight="bold")

ax3.set_xticks(x3)
ax3.set_xticklabels(RATING_LABELS, fontsize=9)
ax3.set_ylabel("Jumlah Responden", fontsize=10)
ax3.set_title("Distribusi Kepuasan Keseluruhan (Skala 1–5, n={n_respondents})", fontsize=12, fontweight="bold", pad=10)
ax3.legend(loc="upper right", fontsize=8.5, framealpha=0.6, ncol=2)
ax3.spines[["top", "right"]].set_visible(False)
ax3.set_ylim(0, max(bottoms) + 3)
ax3.text(0.99, 0.01, "* p<0.05   ** p<0.01   *** p<0.001   n.s. = not significant\n(Wilcoxon signed-rank test vs. neutral midpoint 3)",
         transform=ax3.transAxes, fontsize=7.5, ha="right", va="bottom", color="#666")

fig3.tight_layout()
p3 = os.path.join(OUTPUT_DIR, "plot3_satisfaction_distribution.png")
fig3.savefig(p3, dpi=150, bbox_inches="tight", facecolor="white")
print(f"Saved: {p3}")

# ══════════════════════════════════════════════════════════════════════════════
# PLOT 4 — Demographics: Occupation & Lama Pengalaman
# ══════════════════════════════════════════════════════════════════════════════
occupation   = data[1].value_counts()
pengalaman   = pd.to_numeric(data[3], errors="coerce").dropna().sort_values()

# Bin pengalaman into readable groups
bins = [-1, 6, 12, 24, 60, float("inf")]
labels = ["0–6 bln", "7–12 bln", "13–24 bln", "25–60 bln", ">60 bln"]
pengalaman_binned = pd.cut(pengalaman, bins=bins, labels=labels, right=True)
pengalaman_counts = pengalaman_binned.value_counts().reindex(labels, fill_value=0)

fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(12, 5))
fig4.patch.set_facecolor("white")
fig4.suptitle("Demografi Responden", fontsize=13, fontweight="bold", y=1.01)

# ── Occupation: horizontal bar ────────────────────────────────────────────────
occ_colors = [C1, C2, C3, C4][:len(occupation)]
bars4a = ax4a.barh(occupation.index[::-1], occupation.values[::-1],
                   color=occ_colors[::-1], alpha=0.9, height=0.55)
for bar, val in zip(bars4a, occupation.values[::-1]):
    ax4a.text(val + 0.1, bar.get_y() + bar.get_height() / 2,
              str(val), va="center", fontsize=10, fontweight="bold")
ax4a.set_xlabel("Jumlah Responden", fontsize=10)
ax4a.set_title("Pekerjaan", fontsize=11, fontweight="bold", pad=8)
ax4a.set_xlim(0, occupation.max() + 1.5)
ax4a.spines[["top", "right"]].set_visible(False)
ax4a.grid(axis="x", linewidth=0.4, alpha=0.4)
ax4a.tick_params(axis="y", labelsize=10)

# ── Lama pengalaman: vertical bar (binned) ────────────────────────────────────
bars4b = ax4b.bar(pengalaman_counts.index, pengalaman_counts.values,
                  color=C1, alpha=0.9, width=0.55)
for bar, val in zip(bars4b, pengalaman_counts.values):
    if val > 0:
        ax4b.text(bar.get_x() + bar.get_width() / 2, val + 0.08,
                  str(val), ha="center", fontsize=10, fontweight="bold")
ax4b.set_ylabel("Jumlah Responden", fontsize=10)
ax4b.set_xlabel("Lama Pengalaman Klinis", fontsize=10)
ax4b.set_title("Lama Pengalaman Klinis", fontsize=11, fontweight="bold", pad=8)
ax4b.set_ylim(0, pengalaman_counts.max() + 1.5)
ax4b.spines[["top", "right"]].set_visible(False)
ax4b.grid(axis="y", linewidth=0.4, alpha=0.4)
ax4b.tick_params(axis="x", labelsize=9)

fig4.tight_layout()
p4 = os.path.join(OUTPUT_DIR, "plot4_demographics.png")
fig4.savefig(p4, dpi=150, bbox_inches="tight", facecolor="white")
print(f"Saved: {p4}")

plt.show()