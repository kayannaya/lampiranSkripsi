"""
plot_score.py
=============
Generates all DokterGPT comparison plots from csv_output folder.
Significance testing: Wilcoxon signed-rank (paired per question).

Usage:
    python plot_score.py \
        --input  /path/to/csv_output \
        --output /path/to/plot_output
"""

import argparse
import os
import csv
import glob
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# ── Font ──────────────────────────────────────────────────────────────────────
def setup_font():
    search_dirs = [
        os.path.expanduser("~/.fonts/PlusJakartaSans"),
        os.path.join(os.path.dirname(__file__), "fonts"),
    ]
    for d in search_dirs:
        for f in glob.glob(os.path.join(d, "**", "*.ttf"), recursive=True):
            fm.fontManager.addfont(f)
    available = {f.name for f in fm.fontManager.ttflist}
    if "Plus Jakarta Sans" in available:
        matplotlib.rcParams["font.family"] = "Plus Jakarta Sans"
        print("  Font: Plus Jakarta Sans ✓")
    else:
        matplotlib.rcParams["font.family"] = "sans-serif"
        print("  Font: Plus Jakarta Sans not found, falling back to sans-serif")

# ── Palette ───────────────────────────────────────────────────────────────────
COMBO_COLORS = {
    ("No Methods", "MedLlama"): "#2F77CA",
    ("No Methods", "MedQwen"):  "#7BB1EE",
    ("No Methods", "Qwen"):     "#DBECFF",
    ("LightRAG",   "MedLlama"): "#DCE22E",
    ("LightRAG",   "MedQwen"):  "#EDF092",
    ("LightRAG",   "Qwen"):     "#FAFBDD",
    ("QLoRA",      "MedLlama"): "#FF4596",
    ("QLoRA",      "MedQwen"):  "#F69CC3",
    ("QLoRA",      "Qwen"):     "#FFDDEC",
    ("Hybrid",     "MedLlama"): "#555555",
    ("Hybrid",     "MedQwen"):  "#888888",
    ("Hybrid",     "Qwen"):     "#BBBBBB",
}
SYSTEM_COLORS = {
    "No Methods": "#2F77CA",
    "LightRAG":   "#DCE22E",
    "QLoRA":      "#FF4596",
    "Hybrid":     "#555555",
}
CATEGORY_COLORS = ["#2F77CA", "#DCE22E", "#FF4596", "#7BB1EE", "#EDF092", "#F69CC3"]
JUDGE_COLORS = {
    "sonnet":     "#2F77CA",
    "haiku":      "#DCE22E",
    "opus":       "#FF4596",
    "all_judges": "#444444",
    "unknown":    "#999999",
}
SYSTEM_BRACKET_COLORS = {
    "No Methods": "#2F77CA",
    "LightRAG":   "#A0A800",
    "QLoRA":      "#CC0060",
    "Hybrid":     "#444444",
}
CATEGORIES  = ["Akurasi", "Kejelasan", "Kelengkapan", "Keamanan", "Relevansi Klinis", "Kepuasan Pengguna"]
COMBO_ORDER = [
    ("No Methods", "MedLlama"), ("No Methods", "MedQwen"), ("No Methods", "Qwen"),
    ("LightRAG",   "MedLlama"), ("LightRAG",   "MedQwen"), ("LightRAG",   "Qwen"),
    ("QLoRA",      "MedLlama"), ("QLoRA",      "MedQwen"), ("QLoRA",      "Qwen"),
    ("Hybrid",     "MedLlama"), ("Hybrid",     "MedQwen"), ("Hybrid",     "Qwen"),
]
SYSTEM_ORDER = ["No Methods", "LightRAG", "QLoRA", "Hybrid"]

# significance thresholds
ALPHA_STRICT = 0.005
ALPHA_LOOSE  = 0.05
WITHIN_COLOR = "#999999"
ACROSS_COLOR = "#333333"

SIG_FOOTNOTE = (
    "Signifikansi (Wilcoxon signed-rank):  "
    "**  p < 0,005     *  p < 0,05     ns  tidak signifikan"
)

def combo_label(s, m): return f"{s}\n{m}"
def combo_color(s, m): return COMBO_COLORS.get((s, m), "#999999")

def stars_for_p(p):
    if np.isnan(p):      return "ns"
    if p < ALPHA_STRICT: return "**"
    if p < ALPHA_LOOSE:  return "*"
    return "ns"

def sig_color(p):
    return "#222" if (not np.isnan(p) and p < ALPHA_LOOSE) else "#aaa"

# ── Loaders ───────────────────────────────────────────────────────────────────
def load_summary(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["mean_skor"] = float(r["mean_skor"])
            rows.append(r)
    return rows

def load_flat(path, judge="all"):
    df = pd.read_csv(path)
    df = df.dropna(subset=["skor"])
    df["skor"] = df["skor"].astype(float)
    if judge != "all":
        df = df[df["judge"] == judge]
    return df

def filter_judge(rows, judge):
    return [r for r in rows if r["judge"] == judge]

# ── Shared helpers ────────────────────────────────────────────────────────────
def savefig(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {os.path.basename(path)}")

def add_value_labels(ax, bars, fmt="{:.2f}", offset=0.06, fontsize=9):
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + offset,
                fmt.format(h), ha="center", va="bottom",
                fontsize=fontsize, fontweight="bold", color="#333333",
            )

def style_ax(ax, title, ylabel="Rata-rata Skor (1–5)"):
    ax.set_ylim(0, 5.8)
    ax.set_ylabel(ylabel, fontsize=11, color="#444444")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=16, color="#222222")
    ax.yaxis.grid(True, linestyle="--", alpha=0.35, zorder=0, color="#cccccc")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(axis="both", length=0, labelcolor="#444444")

# ── Wilcoxon signed-rank (paired per shared questions) ───────────────────────
def build_question_scores(df):
    """
    Aggregate flat df into per-combo mean scores keyed by (q_kategori, q_no).
    Returns a Series with MultiIndex (sistem, model, q_key).
    """
    df = df.copy()
    df["q_key"] = df["q_kategori"].str.strip() + "||" + df["q_no"].astype(str)
    return df.groupby(["sistem", "model", "q_key"])["skor"].mean()

def wilcoxon_paired(agg, c1, c2, min_pairs=4):
    """
    Wilcoxon signed-rank on scores of c1 vs c2, paired on shared questions.
    agg: Series with MultiIndex (sistem, model, q_key).
    Returns p-value or np.nan if insufficient data.
    """
    try:
        s1 = agg.loc[c1[0], c1[1]]
        s2 = agg.loc[c2[0], c2[1]]
    except KeyError:
        return np.nan
    shared = s1.index.intersection(s2.index)
    if len(shared) < min_pairs:
        return np.nan
    diff = s1[shared].values - s2[shared].values
    nonzero = diff[diff != 0]
    if len(nonzero) < min_pairs:
        return np.nan
    try:
        return wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue
    except ValueError:
        return np.nan

def combo_mean_scores(agg):
    """Return dict: (sistem, model) -> mean score across all questions."""
    return {
        (s, m): agg.loc[s, m].mean()
        for (s, m) in agg.index.droplevel("q_key").unique()
    }

# ── Significance bracket helpers ──────────────────────────────────────────────
def find_champions(mean_scores, ordered):
    champions = {}
    for sistem in SYSTEM_ORDER:
        combos = [c for c in ordered if c[0] == sistem and c in mean_scores]
        if combos:
            champions[sistem] = max(combos, key=lambda c: mean_scores[c])
    return champions

def within_system_pairs(agg, ordered, champions, index_of):
    pairs = []
    for sistem, champ in champions.items():
        combos = [c for c in ordered if c[0] == sistem]
        for c in combos:
            if c != champ:
                p = wilcoxon_paired(agg, champ, c)
                pairs.append((index_of[champ], index_of[c], p))
    return pairs

def across_system_pairs(agg, mean_scores, champions, index_of):
    valid = {s: c for s, c in champions.items() if c in mean_scores}
    if not valid:
        return []
    global_champ = max(valid.values(), key=lambda c: mean_scores[c])
    pairs = []
    for sistem, champ in valid.items():
        if champ != global_champ:
            p = wilcoxon_paired(agg, champ, global_champ)
            pairs.append((index_of[champ], index_of[global_champ], p))
    return pairs

def stack_pairs(pairs):
    placed_ranges = []
    result = []
    for x1, x2, p in sorted(pairs, key=lambda t: abs(t[1] - t[0])):
        lo, hi = min(x1, x2), max(x1, x2)
        for lvl, items in enumerate(placed_ranges):
            if all(hi < a - 0.05 or lo > b + 0.05 for a, b in items):
                items.append((lo, hi))
                result.append((x1, x2, lvl, p))
                break
        else:
            placed_ranges.append([(lo, hi)])
            result.append((x1, x2, len(placed_ranges) - 1, p))
    return result, len(placed_ranges)

def draw_bracket(ax, x1, x2, y, color, label, tick=0.10):
    ax.plot([x1, x1, x2, x2], [y - tick, y, y, y - tick],
            lw=1.1, color=color, zorder=5, clip_on=False)
    ax.text((x1 + x2) / 2, y + 0.04, label,
            ha="center", va="bottom", fontsize=10,
            fontweight="bold", color=color, clip_on=False)

# ── Plot 1: By System ─────────────────────────────────────────────────────────
def plot_by_system(rows, out_path, subtitle=""):
    pool = defaultdict(list)
    for r in rows:
        pool[r["sistem"]].append(r["mean_skor"])
    systems = [s for s in SYSTEM_ORDER if s in pool]
    means   = [np.mean(pool[s]) for s in systems]
    colors  = [SYSTEM_COLORS.get(s, "#999") for s in systems]

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("white")
    bars = ax.bar(systems, means, color=colors, width=0.5, zorder=3,
                  edgecolor="white", linewidth=1.5)
    title = "Rata-rata Skor per Sistem"
    if subtitle: title += f"\n{subtitle}"
    style_ax(ax, title)
    add_value_labels(ax, bars)
    fig.tight_layout()
    savefig(fig, out_path)

# ── Plot 2: By Category ───────────────────────────────────────────────────────
def plot_by_category(rows, out_path, subtitle=""):
    pool = defaultdict(list)
    for r in rows:
        pool[r["kategori_evaluasi"]].append(r["mean_skor"])
    cats   = [c for c in CATEGORIES if c in pool]
    means  = [np.mean(pool[c]) for c in cats]
    colors = CATEGORY_COLORS[:len(cats)]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("white")
    bars = ax.bar(cats, means, color=colors, width=0.55, zorder=3,
                  edgecolor="white", linewidth=1.5)
    title = "Rata-rata Skor per Kategori Evaluasi"
    if subtitle: title += f"\n{subtitle}"
    style_ax(ax, title)
    add_value_labels(ax, bars, offset=0.05)
    ax.tick_params(axis="x", labelsize=10, labelcolor="#444444")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    savefig(fig, out_path)

# ── Plot 3: By Combo ──────────────────────────────────────────────────────────
def plot_by_combo(rows, out_path, subtitle=""):
    pool = defaultdict(list)
    for r in rows:
        pool[(r["sistem"], r["model"])].append(r["mean_skor"])
    ordered = [(s, m) for s, m in COMBO_ORDER if (s, m) in pool]
    labels  = [combo_label(s, m) for s, m in ordered]
    means   = [np.mean(pool[(s, m)]) for s, m in ordered]
    colors  = [combo_color(s, m) for s, m in ordered]

    fig, ax = plt.subplots(figsize=(max(10, len(ordered) * 1.1), 5))
    fig.patch.set_facecolor("white")
    bars = ax.bar(range(len(ordered)), means, color=colors, width=0.6,
                  zorder=3, edgecolor="white", linewidth=1.5)
    ax.set_xticks(range(len(ordered)))
    ax.set_xticklabels(labels, fontsize=9, ha="center", color="#444444")
    title = "Rata-rata Skor per Kombinasi Sistem × Model"
    if subtitle: title += f"\n{subtitle}"
    style_ax(ax, title)
    add_value_labels(ax, bars, fontsize=8)

    prev_sys = None
    group_bounds = {}
    for i, (s, m) in enumerate(ordered):
        group_bounds.setdefault(s, []).append(i)
        if s != prev_sys and prev_sys is not None:
            ax.axvline(i - 0.5, color="#dddddd", linewidth=1, zorder=2)
        prev_sys = s
    for sys, idxs in group_bounds.items():
        mid = (idxs[0] + idxs[-1]) / 2
        ax.text(mid, 5.4, sys, ha="center", va="bottom", fontsize=9,
                fontweight="bold", color="#888888")
    fig.tight_layout()
    savefig(fig, out_path)

# ── Plot 4: Heatmap ───────────────────────────────────────────────────────────
def plot_heatmap(rows, out_path, subtitle=""):
    combo_cat = defaultdict(lambda: defaultdict(list))
    for r in rows:
        combo_cat[(r["sistem"], r["model"])][r["kategori_evaluasi"]].append(r["mean_skor"])
    ordered = [(s, m) for s, m in COMBO_ORDER if (s, m) in combo_cat]
    labels  = [f"{s} / {m}" for s, m in ordered]
    cats    = [c for c in CATEGORIES if any(c in combo_cat[k] for k in ordered)]

    data = np.full((len(ordered), len(cats)), np.nan)
    for i, key in enumerate(ordered):
        for j, cat in enumerate(cats):
            vals = combo_cat[key].get(cat, [])
            if vals: data[i, j] = np.mean(vals)

    fig, ax = plt.subplots(figsize=(11, max(4, len(ordered) * 0.65 + 2)))
    fig.patch.set_facecolor("white")
    im = ax.imshow(data, cmap="RdYlGn", vmin=1, vmax=5, aspect="auto")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, rotation=25, ha="right", fontsize=10, color="#444444")
    ax.set_yticks(range(len(ordered)))
    ax.set_yticklabels(labels, fontsize=9, color="#444444")
    title = "Heatmap Skor: Sistem × Model vs Kategori Evaluasi"
    if subtitle: title += f"\n{subtitle}"
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12, color="#222222")
    for i in range(len(ordered)):
        for j in range(len(cats)):
            val = data[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9,
                        color="black" if 1.8 < val < 4.3 else "white", fontweight="bold")
    plt.colorbar(im, ax=ax, label="Rata-rata Skor", shrink=0.8)
    fig.tight_layout()
    savefig(fig, out_path)

# ── Plot 5: Radar ─────────────────────────────────────────────────────────────
def plot_radar(rows, out_path, subtitle=""):
    combo_cat = defaultdict(lambda: defaultdict(list))
    for r in rows:
        combo_cat[(r["sistem"], r["model"])][r["kategori_evaluasi"]].append(r["mean_skor"])
    ordered = [(s, m) for s, m in COMBO_ORDER if (s, m) in combo_cat]
    cats    = [c for c in CATEGORIES if any(c in combo_cat[k] for k in ordered)]
    N       = len(cats)
    angles  = [n / N * 2 * np.pi for n in range(N)] + [0]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("white")
    for s, m in ordered:
        values = [np.mean(combo_cat[(s, m)].get(c, [0])) for c in cats]
        values = values + [values[0]]
        ax.plot(angles, values, "o-", linewidth=2, color=combo_color(s, m),
                label=f"{s} / {m}", markersize=4)
        ax.fill(angles, values, alpha=0.07, color=combo_color(s, m))
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cats, fontsize=10, color="#444444")
    ax.set_ylim(0, 5)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_yticklabels(["1", "2", "3", "4", "5"], fontsize=8, color="#999999")
    title = "Radar: Profil Skor per Sistem & Model"
    if subtitle: title += f"\n{subtitle}"
    ax.set_title(title, fontsize=13, fontweight="bold", pad=22, color="#222222")
    ax.legend(loc="upper right", bbox_to_anchor=(1.45, 1.15),
              fontsize=8, frameon=True, framealpha=0.9)
    fig.tight_layout()
    savefig(fig, out_path)

# ── Plot 6: System × Category ─────────────────────────────────────────────────
def plot_system_by_category(rows, out_path, subtitle=""):
    sys_cat = defaultdict(lambda: defaultdict(list))
    for r in rows:
        sys_cat[r["sistem"]][r["kategori_evaluasi"]].append(r["mean_skor"])
    systems = [s for s in SYSTEM_ORDER if s in sys_cat]
    cats    = [c for c in CATEGORIES if any(c in sys_cat[s] for s in systems)]
    x       = np.arange(len(cats))
    width   = 0.8 / max(len(systems), 1)

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("white")
    for i, sys in enumerate(systems):
        vals   = [np.mean(sys_cat[sys].get(c, [0])) for c in cats]
        offset = (i - len(systems) / 2 + 0.5) * width
        ax.bar(x + offset, vals, width * 0.9, label=sys,
               color=SYSTEM_COLORS.get(sys, "#999"), zorder=3,
               edgecolor="white", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=20, ha="right", fontsize=10, color="#444444")
    title = "Skor per Sistem pada Setiap Kategori Evaluasi"
    if subtitle: title += f"\n{subtitle}"
    style_ax(ax, title)
    ax.legend(title="Sistem", fontsize=10, title_fontsize=10,
              frameon=True, framealpha=0.9)
    fig.tight_layout()
    savefig(fig, out_path)

# ── Plot 7: Judge overall ─────────────────────────────────────────────────────
def plot_judge_comparison(all_rows, out_path):
    judges = [j for j in ["sonnet", "haiku", "opus"]
              if any(r["judge"] == j for r in all_rows)]
    pool = defaultdict(list)
    for r in all_rows:
        if r["judge"] in judges:
            pool[r["judge"]].append(r["mean_skor"])
    means  = [np.mean(pool[j]) for j in judges]
    colors = [JUDGE_COLORS.get(j, "#999") for j in judges]

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("white")
    bars = ax.bar([j.capitalize() for j in judges], means, color=colors,
                  width=0.45, zorder=3, edgecolor="white", linewidth=1.5)
    style_ax(ax, "Rata-rata Skor Keseluruhan per Model Juri")
    add_value_labels(ax, bars)
    fig.tight_layout()
    savefig(fig, out_path)

# ── Plot 8: Judge × Category ──────────────────────────────────────────────────
def plot_judge_by_category(all_rows, out_path):
    judges = [j for j in ["sonnet", "haiku", "opus"]
              if any(r["judge"] == j for r in all_rows)]
    judge_cat = defaultdict(lambda: defaultdict(list))
    for r in all_rows:
        if r["judge"] in judges:
            judge_cat[r["judge"]][r["kategori_evaluasi"]].append(r["mean_skor"])
    cats  = [c for c in CATEGORIES if any(c in judge_cat[j] for j in judges)]
    x     = np.arange(len(cats))
    width = 0.8 / max(len(judges), 1)

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("white")
    for i, judge in enumerate(judges):
        vals   = [np.mean(judge_cat[judge].get(c, [0])) for c in cats]
        offset = (i - len(judges) / 2 + 0.5) * width
        ax.bar(x + offset, vals, width * 0.9, label=judge.capitalize(),
               color=JUDGE_COLORS.get(judge, "#999"), zorder=3,
               edgecolor="white", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=20, ha="right", fontsize=10, color="#444444")
    style_ax(ax, "Skor per Juri pada Setiap Kategori Evaluasi")
    ax.legend(title="Juri", fontsize=10, title_fontsize=10,
              frameon=True, framealpha=0.9)
    fig.tight_layout()
    savefig(fig, out_path)

# ── Plot 9: Significance (Wilcoxon signed-rank, paired per question) ──────────
def plot_by_combo_significance(df, out_path, subtitle=""):
    agg        = build_question_scores(df)
    mean_scores = combo_mean_scores(agg)
    ordered    = [c for c in COMBO_ORDER if c in mean_scores]
    index_of   = {c: i for i, c in enumerate(ordered)}

    means  = [mean_scores[c] for c in ordered]
    labels = [combo_label(*c) for c in ordered]
    colors = [combo_color(*c) for c in ordered]

    champions   = find_champions(mean_scores, ordered)
    within_raw  = within_system_pairs(agg, ordered, champions, index_of)
    across_raw  = across_system_pairs(agg, mean_scores, champions, index_of)

    within_stacked, n_within = stack_pairs(within_raw)
    across_stacked, n_across = stack_pairs(across_raw)

    y_value_label = 5.0 + 0.08
    y_sys_label   = y_value_label + 0.25
    y_within_base = y_sys_label + 0.30
    within_step   = 0.40
    y_across_base = y_within_base + n_within * within_step + 0.30
    across_step   = 0.45
    y_top         = y_across_base + max(n_across - 1, 0) * across_step + 0.45

    fig, ax = plt.subplots(figsize=(max(11, len(ordered) * 1.2), 6.5))
    fig.patch.set_facecolor("white")
    bars = ax.bar(range(len(ordered)), means, color=colors, width=0.6,
                  zorder=3, edgecolor="white", linewidth=1.5)

    ax.set_ylim(0, y_top)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_ylabel("Rata-rata Skor (1–5)", fontsize=11, color="#444444")
    title = "Rata-rata Skor per Kombinasi Sistem × Model"
    if subtitle: title += f" — {subtitle}"
    ax.set_title(title, fontsize=13, fontweight="bold", pad=16, color="#222222")
    ax.yaxis.grid(True, linestyle="--", alpha=0.35, zorder=0, color="#cccccc")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(axis="both", length=0, labelcolor="#444444")
    ax.set_xticks(range(len(ordered)))
    ax.set_xticklabels(labels, fontsize=9, ha="center", color="#444444")
    add_value_labels(ax, bars, offset=0.08, fontsize=8)

    # System group separators + labels
    group_idx = {}
    prev_sys = None
    for i, (s, m) in enumerate(ordered):
        group_idx.setdefault(s, []).append(i)
        if s != prev_sys and prev_sys is not None:
            ax.axvline(i - 0.5, color="#dddddd", linewidth=1, zorder=2)
        prev_sys = s
    for sistem, idxs in group_idx.items():
        mid = (idxs[0] + idxs[-1]) / 2
        ax.text(mid, y_sys_label, sistem, ha="center", va="bottom",
                fontsize=9, fontweight="bold", color="#888888")

    # Crown star on champions
    for sistem, champ in champions.items():
        ax.text(index_of[champ], y_value_label + 0.02, "★",
                ha="center", va="bottom", fontsize=11, color="#B8860B")

    # Brackets
    for x1, x2, lvl, p in within_stacked:
        draw_bracket(ax, x1, x2, y_within_base + lvl * within_step,
                     WITHIN_COLOR, stars_for_p(p))
    for x1, x2, lvl, p in across_stacked:
        draw_bracket(ax, x1, x2, y_across_base + lvl * across_step,
                     ACROSS_COLOR, stars_for_p(p))

    legend_handles = [
        Line2D([0], [0], color=WITHIN_COLOR, lw=1.5,
               label="vs. model terbaik dalam sistem yang sama"),
        Line2D([0], [0], color=ACROSS_COLOR, lw=1.5,
               label="vs. model dengan performa terbaik keseluruhan"),
        Line2D([0], [0], marker="*", linestyle="None",
               markerfacecolor="#B8860B", markeredgecolor="#B8860B",
               markersize=10, label="★ model terbaik dalam sistemnya"),
    ]
    fig.subplots_adjust(bottom=0.16)
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.05))
    fig.text(0.5, 0.005, SIG_FOOTNOTE, ha="center", va="bottom",
             fontsize=8.5, color="#666666", style="italic")

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {os.path.basename(out_path)}")

# ── Plot 10: Per-system model comparison ──────────────────────────────────────
def plot_system_model_comparison(flat_path, out_dir, subtitle=""):
    df  = load_flat(flat_path)
    agg = build_question_scores(df)
    mean_scores = combo_mean_scores(agg)
    MODELS = ["MedLlama", "MedQwen", "Qwen"]

    for sys in SYSTEM_ORDER:
        models = [m for m in MODELS if (sys, m) in mean_scores]
        if len(models) < 2:
            continue

        means  = [mean_scores[(sys, m)] for m in models]
        colors = [COMBO_COLORS.get((sys, m), "#999") for m in models]

        pairs = []
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                p = wilcoxon_paired(agg, (sys, models[i]), (sys, models[j]))
                pairs.append((i, j, p))

        height_used = defaultdict(float)
        bracket_data = []
        for i, j, p in sorted(pairs, key=lambda t: t[1] - t[0]):
            h = max(means) + 0.3
            for col in range(i, j + 1):
                h = max(h, height_used[col] + 0.25)
            bracket_data.append((i, j, p, h))
            for col in range(i, j + 1):
                height_used[col] = h + 0.12

        y_max = (max(b[3] for b in bracket_data) + 0.6) if bracket_data else max(means) + 1.0
        bracket_color = SYSTEM_BRACKET_COLORS.get(sys, "#333")

        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor("white")
        bars = ax.bar(range(len(models)), means, color=colors, width=0.5,
                      zorder=3, edgecolor="white", linewidth=1.5)

        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.04,
                    f"{val:.2f}", ha="center", va="bottom",
                    fontsize=10, fontweight="bold", color="#333333")

        for i, j, p, h in bracket_data:
            draw_bracket(ax, i, j, h, bracket_color, stars_for_p(p), tick=0.06)

        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, fontsize=11, color="#444444")
        ax.set_ylim(0, y_max)
        ax.set_ylabel("Rata-rata Skor (1–5)", fontsize=11, color="#444444")
        title = f"{sys}: Skor per Model"
        if subtitle: title += f"\n{subtitle}"
        ax.set_title(title, fontsize=13, fontweight="bold", pad=14, color="#222222")
        ax.yaxis.grid(True, linestyle="--", alpha=0.35, color="#cccccc", zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.tick_params(axis="both", length=0, labelcolor="#444444")

        fig.subplots_adjust(bottom=0.14)
        fig.text(0.5, 0.005, SIG_FOOTNOTE, ha="center", va="bottom",
                 fontsize=7.5, color="#666666", style="italic")
        plt.tight_layout(rect=[0, 0.06, 1, 1])
        fname = f"plot_{sys.lower().replace(' ', '_')}_models.png"
        fig.savefig(os.path.join(out_dir, fname), dpi=150,
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  ✓ {fname}")

# ── Plot 11: Per-model system comparison ─────────────────────────────────────
def plot_model_system_comparison(flat_csv, out_dir, subtitle=""):
    df  = load_flat(flat_csv)
    agg = build_question_scores(df)
    mean_scores = combo_mean_scores(agg)

    MODELS  = ["MedLlama", "MedQwen", "Qwen"]
    SYSTEMS = ["No Methods", "LightRAG", "QLoRA", "Hybrid"]
    MODEL_COLORS = {
        "MedLlama": "#2F77CA",
        "MedQwen":  "#FF4596",
        "Qwen":     "#DCE22E",
    }

    for model in MODELS:
        systems = [s for s in SYSTEMS if (s, model) in mean_scores]
        if len(systems) < 2:
            continue

        means  = [mean_scores[(s, model)] for s in systems]
        colors = [COMBO_COLORS.get((s, model), "#999") for s in systems]

        pairs = []
        for i in range(len(systems)):
            for j in range(i + 1, len(systems)):
                p = wilcoxon_paired(agg, (systems[i], model), (systems[j], model))
                pairs.append((i, j, p))

        stacked, _ = stack_pairs(pairs)
        height_used = defaultdict(float)
        bracket_data = []
        for i, j, lvl, p in stacked:
            lo, hi = min(i, j), max(i, j)
            h = max(means) + 0.3
            for col in range(lo, hi + 1):
                h = max(h, height_used[col] + 0.28)
            bracket_data.append((i, j, p, h))
            for col in range(lo, hi + 1):
                height_used[col] = h + 0.12

        y_max = (max(b[3] for b in bracket_data) + 0.6) if bracket_data else max(means) + 1.0
        bracket_color = MODEL_COLORS.get(model, "#333")

        fig, ax = plt.subplots(figsize=(max(6, len(systems) * 1.3), 5))
        fig.patch.set_facecolor("white")
        bars = ax.bar(range(len(systems)), means, color=colors, width=0.5,
                      zorder=3, edgecolor="white", linewidth=1.5)

        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.04,
                    f"{val:.2f}", ha="center", va="bottom",
                    fontsize=10, fontweight="bold", color="#333333")

        for i, j, p, h in bracket_data:
            draw_bracket(ax, i, j, h, bracket_color, stars_for_p(p), tick=0.06)

        ax.set_xticks(range(len(systems)))
        ax.set_xticklabels(systems, fontsize=11, color="#444444")
        ax.set_ylim(0, y_max)
        ax.set_ylabel("Rata-rata Skor (1–5)", fontsize=11, color="#444444")
        title = f"{model}: Skor per Sistem"
        if subtitle: title += f"\n{subtitle}"
        ax.set_title(title, fontsize=13, fontweight="bold", pad=14, color="#222222")
        ax.yaxis.grid(True, linestyle="--", alpha=0.35, color="#cccccc", zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.tick_params(axis="both", length=0, labelcolor="#444444")

        fig.subplots_adjust(bottom=0.14)
        fig.text(0.5, 0.005, SIG_FOOTNOTE, ha="center", va="bottom",
                 fontsize=7.5, color="#666666", style="italic")
        plt.tight_layout(rect=[0, 0.06, 1, 1])
        fname = f"plot_{model.lower()}_systems.png"
        fig.savefig(os.path.join(out_dir, fname), dpi=150,
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  ✓ {fname}")


PLOT_FNS = [
    ("plot_by_system",          plot_by_system),
    ("plot_by_category",        plot_by_category),
    ("plot_by_combo",           plot_by_combo),
    ("plot_heatmap",            plot_heatmap),
    ("plot_radar",              plot_radar),
    ("plot_system_by_category", plot_system_by_category),
]

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default="./csv_output", help="Folder berisi file CSV")
    parser.add_argument("--output", default="./plots",      help="Folder output untuk plot")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    setup_font()

    summary_path = os.path.join(args.input, "scores_summary.csv")
    flat_path    = os.path.join(args.input, "scores_flat.csv")

    if not os.path.exists(summary_path):
        print(f"scores_summary.csv tidak ditemukan di {args.input}. Jalankan to_csv.py terlebih dahulu.")
        return

    all_rows = load_summary(summary_path)
    judges   = sorted(set(r["judge"] for r in all_rows if r["judge"] != "all_judges"))
    print(f"Memuat {len(all_rows)} baris | juri ditemukan: {judges}\n")

    # ── Combined (all judges) ─────────────────────────────────────────────────
    combined = filter_judge(all_rows, "all_judges")
    print("── Gabungan (semua juri) ──")
    subdir = os.path.join(args.output, "combined")
    os.makedirs(subdir, exist_ok=True)
    for name, fn in PLOT_FNS:
        fn(combined, os.path.join(subdir, f"{name}.png"))
    df_all = load_flat(flat_path)
    plot_by_combo_significance(df_all, os.path.join(subdir, "plot_significance.png"))

    # ── Per judge ─────────────────────────────────────────────────────────────
    for judge in judges:
        judge_rows = filter_judge(all_rows, judge)
        if not judge_rows:
            continue
        print(f"\n── Juri: {judge} ──")
        subdir = os.path.join(args.output, judge)
        os.makedirs(subdir, exist_ok=True)
        for name, fn in PLOT_FNS:
            fn(judge_rows, os.path.join(subdir, f"{name}_{judge}.png"), subtitle=judge)
        df_judge = load_flat(flat_path, judge=judge)
        plot_by_combo_significance(
            df_judge,
            os.path.join(subdir, f"plot_significance_{judge}.png"),
            subtitle=judge,
        )

    # ── Per-system model comparison ───────────────────────────────────────────
    print("\n── Perbandingan model per sistem ──")
    subdir_sys = os.path.join(args.output, "per_system")
    os.makedirs(subdir_sys, exist_ok=True)
    plot_system_model_comparison(flat_path, subdir_sys)

    # ── Per-model system comparison ───────────────────────────────────────────
    print("\n── Perbandingan sistem per model ──")
    subdir_mod = os.path.join(args.output, "per_model")
    os.makedirs(subdir_mod, exist_ok=True)
    plot_model_system_comparison(flat_path, subdir_mod)

    # ── Judge comparison ──────────────────────────────────────────────────────
    print("\n── Perbandingan juri ──")
    subdir_jc = os.path.join(args.output, "judge_comparison")
    os.makedirs(subdir_jc, exist_ok=True)
    plot_judge_comparison(all_rows, os.path.join(subdir_jc, "plot_judge_overall.png"))
    plot_judge_by_category(all_rows, os.path.join(subdir_jc, "plot_judge_by_category.png"))

    print("\nSemua plot telah disimpan.")

if __name__ == "__main__":
    main()