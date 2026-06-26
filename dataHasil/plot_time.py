"""
usage:
    python /Users/kayannaya/Documents/Uni/Skripsi/dataHasil/plot_time.py \
        --input  /Users/kayannaya/Documents/Uni/Skripsi/dataHasil/Skripsi.xlsx \
        --output /Users/kayannaya/Documents/Uni/Skripsi/dataHasil/plot_output_time
"""

import argparse
import os
import glob

import numpy as np
import pandas as pd
import openpyxl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ── Font ──────────────────────────────────────────────────────────────────────
def setup_font():
    search_dirs = [
        os.path.expanduser("~/.fonts/PlusJakartaSans"),
        os.path.expanduser("~/Library/Fonts"),
        os.path.join(os.path.dirname(__file__), "fonts"),
    ]
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for f in glob.glob(os.path.join(d, "**", "*.ttf"), recursive=True):
            if "Jakarta" in f:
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
    ("LightRAG",   "MedQwen"):  "#EDF092",
    ("LightRAG",   "Qwen"):     "#A0A800",
    ("QLoRA",      "MedLlama"): "#FF4596",
    ("QLoRA",      "MedQwen"):  "#F69CC3",
    ("QLoRA",      "Qwen"):     "#FFDDEC",
}
SYSTEM_COLORS = {
    "No Methods": "#2F77CA",
    "LightRAG":   "#A0A800",
    "QLoRA":      "#FF4596",
    "Hybrid":     "#555555",
}
COMBO_ORDER = [
    ("No Methods", "MedLlama"), ("No Methods", "MedQwen"), ("No Methods", "Qwen"),
    ("LightRAG",   "MedQwen"),  ("LightRAG",   "Qwen"),
    ("QLoRA",      "MedLlama"), ("QLoRA",      "MedQwen"),  ("QLoRA",      "Qwen"),
]
KAT_SHORT = {
    "Kategori 1: Simple Questions":       "Simple\nQuestions",
    "Kategori 2: Study Case":             "Study\nCase",
    "Kategori 3: Misleading Study Case":  "Misleading\nStudy Case",
    "Kategori 4: Edge Case":              "Edge\nCase",
}

# ── Shared helpers ────────────────────────────────────────────────────────────
def savefig(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {os.path.basename(path)}")

def style_ax(ax, title, ylabel="Waktu Inferensi (detik)"):
    ax.set_ylabel(ylabel, fontsize=11, color="#444444")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14, color="#222222")
    ax.yaxis.grid(True, linestyle="--", alpha=0.35, zorder=0, color="#cccccc")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(axis="both", length=0, labelcolor="#444444")

# ── Data loader ───────────────────────────────────────────────────────────────
def ffill(lst):
    last = None
    out = []
    for v in lst:
        if v is not None:
            last = v
        out.append(last)
    return out

def load_timing_data(xlsx_path):
    """
    Parse the Hasil sheet of Skripsi.xlsx and return a tidy DataFrame with
    columns: kategori, q_no, sistem, model, time (seconds).
    """
    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    ws = wb["Hasil"]
    rows = [list(r) for r in ws.iter_rows(values_only=True)]

    sistem_ff = ffill(rows[2])
    model_ff  = ffill(rows[3])
    type_row  = rows[4]

    # Find all Time columns
    time_cols = [
        (i, sistem_ff[i], model_ff[i])
        for i, t in enumerate(type_row)
        if t == "Time"
    ]

    records = []
    current_kat = "Kategori 1: Simple Questions"
    for row in rows[5:]:
        col1 = row[1]
        if col1 is None:
            continue
        col1_str = str(col1).strip()
        if col1_str.startswith("Kategori"):
            current_kat = col1_str
            continue
        try:
            q_no = int(col1_str)
        except ValueError:
            continue
        for col_idx, sistem, model in time_cols:
            val = row[col_idx]
            if val is not None:
                try:
                    t = float(str(val).replace("s", "").strip())
                    records.append({
                        "kategori": current_kat,
                        "q_no":     q_no,
                        "sistem":   sistem,
                        "model":    model,
                        "time":     t,
                    })
                except ValueError:
                    pass

    wb.close()
    return pd.DataFrame(records)

# ── Plot 1: Mean inference time per combo (bar + error bars) ──────────────────
def plot_by_combo(df, out_path):
    agg = df.groupby(["sistem", "model"])["time"].agg(["mean", "std"]).reset_index()

    ordered = [c for c in COMBO_ORDER
               if any((agg["sistem"] == c[0]) & (agg["model"] == c[1]))]
    means   = [agg[(agg["sistem"] == s) & (agg["model"] == m)]["mean"].values[0]
               for s, m in ordered]
    stds    = [agg[(agg["sistem"] == s) & (agg["model"] == m)]["std"].values[0]
               for s, m in ordered]
    colors  = [COMBO_COLORS.get((s, m), "#999") for s, m in ordered]
    labels  = [f"{s}\n{m}" for s, m in ordered]

    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor("white")
    x    = np.arange(len(ordered))
    bars = ax.bar(x, means, color=colors, width=0.6, zorder=3,
                  edgecolor="white", linewidth=1.5,
                  yerr=stds,
                  error_kw=dict(elinewidth=0.9, capsize=4, capthick=0.9,
                                ecolor="#aaaaaa", alpha=0.7))

    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(stds) * 0.04,
                f"{val:.1f}s", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color="#333333")

    # System group dividers + labels
    group_idx = {}
    prev_sys  = None
    for i, (s, m) in enumerate(ordered):
        group_idx.setdefault(s, []).append(i)
        if s != prev_sys and prev_sys is not None:
            ax.axvline(i - 0.5, color="#dddddd", linewidth=1, zorder=2)
        prev_sys = s
    y_top = max(means) + max(stds) + 30
    for sys, idxs in group_idx.items():
        mid = (idxs[0] + idxs[-1]) / 2
        ax.text(mid, y_top * 0.97, sys, ha="center", va="top",
                fontsize=9, fontweight="bold",
                color=SYSTEM_COLORS.get(sys, "#888888"))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, ha="center", color="#444444")
    ax.set_ylim(0, y_top + 20)
    style_ax(ax, "Rata-rata Waktu Inferensi per Kombinasi Sistem × Model")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    savefig(fig, out_path)

# ── Plot 2: Inference time per category × combo (grouped bar) ────────────────
def plot_by_category(df, out_path):
    agg_kat = df.groupby(["kategori", "sistem", "model"])["time"].mean().reset_index()
    agg_kat["kat_short"] = agg_kat["kategori"].map(KAT_SHORT)

    agg = df.groupby(["sistem", "model"])["time"].mean().reset_index()
    ordered = [c for c in COMBO_ORDER
               if any((agg["sistem"] == c[0]) & (agg["model"] == c[1]))]
    kat_keys = list(KAT_SHORT.keys())
    kats     = list(KAT_SHORT.values())

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor("white")
    n       = len(ordered)
    width   = 0.8 / n
    offsets = np.linspace(-(n - 1) / 2, (n - 1) / 2, n) * width

    for i, (s, m) in enumerate(ordered):
        vals = []
        for kat in kat_keys:
            sub = agg_kat[
                (agg_kat["sistem"] == s) &
                (agg_kat["model"]  == m) &
                (agg_kat["kategori"] == kat)
            ]
            vals.append(sub["time"].values[0] if len(sub) else 0)
        x = np.arange(len(kats)) + offsets[i]
        ax.bar(x, vals, width=width * 0.9,
               color=COMBO_COLORS.get((s, m), "#999"),
               zorder=3, edgecolor="white", linewidth=0.8,
               label=f"{s} / {m}")

    ax.set_xticks(np.arange(len(kats)))
    ax.set_xticklabels(kats, fontsize=10, color="#444444")
    style_ax(ax, "Waktu Inferensi per Kategori Pertanyaan & Kombinasi Sistem × Model")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9,
              title="Sistem / Model", title_fontsize=8, ncol=2)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    savefig(fig, out_path)

# ── Plot 3: Distribution per combo (box plot) ─────────────────────────────────
def plot_boxplot(df, out_path):
    agg = df.groupby(["sistem", "model"])["time"].mean().reset_index()
    ordered = [c for c in COMBO_ORDER
               if any((agg["sistem"] == c[0]) & (agg["model"] == c[1]))]

    box_data   = [df[(df["sistem"] == s) & (df["model"] == m)]["time"].values
                  for s, m in ordered]
    box_labels = [f"{s}\n{m}" for s, m in ordered]
    box_colors = [COMBO_COLORS.get((s, m), "#999") for s, m in ordered]

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("white")
    bp = ax.boxplot(
        box_data, patch_artist=True, widths=0.55,
        medianprops=dict(color="#333333", linewidth=1.5),
        whiskerprops=dict(color="#aaaaaa", linewidth=1),
        capprops=dict(color="#aaaaaa", linewidth=1),
        flierprops=dict(marker="o", markerfacecolor="#aaaaaa",
                        markersize=4, linestyle="none", markeredgewidth=0),
    )
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor("white")
        patch.set_linewidth(1.5)

    ax.set_xticks(range(1, len(ordered) + 1))
    ax.set_xticklabels(box_labels, fontsize=9, color="#444444")

    # System group dividers + labels
    group_idx = {}
    prev_sys  = None
    for i, (s, m) in enumerate(ordered):
        group_idx.setdefault(s, []).append(i)
        if s != prev_sys and prev_sys is not None:
            ax.axvline(i + 0.5, color="#dddddd", linewidth=1, zorder=2)
        prev_sys = s
    y_max = max(v.max() for v in box_data if len(v)) * 1.05
    for sys, idxs in group_idx.items():
        mid = (idxs[0] + idxs[-1]) / 2 + 1
        ax.text(mid, y_max * 0.97, sys, ha="center", va="top",
                fontsize=9, fontweight="bold",
                color=SYSTEM_COLORS.get(sys, "#888888"))

    ax.set_ylim(0, y_max + y_max * 0.05)
    style_ax(ax, "Distribusi Waktu Inferensi per Kombinasi Sistem × Model")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    savefig(fig, out_path)

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True, help="Path ke file Skripsi.xlsx")
    parser.add_argument("--output", default="./plots", help="Folder output untuk plot")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    setup_font()

    print(f"\nMemuat data dari: {args.input}")
    df = load_timing_data(args.input)
    print(f"  {len(df)} baris data waktu inferensi ditemukan")
    print(f"  Kombinasi: {df.groupby(['sistem','model']).ngroups}")

    print("\n── Membuat plot ──")
    plot_by_combo(
        df,
        os.path.join(args.output, "plot_inference_time_by_combo.png"),
    )
    plot_by_category(
        df,
        os.path.join(args.output, "plot_inference_time_by_category.png"),
    )
    plot_boxplot(
        df,
        os.path.join(args.output, "plot_inference_time_boxplot.png"),
    )

    print("\nSemua plot telah disimpan.")

if __name__ == "__main__":
    main()