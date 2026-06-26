"""
to use:
    python convert_csv.py --input /Users/kayannaya/Documents/Uni/Skripsi/dataHasil/hasil_penilaian --output /Users/kayannaya/Documents/Uni/Skripsi/dataHasil/hasil_penilaian/csv_output
"""

import argparse
import csv
import json
import os
import glob
import re
from collections import defaultdict

# map folder names to judge labels
JUDGE_FOLDER_MAP = {
    "scored":   "sonnet",
    "scored_2": "haiku",
    "scored_3": "opus",
}

def detect_judge(fpath):
    parts = fpath.replace("\\", "/").split("/")
    for part in parts:
        if part in JUDGE_FOLDER_MAP:
            return JUDGE_FOLDER_MAP[part]
    return "unknown"

def find_scored_files(root):
    results = []
    for fpath in sorted(glob.glob(os.path.join(root, "**", "*_scored.json"), recursive=True)):
        if "MACOSX" in fpath or "DS_Store" in fpath:
            continue
        iter_match = re.search(r'iteration[_\s]?(\d+)', fpath)
        iteration = int(iter_match.group(1)) if iter_match else 1
        judge = detect_judge(fpath)
        results.append((fpath, iteration, judge))
    return results

def parse_file(fpath, iteration, judge):
    with open(fpath, encoding="utf-8") as f:
        doc = json.load(f)
    meta = doc["meta"]
    rows = []
    for q in doc["pertanyaan_dan_jawaban"]:
        if not q["jawaban"]:
            continue
        for p in q["penilaian"]:
            rows.append({
                "judge":          judge,
                "sistem":         meta["sistem"],
                "model":          meta["model"],
                "model_fullname": meta["model_fullname"],
                "iteration":      iteration,
                "q_no":           q["no"],
                "q_kategori":     q["kategori"],
                "pertanyaan":     q["pertanyaan"],
                "stmt_id":        p["id"],
                "stmt_kategori":  p["kategori"],
                "pernyataan":     p["pernyataan"],
                "skor":           p.get("skor"),
                "alasan":         p.get("alasan", ""),
                "waktu_detik":    q.get("waktu_detik"),
            })
    return rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default="./hasilPenilaian", help="Root folder with scored JSON files")
    parser.add_argument("--output", default="./csv_output",     help="Output folder for CSVs")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    files = find_scored_files(args.input)
    if not files:
        print(f"No scored files found in {args.input}")
        return

    print(f"Found {len(files)} scored file(s)\n")

    # --- 1. scores_flat.csv ---
    all_rows = []
    for fpath, iteration, judge in files:
        rows = parse_file(fpath, iteration, judge)
        all_rows.extend(rows)
        print(f"  [{judge:7s}] iter {iteration} | {os.path.basename(fpath)} → {len(rows)} rows")

    flat_path = os.path.join(args.output, "scores_flat.csv")
    flat_fields = ["judge","sistem","model","model_fullname","iteration","q_no","q_kategori",
                   "pertanyaan","stmt_id","stmt_kategori","pernyataan","skor","alasan","waktu_detik"]
    with open(flat_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=flat_fields)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n✓ scores_flat.csv ({len(all_rows)} rows)")

    # --- 2. scores_summary.csv (mean per judge × system × model × eval_category) ---
    pool = defaultdict(list)
    for r in all_rows:
        if r["skor"] is not None:
            key = (r["judge"], r["sistem"], r["model"], r["stmt_kategori"])
            pool[key].append(r["skor"])

    summary_rows = []
    for (judge, sistem, model, cat), scores in sorted(pool.items()):
        summary_rows.append({
            "judge":             judge,
            "sistem":            sistem,
            "model":             model,
            "kategori_evaluasi": cat,
            "mean_skor":         round(sum(scores)/len(scores), 3),
            "n":                 len(scores),
        })

    # Also add an "all_judges" aggregate row
    pool_all = defaultdict(list)
    for r in all_rows:
        if r["skor"] is not None:
            key = ("all_judges", r["sistem"], r["model"], r["stmt_kategori"])
            pool_all[key].append(r["skor"])
    for (judge, sistem, model, cat), scores in sorted(pool_all.items()):
        summary_rows.append({
            "judge":             judge,
            "sistem":            sistem,
            "model":             model,
            "kategori_evaluasi": cat,
            "mean_skor":         round(sum(scores)/len(scores), 3),
            "n":                 len(scores),
        })

    summary_path = os.path.join(args.output, "scores_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["judge","sistem","model","kategori_evaluasi","mean_skor","n"])
        w.writeheader()
        w.writerows(summary_rows)
    print(f"✓ scores_summary.csv ({len(summary_rows)} rows)")

    # --- 3. scores_by_question.csv ---
    q_pool = defaultdict(list)
    for r in all_rows:
        if r["skor"] is not None:
            key = (r["judge"], r["sistem"], r["model"], r["q_no"], r["q_kategori"], r["stmt_kategori"])
            q_pool[key].append(r["skor"])

    # Also aggregate all judges
    for r in all_rows:
        if r["skor"] is not None:
            key = ("all_judges", r["sistem"], r["model"], r["q_no"], r["q_kategori"], r["stmt_kategori"])
            q_pool[key].append(r["skor"])

    qrows = []
    for (judge, sistem, model, q_no, q_cat, eval_cat), scores in sorted(q_pool.items()):
        qrows.append({
            "judge":             judge,
            "sistem":            sistem,
            "model":             model,
            "q_no":              q_no,
            "q_kategori":        q_cat,
            "kategori_evaluasi": eval_cat,
            "mean_skor":         round(sum(scores)/len(scores), 3),
            "n_iterasi":         len(scores),
        })

    qpath = os.path.join(args.output, "scores_by_question.csv")
    with open(qpath, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["judge","sistem","model","q_no","q_kategori",
                                          "kategori_evaluasi","mean_skor","n_iterasi"])
        w.writeheader()
        w.writerows(qrows)
    print(f"✓ scores_by_question.csv ({len(qrows)} rows)")
    print("\nDone.")

if __name__ == "__main__":
    main()