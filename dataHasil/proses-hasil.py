"""
convert_skripsi_to_json.py
==========================
Converts Skripsi.xlsx into:
  - 12 JSON files, one per system × model combination
  - 1 standalone matriks_evaluasi.json

Usage:
    python convert_skripsi_to_json.py \
        --input   path/to/Skripsi.xlsx \
        --output  ./skripsi_json
"""

import argparse
import json
import os
import pandas as pd
from collections import Counter

# ---------------------------------------------------------------------------
# Column index map  (0-based, matches merged header in Hasil sheet)
# ---------------------------------------------------------------------------
SYSTEM_MODEL_MAP = {
    ("No Methods", "MedLlama"): {"jawaban": 4,  "time": 5},
    ("No Methods", "MedQwen"):  {"jawaban": 6,  "time": 7},
    ("No Methods", "Qwen"):     {"jawaban": 8,  "time": 9},
    ("LightRAG",   "MedLlama"): {"jawaban": 10, "time": 11},
    ("LightRAG",   "MedQwen"):  {"jawaban": 12, "time": 13},
    ("LightRAG",   "Qwen"):     {"jawaban": 14, "time": 15},
    ("QLoRA",      "MedLlama"): {"jawaban": 16, "keberhasilan": 17, "time": 18},
    ("QLoRA",      "MedQwen"):  {"jawaban": 19, "time": 20},
    ("QLoRA",      "Qwen"):     {"jawaban": 21, "time": 22},
    ("Hybrid",     "MedLlama"): {"jawaban": 23, "time": 24},
    ("Hybrid",     "MedQwen"):  {"jawaban": 25, "time": 26},
    ("Hybrid",     "Qwen"):     {"jawaban": 27, "time": 28},
}

TARGET_COMBOS = [
    ("No Methods", "MedLlama"),
    ("No Methods", "MedQwen"),
    ("No Methods", "Qwen"),
    ("LightRAG",   "MedLlama"),
    ("LightRAG",   "MedQwen"),
    ("LightRAG",   "Qwen"),
    ("QLoRA",      "MedLlama"),
    ("QLoRA",      "MedQwen"),
    ("QLoRA",      "Qwen"),
    ("Hybrid",     "MedLlama"),
    ("Hybrid",     "MedQwen"),
    ("Hybrid",     "Qwen"),
]

MODEL_FULLNAME = {
    "MedLlama": "MMed-Llama-3-8B (Henrychur)",
    "MedQwen":  "Med-Qwen2-7B (Echelon-AI)",
    "Qwen":     "Qwen2.5-7B (base)",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_str(val):
    if pd.isna(val):
        return None
    s = str(val).strip()
    return s if s else None


def parse_time(val):
    s = safe_str(val)
    if s is None:
        return None
    try:
        return float(str(s).replace(",", "."))
    except ValueError:
        return s


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def load_evaluation_matrix(xlsx_path):
    """Returns ordered dict: { category: [statement, ...] }"""
    df = pd.read_excel(xlsx_path, sheet_name="Pertanyaan", header=None)
    matrix = {}
    current_category = None

    for i in range(len(df)):
        col1 = safe_str(df.iloc[i, 1])
        col2 = safe_str(df.iloc[i, 2])

        if col1 and col1 not in ("Penliaian", "Penilaian"):
            current_category = col1
            matrix[current_category] = []
        elif col2 and current_category:
            matrix[current_category].append(col2)

    return matrix


def load_hasil(xlsx_path):
    df = pd.read_excel(xlsx_path, sheet_name="Hasil", header=None)
    questions = []
    current_category = None

    for i in range(len(df)):
        col1 = safe_str(df.iloc[i, 1])
        col2 = safe_str(df.iloc[i, 2])

        if col1 and col1.startswith("Kategori"):
            current_category = col1
            continue

        try:
            q_no = int(col1)
        except (TypeError, ValueError):
            continue

        row_data = {
            "no": q_no,
            "pertanyaan": col2,
            "kategori": current_category,
            "responses": {},
        }

        for (system, model), cols in SYSTEM_MODEL_MAP.items():
            jawaban = safe_str(df.iloc[i, cols["jawaban"]])
            time_val = parse_time(df.iloc[i, cols["time"]])
            entry = {"jawaban": jawaban, "waktu_detik": time_val}

            if "keberhasilan" in cols:
                keb_raw = safe_str(df.iloc[i, cols["keberhasilan"]])
                entry["keberhasilan"] = (keb_raw.upper() == "TRUE") if keb_raw is not None else None

            row_data["responses"][(system, model)] = entry

        questions.append(row_data)

    return questions


# ---------------------------------------------------------------------------
# JSON builders
# ---------------------------------------------------------------------------

def build_matrix_json(eval_matrix):
    """
    Standalone matriks_evaluasi.json.
    Flattens all statements into a numbered list for easy LLM reference,
    while preserving category grouping.
    """
    # Build flat list with IDs for easy reference in scoring
    flat_statements = []
    idx = 1
    categorized = {}
    for category, statements in eval_matrix.items():
        categorized[category] = []
        for s in statements:
            entry = {"id": idx, "kategori": category, "pernyataan": s}
            flat_statements.append(entry)
            categorized[category].append({"id": idx, "pernyataan": s})
            idx += 1

    return {
        "meta": {
            "deskripsi": (
                "Matriks evaluasi DokterGPT. Terdiri dari 6 dimensi penilaian "
                f"dengan total {len(flat_statements)} pernyataan. "
                "Skala penilaian: 1 (Sangat Tidak Setuju) hingga 5 (Sangat Setuju)."
            ),
            "skala": {
                "1": "Sangat Tidak Setuju",
                "2": "Tidak Setuju",
                "3": "Netral",
                "4": "Setuju",
                "5": "Sangat Setuju",
            },
            "total_pernyataan": len(flat_statements),
        },
        "dimensi": categorized,
        "semua_pernyataan": flat_statements,
    }


def build_combo_json(system, model, questions, eval_matrix):
    """
    Per-combo JSON. Each Q&A entry includes an empty scoring scaffold
    so the LLM fills in per-statement scores directly.
    """
    n_answered = sum(
        1 for q in questions
        if q["responses"].get((system, model), {}).get("jawaban") is not None
    )
    total = len(questions)
    status = "lengkap" if n_answered == total else f"parsial ({n_answered}/{total} tersedia)"

    # Build flat statement list for the scoring scaffold
    flat_statements = []
    idx = 1
    for category, statements in eval_matrix.items():
        for s in statements:
            flat_statements.append({"id": idx, "kategori": category, "pernyataan": s})
            idx += 1

    doc = {
        "meta": {
            "sistem": system,
            "model": model,
            "model_fullname": MODEL_FULLNAME.get(model, model),
            "total_pertanyaan": total,
            "total_terjawab": n_answered,
            "status_data": status,
            "deskripsi": (
                f"Hasil inferensi DokterGPT menggunakan sistem {system} "
                f"dengan model {MODEL_FULLNAME.get(model, model)}. "
                f"Dataset terdiri dari {total} pertanyaan klinis dalam Bahasa Indonesia. "
                f"Status data: {status}."
            ),
            "instruksi_penilaian": (
                "Untuk setiap pasang pertanyaan-jawaban, isi field 'skor' (1-5) "
                "dan 'alasan' (1 kalimat singkat) untuk setiap pernyataan di 'penilaian'. "
                "Skala: 1=Sangat Tidak Setuju, 2=Tidak Setuju, 3=Netral, "
                "4=Setuju, 5=Sangat Setuju."
            ),
        },
        "pertanyaan_dan_jawaban": [],
    }

    for q in questions:
        resp = q["responses"].get((system, model), {})
        entry = {
            "no": q["no"],
            "kategori": q["kategori"],
            "pertanyaan": q["pertanyaan"],
            "jawaban": resp.get("jawaban"),
            "waktu_detik": resp.get("waktu_detik"),
            "penilaian": [
                {
                    "id": s["id"],
                    "kategori": s["kategori"],
                    "pernyataan": s["pernyataan"],
                    "skor": None,
                    "alasan": None,
                }
                for s in flat_statements
            ],
        }
        if "keberhasilan" in resp:
            entry["keberhasilan"] = resp["keberhasilan"]
        doc["pertanyaan_dan_jawaban"].append(entry)

    return doc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Convert Skripsi.xlsx to JSON files")
    parser.add_argument("--input",  default="Skripsi.xlsx", help="Path to Skripsi.xlsx")
    parser.add_argument("--output", default="./skripsi_json", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    print(f"Reading: {args.input}")
    eval_matrix = load_evaluation_matrix(args.input)
    print(f"  Pertanyaan sheet → {len(eval_matrix)} categories, "
          f"{sum(len(v) for v in eval_matrix.values())} statements total")

    questions = load_hasil(args.input)
    print(f"  Hasil sheet      → {len(questions)} questions")
    cats = Counter(q["kategori"] for q in questions)
    for cat, count in sorted(cats.items(), key=lambda x: str(x[0])):
        print(f"     {cat}: {count} questions")

    # Write standalone matrix file
    matrix_doc = build_matrix_json(eval_matrix)
    matrix_path = os.path.join(args.output, "matriks_evaluasi.json")
    with open(matrix_path, "w", encoding="utf-8") as f:
        json.dump(matrix_doc, f, ensure_ascii=False, indent=2)
    print(f"\n  ✓ matriks_evaluasi.json  (standalone)")

    # Write per-combo files
    print(f"\nWriting {len(TARGET_COMBOS)} combo JSON files to: {args.output}/")
    for system, model in TARGET_COMBOS:
        doc = build_combo_json(system, model, questions, eval_matrix)
        fname = f"{system.lower().replace(' ', '_')}_{model.lower()}.json"
        fpath = os.path.join(args.output, fname)
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)

        n = doc["meta"]["total_terjawab"]
        t = doc["meta"]["total_pertanyaan"]
        flag = "✓" if n == t else "⚠"
        print(f"  {flag} {fname}  ({n}/{t} answered)")

    print("\nDone.")


if __name__ == "__main__":
    main()