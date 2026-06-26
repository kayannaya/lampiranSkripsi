"""
to use:
    python llm_judge.py \
        --input   ./skripsi_json \
        --output  ./scored \
        --key     YOUR_API_KEY \
        --model   claude-sonnet-4-6 \
        --iters   n
"""

import argparse
import json
import os
import time
import glob
import re
from pathlib import Path

import anthropic

# prompt

SYSTEM_PROMPT = """Anda adalah seorang Profesor Kedokteran dan Hakim Evaluasi NLP Klinis yang berpengalaman.
Tugas Anda adalah mengevaluasi jawaban chatbot medis secara objektif berdasarkan satu pernyataan penilaian spesifik.

Aturan penilaian WAJIB:
- Berikan skor 1-5 untuk SETIAP jawaban secara INDEPENDEN berdasarkan pernyataan yang diberikan
- Skor HARUS bervariasi antar jawaban jika kualitasnya berbeda — jawaban yang berbeda hampir selalu memiliki kualitas yang berbeda
- Jangan memberi skor yang sama untuk semua jawaban kecuali memang benar-benar identik kualitasnya
- Skala: 1=Sangat Tidak Setuju, 2=Tidak Setuju, 3=Netral, 4=Setuju, 5=Sangat Setuju
- Alasan harus SPESIFIK terhadap konten jawaban tersebut, bukan generik

Kembalikan HANYA JSON valid, tanpa teks lain."""

def build_user_prompt(statement_id, category, statement, qa_pairs):
    pairs_text = json.dumps([
        {
            "no": q["no"],
            "kategori": q["kategori"],
            "pertanyaan": q["pertanyaan"],
            "jawaban": q["jawaban"] if q["jawaban"] else "[TIDAK ADA JAWABAN]"
        }
        for q in qa_pairs
    ], ensure_ascii=False, indent=2)

    return f"""Evaluasi pernyataan berikut terhadap {len(qa_pairs)} pasang pertanyaan-jawaban:

PERNYATAAN (ID {statement_id} - {category}):
"{statement}"

DATA PERTANYAAN-JAWABAN:
{pairs_text}

Kembalikan JSON dengan format PERSIS seperti ini:
{{
  "statement_id": {statement_id},
  "scores": [
    {{"no": 1, "skor": <1-5>, "alasan": "<alasan spesifik 1 kalimat>"}},
    {{"no": 2, "skor": <1-5>, "alasan": "<alasan spesifik 1 kalimat>"}},
    ...
  ]
}}"""

# ---------------------------------------------------------------------------
# API call with retry
# ---------------------------------------------------------------------------

def call_claude(client, model, statement_id, category, statement, qa_pairs, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                messages=[{
                    "role": "user",
                    "content": build_user_prompt(statement_id, category, statement, qa_pairs)
                }]
            )
            raw = response.content[0].text.strip()

            # Strip markdown code fences if present
            raw = re.sub(r'^```json\s*', '', raw)
            raw = re.sub(r'^```\s*', '', raw)
            raw = re.sub(r'\s*```$', '', raw)

            result = json.loads(raw)
            return result

        except json.JSONDecodeError as e:
            print(f"    [!] JSON parse error on attempt {attempt+1}: {e}")
            if attempt < max_retries - 1:
                time.sleep(5)
        except anthropic.RateLimitError:
            wait = 30 * (attempt + 1)
            print(f"    [!] Rate limit hit, waiting {wait}s...")
            time.sleep(wait)
        except anthropic.APIError as e:
            print(f"    [!] API error on attempt {attempt+1}: {e}")
            if attempt < max_retries - 1:
                time.sleep(10)

    print(f"    [!] Failed after {max_retries} attempts for statement {statement_id}")
    return None

# score one file

def score_file(client, model, input_path, output_path):
    with open(input_path, encoding="utf-8") as f:
        doc = json.load(f)

    qa_pairs = doc["pertanyaan_dan_jawaban"]

    # Collect all unique statements from first answered Q
    first_answered = next((q for q in qa_pairs if q["jawaban"]), None)
    if not first_answered:
        print(f"  [!] No answers found in {input_path}, skipping.")
        return

    statements = [
        {"id": p["id"], "kategori": p["kategori"], "pernyataan": p["pernyataan"]}
        for p in first_answered["penilaian"]
    ]

    # Build a lookup: {no -> {statement_id -> {skor, alasan}}}
    scores_lookup = {q["no"]: {} for q in qa_pairs}

    total = len(statements)
    for i, stmt in enumerate(statements):
        sid = stmt["id"]
        cat = stmt["kategori"]
        pernyataan = stmt["pernyataan"]

        print(f"  Statement {sid}/{total} ({cat}): {pernyataan[:55]}...")

        # Only score questions that have answers
        answered = [q for q in qa_pairs if q["jawaban"]]

        result = call_claude(client, model, sid, cat, pernyataan, answered)

        if result and "scores" in result:
            for entry in result["scores"]:
                no = entry["no"]
                if no not in scores_lookup:
                    continue  # skip hallucinated question numbers
                scores_lookup[no][sid] = {
                    "skor": entry.get("skor"),
                    "alasan": entry.get("alasan")
                }
        else:
            # Fallback: leave as None
            for q in answered:
                scores_lookup[q["no"]][sid] = {"skor": None, "alasan": None}

        # Small delay to be polite to the API
        time.sleep(1)

    # Write scores back into the doc
    for q in qa_pairs:
        for p in q["penilaian"]:
            sid = p["id"]
            if sid in scores_lookup.get(q["no"], {}):
                p["skor"] = scores_lookup[q["no"]][sid]["skor"]
                p["alasan"] = scores_lookup[q["no"]][sid]["alasan"]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)

    print(f"  ✓ Saved: {output_path}")

# main

def main():
    parser = argparse.ArgumentParser(description="Auto-score DokterGPT JSON files with Claude API")
    parser.add_argument("--input",  default="./skripsi_json",   help="Folder with combo JSON files")
    parser.add_argument("--output", default="./scored",          help="Output folder")
    parser.add_argument("--key",    required=True,               help="Anthropic API key")
    parser.add_argument("--model",  default="claude-sonnet-4-6", help="Claude model to use")
    parser.add_argument("--iters",  type=int, default=3,         help="Number of iterations")
    parser.add_argument("--skip-empty", action="store_true",     help="Skip files with 0 answered questions")
    args = parser.parse_args()

    client = anthropic.Anthropic(api_key=args.key)

    # Find all combo JSON files (exclude matriks_evaluasi.json)
    all_files = sorted([
        f for f in glob.glob(os.path.join(args.input, "*.json"))
        if "matriks" not in os.path.basename(f)
    ])

    if not all_files:
        print(f"No JSON files found in {args.input}")
        return

    print(f"Found {len(all_files)} combo files")
    print(f"Model: {args.model}")
    print(f"Iterations: {args.iters}")
    print()

    for iteration in range(1, args.iters + 1):
        print(f"{'='*60}")
        print(f"ITERATION {iteration}/{args.iters}")
        print(f"{'='*60}")

        iter_dir = os.path.join(args.output, f"iteration_{iteration}")

        for input_path in all_files:
            fname = os.path.basename(input_path)
            output_path = os.path.join(iter_dir, fname.replace(".json", "_scored.json"))

            # Skip if already done
            if os.path.exists(output_path):
                print(f"  [skip] {fname} already scored for iteration {iteration}")
                continue

            # Optionally skip files with no answers
            if args.skip_empty:
                with open(input_path, encoding="utf-8") as f:
                    doc = json.load(f)
                n_answered = doc["meta"]["total_terjawab"]
                if n_answered == 0:
                    print(f"  [skip] {fname} — 0 answers")
                    continue

            print(f"\n→ Scoring: {fname}")
            score_file(client, args.model, input_path, output_path)

    print("\nAll done!")

if __name__ == "__main__":
    main()