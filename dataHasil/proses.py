"""
jsonl_to_csv.py
---------------
Merge one or more chat JSONL files and export a clean CSV for Google Sheets.

Usage:
    python jsonl_to_csv.py file1.jsonl file2.jsonl file3.jsonl
    python jsonl_to_csv.py *.jsonl
    python jsonl_to_csv.py                      # auto-detects all .jsonl in current folder

Output:
    merged_chats.csv  (saved in the same folder you run the script from)
"""

import json
import csv
import re
import sys
import glob
import os
from pathlib import Path


# ── Text cleaning ─────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Remove markdown symbols and tidy up whitespace."""
    if not text:
        return ""

    # Remove markdown headings (### Heading)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)

    # Remove bold/italic markers (**text**, *text*, __text__, _text_)
    text = re.sub(r"\*{1,3}(.+?)\*{1,3}", r"\1", text)
    text = re.sub(r"_{1,2}(.+?)_{1,2}", r"\1", text)

    # Remove inline code backticks (`code`)
    text = re.sub(r"`(.+?)`", r"\1", text)

    # Remove horizontal rules (--- or ***)
    text = re.sub(r"^[-*]{3,}\s*$", "", text, flags=re.MULTILINE)

    # Remove bullet/numbered list markers (-, *, 1.)
    text = re.sub(r"^\s*[-*]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.MULTILINE)

    # Collapse 3+ consecutive newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)

    # Strip overall
    return text.strip()


def format_timestamp(ts: str) -> str:
    """Normalize timestamp: keep only up to seconds, no microseconds."""
    if not ts:
        return ""
    return ts.split(".")[0].replace("T", " ")


# ── JSONL parsing ─────────────────────────────────────────────────────────────

def parse_jsonl(filepath: str) -> list[dict]:
    """Read a JSONL file and return a list of row dicts."""
    rows = []
    filename = Path(filepath).stem
    with open(filepath, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  [warn] {filepath} line {lineno}: JSON parse error — {e}")
                continue

            bot_raw = obj.get("bot", "")
            is_error = bot_raw.strip().startswith("[ERROR]")

            rows.append({
                "file":       filename,
                "turn":       obj.get("turn", ""),
                "timestamp":  format_timestamp(obj.get("timestamp", "")),
                "duration":   obj.get("elapsed_s", ""),
                "mode":       obj.get("mode", ""),
                "question":   clean_text(obj.get("user", "")),
                "answer":     "" if is_error else clean_text(bot_raw),
                "status":     "ERROR" if is_error else "OK",
            })
    return rows


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Collect input files
    if len(sys.argv) > 1:
        patterns = sys.argv[1:]
        files = []
        for p in patterns:
            matched = glob.glob(p)
            if matched:
                files.extend(matched)
            else:
                print(f"  [warn] no files matched: {p}")
    else:
        files = sorted(glob.glob("*.jsonl"))
        if not files:
            print("No .jsonl files found in current directory.")
            print("Usage: python jsonl_to_csv.py file1.jsonl file2.jsonl ...")
            sys.exit(1)

    # Deduplicate while preserving order
    seen = set()
    unique_files = []
    for f in files:
        if f not in seen:
            seen.add(f)
            unique_files.append(f)
    files = unique_files

    print(f"Processing {len(files)} file(s):")
    all_rows = []
    for fp in files:
        print(f"  {fp}")
        rows = parse_jsonl(fp)
        all_rows.extend(rows)
        print(f"    → {len(rows)} turn(s)")

    if not all_rows:
        print("No data found. Exiting.")
        sys.exit(1)

    # Write CSV
    output_path = "merged_chats.csv"
    fieldnames = ["no", "file", "turn", "timestamp", "duration", "mode", "status", "question", "answer"]

    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        # utf-8-sig adds BOM so Excel/Sheets opens it correctly
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, row in enumerate(all_rows, 1):
            writer.writerow({"no": i, **row})

    print(f"\nDone! Saved → {os.path.abspath(output_path)}")
    print(f"Total rows: {len(all_rows)}")
    errors = sum(1 for r in all_rows if r["status"] == "ERROR")
    if errors:
        print(f"Errors skipped: {errors}")


if __name__ == "__main__":
    main()