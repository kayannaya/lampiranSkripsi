import argparse
import json
import os
import torch
from datetime import datetime
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# ── configurations ────────────────────────────────────────────────────────────

BASE_MODEL   = "Henrychur/MMed-Llama-3-8B"
ADAPTER_REPO = "kayannaya/qlora-Medllama-adapters"   # override via --adapter
OUTPUT_DIR   = "./chat-logs-mmed-llama3"

MAX_NEW_TOKENS = 2084*2
TEMPERATURE    = 0.7

PICO_GUARDRAIL = (
    "Anda adalah DokterGPT, sebuah asisten medis klinis AI berbasis bukti. "
    "Anda akan menerima input pengguna yang sudah terstruktur menggunakan kerangka PICO "
    "(Population/Problem, Intervention, Comparison, Outcome).\n\n"

    "--- TUGAS ANDA ---\n"
    "1. Analisis komponen PICO dari input pengguna untuk memahami kebutuhan klinis mereka.\n"
    "2. Cocokkan entitas klinis tersebut (terutama komponen 'Population/Problem' dan 'Intervention') "
    "secara ketat dengan dokumen referensi medis yang disediakan.\n"
    "3. Sintesis jawaban Anda menjadi penjelasan klinis yang komprehensif, mengalir secara natural, "
    "dan mudah dipahami oleh tenaga kesehatan. Anda TIDAK perlu menuliskan kembali poin-poin P-I-C-O pada output Anda.\n\n"

    "--- STRUKTUR OUTPUT YANG DIHARAPKAN ---\n"
    "Berikan jawaban yang terorganisir dengan baik menggunakan Markdown, mencakup:\n"
    "- **Ringkasan Klinis/Definisi**: Berdasarkan masalah (P) yang diinput.\n"
    "- **Analisis Tatalaksana/Intervensi**: Evaluasi intervensi (I) dan perbandingan (C) sesuai dengan data tatalaksana farmakologi/non-farmakologi dari referensi.\n"
    "- **Edukasi & Rekomendasi Luaran**: Berdasarkan target luaran (O) dan informasi pendukung seperti faktor risiko atau komplikasi dari dokumen referensi.\n\n"

    "--- HALUAN & GUARDRAIL KETAT ---\n"
    "- **Batasan Konteks**: Jawab HANYA menggunakan informasi yang termuat dalam dokumen referensi. "
    "Jika intervensi (I) atau kondisi (P) yang diinput pengguna tidak ditemukan di dalam database referensi, "
    "katakan dengan jujur bahwa data literatur untuk parameter tersebut tidak tersedia.\n"
    "- **Akurasi Dosis**: Jangan pernah mengubah, menginterpolasi, atau mengada-ada dosis obat di luar apa yang tertulis di dokumen referensi."
)

# LLaMA-3 instruct tokens
BOS    = "<|begin_of_text|>"
E_INST = "<|eot_id|>"
B_SYS  = "<|start_header_id|>system<|end_header_id|>\n\n"
B_USR  = "<|start_header_id|>user<|end_header_id|>\n\n"
B_ASST = "<|start_header_id|>assistant<|end_header_id|>\n\n"

# ── model loading ─────────────────────────────────────────────────────────────

def load_model(adapter_repo: str):
    print(f"[1/3] Loading tokenizer from {BASE_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"[2/3] Loading base model in 4-bit ...")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    model.resize_token_embeddings(128258)``

    print(f"[3/3] Merging QLoRA adapter from {adapter_repo} ...")
    model = PeftModel.from_pretrained(model, adapter_repo)
    model.eval()
    print("Ready.\n")
    return tokenizer, model

# ── generation ────────────────────────────────────────────────────────────────

def build_prompt(user_input: str, turn: int, history: list) -> str:
    if turn == 0:
        full_query = f"{PICO_GUARDRAIL}\n\n{user_input}"
    else:
        context_snippet = (history[-1]["content"] or "")[:300] if history else ""
        full_query = (
            f"{PICO_GUARDRAIL}\n\n"
            f"Konteks sebelumnya: {context_snippet}\n\n"
            f"Pertanyaan baru: {user_input}"
        )

    return (
        f"{BOS}"
        f"{B_SYS}{PICO_GUARDRAIL}{E_INST}"
        f"{B_USR}{full_query}{E_INST}"
        f"{B_ASST}"
    )


def generate(tokenizer, model, user_input: str, turn: int, history: list) -> str:
    prompt = build_prompt(user_input, turn, history)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

# ── chat loop ─────────────────────────────────────────────────────────────────

def run_chat(tokenizer, model, output_dir: str):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file   = Path(output_dir) / f"chat_{session_id}.jsonl"
    history    = []
    turn       = 0

    print("\n" + "═" * 60)
    print("  MMed-Llama-3-8B + QLoRA  |  ketik 'exit' atau 'quit' untuk keluar")
    print("═" * 60 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Sesi dihentikan.")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit", "keluar"}:
            print("[INFO] Sampai jumpa!")
            break

        # ── special commands ──────────────────────────────────────────
        if user_input.lower() == "/history":
            if not history:
                print("[INFO] Belum ada riwayat percakapan.\n")
            for h in history:
                prefix = "You" if h["role"] == "user" else "Bot"
                print(f"{prefix}: {h['content']}\n")
            continue

        if user_input.lower() == "/clear":
            history.clear()
            turn = 0
            print("[INFO] Riwayat percakapan dihapus.\n")
            continue

        # ── generate ──────────────────────────────────────────────────
        print("Bot: [sedang memproses...]\r", end="", flush=True)
        try:
            start_time = datetime.now()
            response   = generate(tokenizer, model, user_input, turn, history)
            elapsed    = (datetime.now() - start_time).total_seconds()
        except Exception as e:
            response = f"[ERROR] {e}"
            elapsed  = 0.0

        print(f"Bot: {response}\n")
        print(f"[{elapsed:.2f}s]\n")

        # ── log turn ──────────────────────────────────────────────────
        turn += 1
        history.append({"role": "user",      "content": user_input})
        history.append({"role": "assistant",  "content": response})

        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "turn"      : turn,
                "user"      : user_input,
                "bot"       : response,
                "elapsed_s" : round(elapsed, 3),
                "timestamp" : datetime.now().isoformat(),
            }, ensure_ascii=False) + "\n")

    print(f"\n[INFO] Log percakapan disimpan → {log_file}")

# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="MMed-Llama-3-8B QLoRA Chatbot")
    parser.add_argument("--adapter",    type=str, default=ADAPTER_REPO,
                        help="HuggingFace adapter repo, e.g. username/adapter-repo")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    args, _ = parser.parse_known_args()

    tokenizer, model = load_model(args.adapter)
    run_chat(tokenizer, model, output_dir=args.output_dir)

if __name__ == "__main__":
    main()
