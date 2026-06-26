import argparse
import json
import re
import torch
from datetime import datetime
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# ── configurations ────────────────────────────────────────────────────────────

MODEL_REGISTRY = {
    "med-qwen2"  : "Echelon-AI/Med-Qwen2-7B",
    "mmed-llama3": "Henrychur/MMed-Llama-3-8B",
    "qwen3-14b"  : "Qwen/Qwen3-14B",
}

OUTPUT_DIR     = "./chat-logs-base"
MAX_NEW_TOKENS = 2084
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

# LLaMA-3 prompt tokens
_BOS    = "<|begin_of_text|>"
_E_INST = "<|eot_id|>"
_B_SYS  = "<|start_header_id|>system<|end_header_id|>\n\n"
_B_USR  = "<|start_header_id|>user<|end_header_id|>\n\n"
_B_ASST = "<|start_header_id|>assistant<|end_header_id|>\n\n"

# ── model loading ─────────────────────────────────────────────────────────────

def load_model(model_key: str):
    base_model_id = MODEL_REGISTRY[model_key]

    print(f"[1/2] Loading tokenizer from {base_model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    compute_dtype = torch.bfloat16 if model_key == "qwen3-14b" else torch.float16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    print(f"[2/2] Loading base model in 4-bit ...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print("Ready.\n")
    return tokenizer, model

# ── generation ────────────────────────────────────────────────────────────────

def build_prompt(tokenizer, model_key: str, user_input: str,
                 turn: int, history: list, enable_thinking: bool) -> str:
    if turn == 0:
        history_block = ""
    else:
        prev = (history[-1]["content"] or "")[:300] if history else ""
        history_block = f"Konteks sebelumnya: {prev}\n\n"

    full_query = f"{history_block}{user_input}"

    if model_key == "mmed-llama3":
        return (
            f"{_BOS}{_B_SYS}{PICO_GUARDRAIL}{_E_INST}"
            f"{_B_USR}{full_query}{_E_INST}{_B_ASST}"
        )
    else:
        messages = [
            {"role": "system", "content": PICO_GUARDRAIL},
            {"role": "user",   "content": full_query},
        ]
        kwargs = {"enable_thinking": enable_thinking} if model_key == "qwen3-14b" else {}
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kwargs
        )


def generate(tokenizer, model, model_key: str, user_input: str,
             turn: int, history: list, enable_thinking: bool) -> str:
    prompt = build_prompt(tokenizer, model_key, user_input, turn, history, enable_thinking)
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
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    if model_key == "qwen3-14b":
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

    return raw

# ── chat loop ─────────────────────────────────────────────────────────────────

def run_chat(tokenizer, model, model_key: str, output_dir: str, enable_thinking: bool):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file   = Path(output_dir) / f"chat_base_{model_key}_{session_id}.jsonl"
    history    = []
    turn       = 0

    thinking_label = f"  | thinking {'ON' if enable_thinking else 'OFF'}" if model_key == "qwen3-14b" else ""
    print("\n" + "═" * 60)
    print(f"  Base model: {MODEL_REGISTRY[model_key]}{thinking_label}")
    print(f"  ketik 'exit' atau 'quit' untuk keluar  |  /help untuk komando")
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
        if user_input.lower() == "/thinking" and model_key == "qwen3-14b":
            enable_thinking = not enable_thinking
            print(f"[INFO] Thinking mode toggled: {'ON' if enable_thinking else 'OFF'}\n")
            continue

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

        if user_input.lower() == "/help":
            print(
                "\nKomando yang tersedia:\n"
                "  /thinking  — toggle thinking mode (Qwen3-14B only)\n"
                "  /history   — tampilkan riwayat percakapan\n"
                "  /clear     — hapus riwayat percakapan\n"
                "  exit/quit  — keluar\n"
            )
            continue

        # ── generate ──────────────────────────────────────────────────
        print("Bot: [sedang memproses...]\r", end="", flush=True)
        try:
            start_time = datetime.now()
            response   = generate(tokenizer, model, model_key, user_input, turn, history, enable_thinking)
            elapsed    = (datetime.now() - start_time).total_seconds()
        except Exception as e:
            response = f"[ERROR] {e}"
            elapsed  = 0.0

        print(f"Bot: {response}\n")
        print(f"[{elapsed:.2f}s]\n")

        # ── log turn ──────────────────────────────────────────────────
        turn += 1
        history.append({"role": "user",     "content": user_input})
        history.append({"role": "assistant", "content": response})

        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "turn"      : turn,
                "user"      : user_input,
                "bot"       : response,
                "model"     : MODEL_REGISTRY[model_key],
                "elapsed_s" : round(elapsed, 3),
                "timestamp" : datetime.now().isoformat(),
            }, ensure_ascii=False) + "\n")

    print(f"\n[INFO] Log percakapan disimpan → {log_file}")

# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Base model inference (no adapter, no RAG)")
    parser.add_argument(
        "--model", type=str, required=True,
        choices=["med-qwen2", "mmed-llama3", "qwen3-14b"],
        help="Which base model to run"
    )
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument(
        "--thinking", action="store_true",
        help="Enable Qwen3 thinking mode (qwen3-14b only)"
    )
    args, _ = parser.parse_known_args()

    tokenizer, model = load_model(args.model)
    run_chat(tokenizer, model, args.model, args.output_dir, args.thinking)

if __name__ == "__main__":
    main()
