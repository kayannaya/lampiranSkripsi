import asyncio
import json
import os
import re
from datetime import datetime
from pathlib import Path

# ── configurations ────────────────────────────────────────────────────────────

MODEL_PATH      = "mmedllama"
INDEX_DIR       = r"/content/lightrag_index"
OUTPUT_DIR      = "./lightrag-chat-logs"

EMBEDDING_MODEL = "BAAI/bge-m3"
MAX_NEW_TOKENS  = 2084
RETRIEVAL_MODE  = "hybrid"
OLLAMA_BASE_URL = "http://localhost:11434"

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


# ── LightRAG setup ────────────────────────────────────────────────────────────

def build_lightrag(index_dir: str):
    from lightrag import LightRAG
    from lightrag.utils import EmbeddingFunc
    from sentence_transformers import SentenceTransformer
    import httpx
    import numpy as np

    embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"[INFO] Embedding model loaded: {EMBEDDING_MODEL}")
    print(f"[INFO] LLM: {MODEL_PATH} via Ollama at {OLLAMA_BASE_URL}")

    async def llm_func(prompt, system_prompt=None, history_messages=[], **kwargs):
        # ── bypass LightRAG internal keyword extraction calls ──────
        is_keyword_call = (
            isinstance(prompt, str) and (
                "high_level_keywords" in prompt or
                "low_level_keywords"  in prompt or
                "keywords"            in prompt.lower()
            )
        ) or (
            isinstance(system_prompt, str) and (
                "high_level_keywords" in system_prompt or
                "JSON"                in system_prompt
            )
        )

        if is_keyword_call:
            words = re.findall(r'\b[A-Za-z\u00C0-\u024F]{4,}\b', prompt)
            seen = []
            for w in words:
                if w.lower() not in [s.lower() for s in seen]:
                    seen.append(w)
                if len(seen) >= 10:
                    break
            mid = len(seen) // 2
            return json.dumps({
                "high_level_keywords": seen[:mid] or ["medical", "clinical"],
                "low_level_keywords":  seen[mid:] or ["treatment", "diagnosis"],
            }, ensure_ascii=False)

        # ── normal Ollama call ─────────────────────────────────────
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        for msg in history_messages:
            messages.append(msg)
        messages.append({"role": "user", "content": prompt})

        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": MODEL_PATH,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "num_predict": MAX_NEW_TOKENS,
                        "temperature": 0.7,
                        "num_ctx": 4096,
                        "num_gpu": 99,
                    }
                }
            )
            result = response.json()
            if "message" in result:
                return result["message"]["content"]
            elif "response" in result:
                return result["message"]["content"]
            else:
                print(f"[WARN] Unexpected Ollama response keys: {list(result.keys())}")
                return str(result)

    async def embed_func(texts: list[str]) -> np.ndarray:
        embeddings = embedding_model.encode(texts, convert_to_numpy=True)
        return embeddings.astype(np.float32)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    sample_emb = loop.run_until_complete(embed_func(["probe"]))
    embed_dim  = sample_emb.shape[1]

    rag = LightRAG(
        working_dir=index_dir,
        llm_model_func=llm_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=embed_dim,
            max_token_size=512,
            func=embed_func,
        ),
    )
    return rag


# ── single query ──────────────────────────────────────────────────────────────

async def ask_async(rag, question: str, mode: str) -> str:
    from lightrag import QueryParam

    await rag.initialize_storages()
    response = await rag.aquery(
        question,
        param=QueryParam(
            mode=mode,
            only_need_context=False,
            response_type="multiple paragraphs",
            top_k=60,
            chunk_top_k=40,
        ),
    )
    return response


def ask(rag, question: str, mode: str = RETRIEVAL_MODE) -> str:
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            raise RuntimeError
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(ask_async(rag, question, mode))


# ── chat loop ─────────────────────────────────────────────────────────────────

def run_chat(rag, output_dir: str, mode: str):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    session_id  = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file    = Path(output_dir) / f"chat_{session_id}.jsonl"
    history     = []
    turn        = 0

    print("\n" + "═" * 60)
    print("  Medical RAG Chatbot  |  ketik 'exit' atau 'quit' untuk keluar")
    print("  Retrieval mode :", mode)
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

        # ── special commands ────────────────────────────────────────
        if user_input.lower() == "/mode":
            new_mode = input("Pilih mode (naive/local/global/hybrid): ").strip().lower()
            if new_mode in {"naive", "local", "global", "hybrid"}:
                mode = new_mode
                print(f"[INFO] Mode diubah ke: {mode}\n")
            else:
                print("[WARN] Mode tidak dikenal, tetap menggunakan:", mode)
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

        # ── build query with PICO guardrail ─────────────────────────
        if turn == 0:
            full_query = f"{PICO_GUARDRAIL}\n\n{user_input}"
        else:
            context_snippet = (history[-1]["content"] or "")[:300] if history else ""
            full_query = (
                f"{PICO_GUARDRAIL}\n\n"
                f"Konteks sebelumnya: {context_snippet}\n\n"
                f"Pertanyaan baru: {user_input}"
            )

        # ── generate ─────────────────────────────────────────────────
        print("Bot: [sedang memproses...]\r", end="", flush=True)
        try:
            start_time = datetime.now()
            response = ask(rag, full_query, mode)
            elapsed = (datetime.now() - start_time).total_seconds()
            if response is None:
                response = "[ERROR] Model returned no response."
        except Exception as e:
            response = f"[ERROR] {e}"
            elapsed = 0.0

        print(f"Bot: {response}\n")
        print(f"[{elapsed:.2f}s]\n")

        turn += 1
        history.append({"role": "user",      "content": user_input})
        history.append({"role": "assistant",  "content": response})

        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "turn"      : turn,
                "user"      : user_input,
                "bot"       : response,
                "mode"      : mode,
                "elapsed_s" : round(elapsed, 3),
                "timestamp" : datetime.now().isoformat(),
            }, ensure_ascii=False) + "\n")

    print(f"\n[INFO] Log percakapan disimpan → {log_file}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    import argparse

    global OLLAMA_BASE_URL

    parser = argparse.ArgumentParser(description="LightRAG Medical Chatbot")
    parser.add_argument("--index_dir",  type=str, default=INDEX_DIR)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--mode",       type=str, default=RETRIEVAL_MODE,
                        choices=["naive", "local", "global", "hybrid"])
    parser.add_argument("--ollama_url", type=str, default=OLLAMA_BASE_URL)
    args, _ = parser.parse_known_args()

    OLLAMA_BASE_URL = args.ollama_url

    if not Path(args.index_dir).exists():
        raise FileNotFoundError(
            f"Index directory '{args.index_dir}' not found. "
            "Run index_lightrag.py first."
        )

    import httpx
    try:
        r = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
        print(f"[INFO] Ollama running. Available models: {models}")
        if not any(MODEL_PATH in m for m in models):
            print(f"[WARN] Model '{MODEL_PATH}' not found locally.")
    except Exception as e:
        print(f"[ERROR] Cannot reach Ollama at {OLLAMA_BASE_URL}: {e}")
        return

    cache_file = Path(args.index_dir) / "kv_store_llm_response_cache.json"
    if cache_file.exists():
        cache_file.unlink()
        print("[INFO] LLM response cache cleared.")

    print(f"[INFO] Loading LightRAG index from {args.index_dir} ...")
    rag = build_lightrag(args.index_dir)

    print(f"[INFO] Testing model: {MODEL_PATH}")
    test_resp = ask(rag, "Reply with only: 'Model loaded: <your model name>'", mode="naive")
    print(f"[SANITY CHECK] {test_resp}\n")

    run_chat(rag, output_dir=args.output_dir, mode=args.mode)

if __name__ == "__main__":
    main()