import os
import csv
import json
import re
import time
import hashlib
import threading
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
import psycopg
from pgvector.psycopg import register_vector
import torch
from sentence_transformers import SentenceTransformer
import pymupdf4llm
import ollama
import gradio as gr


# You'll need a .env file in the same directory and postgres installed on your system
# You can insert any type of pdf in this folder and the LLM will take them as a base of knowledge


load_dotenv(override=True)

DB = {
    "host": os.getenv("PGHOST", "localhost"),
    "port": int(os.getenv("PGPORT", 5432)),
    "dbname": os.getenv("PGDATABASE", "ragdb"),
    "user": os.getenv("PGUSER"),
    "password": os.getenv("PGPASSWORD"),
}

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4")
EMBED_DIM = 1024
TASK = "Given a question, retrieve passages from the knowledge base that answer it"
DEFAULT_SIM_THRESHOLD = 0.35
SOURCES_MARKER = "\n\n---\n**Retrieved Sources:**"
SYNC_INTERVAL = 30
REWRITE_HISTORY_TURNS = 6
REWRITE_MAX_CHARS_PER_TURN = 1000
REWRITE_SYSTEM = (
    "You rewrite follow-up questions into standalone search queries for a textbook knowledge base. "
    "Use the conversation only to resolve references such as pronouns, 'it', 'that' or 'the second method'. "
    "Do not answer the question. Do not add information that is not implied by the conversation. "
    "Keep the language of the follow-up question. "
    "If the question is already standalone, return it unchanged."
)
REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
}

RAW_DIR = Path("data/raw")
CHUNK_DIR = Path("data/chunks")
MANIFEST = Path("data/manifest.csv")
MANIFEST_FIELDS = ["file", "sha256", "pages", "chunks", "status", "error", "processed_at"]
MAX_CHARS = 1500
BOILERPLATE = [
    re.compile(r"Access for free at openstax\.org\.?", re.IGNORECASE),
]

model = SentenceTransformer(
    "Qwen/Qwen3-Embedding-0.6B",
    device="cuda",
    model_kwargs={"torch_dtype": torch.bfloat16},
    processor_kwargs={"padding_side": "left"},
)


def embed_documents(chunks: list[str]):
    return model.encode(
        chunks,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )


def embed_query(query: str):
    return model.encode(
        query,
        prompt=f"Instruct: {TASK}\nQuery:",
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def load_manifest() -> dict[str, dict]:
    if not MANIFEST.exists():
        return {}
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def save_manifest(manifest: dict[str, dict]):
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in sorted(manifest.values(), key=lambda r: r["file"]):
            writer.writerow(row)
    tmp.replace(MANIFEST)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def list_pdfs() -> dict[str, Path]:
    return {
        p.name: p
        for p in sorted(RAW_DIR.iterdir())
        if p.is_file() and p.suffix.lower() == ".pdf"
    }


def plan(manifest: dict[str, dict]):
    on_disk = list_pdfs()
    todo = []
    for name, path in on_disk.items():
        row = manifest.get(name)
        if row is None:
            todo.append((path, "new"))
        elif row["sha256"] != sha256_of(path):
            todo.append((path, "changed"))
    removed = [name for name in manifest if name not in on_disk]
    return todo, removed


def is_stable(path: Path, wait: float = 1.0) -> bool:
    size = path.stat().st_size
    time.sleep(wait)
    return path.stat().st_size == size


def clean(text: str) -> str:
    for pattern in BOILERPLATE:
        text = pattern.sub("", text)
    return text.strip()


def chunk_page(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        while len(para) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(para[:max_chars])
            para = para[max_chars:]
        if not para:
            continue
        if current and len(current) + len(para) + 2 > max_chars:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks


def process_pdf(path: Path) -> tuple[int, int]:
    pages = pymupdf4llm.to_markdown(str(path), page_chunks=True)
    out = CHUNK_DIR / f"{path.stem}.jsonl"
    tmp = out.with_suffix(".tmp")
    n_chunks = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for page_no, page in enumerate(pages, start=1):
            for i, chunk in enumerate(chunk_page(clean(page["text"]))):
                record = {
                    "source": f"{path.stem}:p{page_no}",
                    "file": path.name,
                    "page": page_no,
                    "chunk": i,
                    "text": chunk,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                n_chunks += 1
    tmp.replace(out)
    return len(pages), n_chunks


def scan_pdfs():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    todo, removed = plan(manifest)

    for name in removed:
        (CHUNK_DIR / f"{Path(name).stem}.jsonl").unlink(missing_ok=True)
        del manifest[name]
        print(f"Removed {name}")
    if removed:
        save_manifest(manifest)

    for path, reason in todo:
        if not is_stable(path):
            print(f"{path.name} is still being copied, retrying next run")
            continue

        print(f"Processing {path.name} ({reason})")
        row = {field: "" for field in MANIFEST_FIELDS}
        row.update(file=path.name, sha256=sha256_of(path), processed_at=now())
        try:
            pages, n_chunks = process_pdf(path)
            row.update(pages=pages, chunks=n_chunks, status="ok")
            print(f"{path.name}: {pages} pages -> {n_chunks} chunks")
        except Exception as e:
            row.update(status="failed", error=str(e)[:200])
            print(f"Failed {path.name}: {e}")
        manifest[path.name] = row
        save_manifest(manifest)


def read_chunks(file: str) -> list[dict]:
    path = CHUNK_DIR / f"{Path(file).stem}.jsonl"
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_conn():
    conn = psycopg.connect(**DB)
    register_vector(conn)
    return conn


def setup_schema(conn):
    with conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                file        TEXT PRIMARY KEY,
                sha256      TEXT NOT NULL,
                indexed_at  TIMESTAMPTZ NOT NULL DEFAULT now()
            )
        """)
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id        BIGSERIAL PRIMARY KEY,
                file      TEXT NOT NULL REFERENCES documents(file) ON DELETE CASCADE,
                page      INT,
                source    TEXT,
                content   TEXT NOT NULL,
                embedding vector({EMBED_DIM}) NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS chunks_embedding_idx
            ON chunks USING hnsw (embedding vector_cosine_ops)
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS chunks_file_idx ON chunks (file)")
    conn.commit()


def count_chunks(conn) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM chunks")
        return cur.fetchone()[0]


def search(conn, query: str, k: int = 4):
    q = embed_query(query)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, source, content, embedding <=> %(q)s AS distance
            FROM chunks
            ORDER BY embedding <=> %(q)s
            LIMIT %(k)s
            """,
            {"q": q, "k": k},
        )
        return cur.fetchall()


_sync_lock = threading.Lock()


def sync_knowledge_base() -> str:
    if not _sync_lock.acquire(blocking=False):
        return "Sync already running..."
    try:
        scan_pdfs()

        wanted = {
            file: row["sha256"]
            for file, row in load_manifest().items()
            if row["status"] == "ok"
        }
        with get_conn() as conn:
            setup_schema(conn)
            with conn.cursor() as cur:
                cur.execute("SELECT file, sha256 FROM documents")
                indexed = dict(cur.fetchall())

        to_delete = [f for f in indexed if f not in wanted]
        to_index = [f for f, sha in wanted.items() if indexed.get(f) != sha]

        if not to_delete and not to_index:
            with get_conn() as conn:
                n = count_chunks(conn)
            return f"Up to date: {len(wanted)} PDFs, {n} chunks"

        if to_delete:
            with get_conn() as conn:
                with conn.cursor() as cur:
                    for f in to_delete:
                        cur.execute("DELETE FROM documents WHERE file = %s", (f,))
                conn.commit()
            for f in to_delete:
                print(f"Removed {f} from database")

        for f in to_index:
            records = read_chunks(f)
            print(f"Embedding {f} ({len(records)} chunks)")
            embeddings = embed_documents([r["text"] for r in records]) if records else []

            with get_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM documents WHERE file = %s", (f,))
                    cur.execute(
                        "INSERT INTO documents (file, sha256) VALUES (%s, %s)",
                        (f, wanted[f]),
                    )
                    cur.executemany(
                        """
                        INSERT INTO chunks (file, page, source, content, embedding)
                        VALUES (%s, %s, %s, %s, %s)
                        """,
                        [
                            (f, r["page"], r["source"], r["text"], emb)
                            for r, emb in zip(records, embeddings)
                        ],
                    )
                conn.commit()
            print(f"Indexed {f}")

        with get_conn() as conn:
            n = count_chunks(conn)
        return (
            f"{len(to_index)} PDF(s) indexed, {len(to_delete)} removed. "
            f"Total: {len(wanted)} PDFs, {n} chunks"
        )
    except Exception as e:
        return f"Sync failed: {e}"
    finally:
        _sync_lock.release()


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    return ""


def history_to_messages(history: list) -> list[dict]:
    turns = []
    for turn in history:
        if isinstance(turn, dict):
            turns.append((turn.get("role"), turn.get("content")))
        elif isinstance(turn, (list, tuple)) and len(turn) == 2:
            turns.append(("user", turn[0]))
            turns.append(("assistant", turn[1]))

    messages = []
    for role, content in turns:
        text = _text_of(content)
        if role in ("user", "assistant") and text:
            messages.append({"role": role, "content": text.split(SOURCES_MARKER)[0]})
    return messages


def rewrite_query(message: str, history: list) -> str:
    turns = history_to_messages(history)[-REWRITE_HISTORY_TURNS:]
    if not turns:
        return message

    transcript = "\n".join(
        f"{t['role'].capitalize()}: {t['content'][:REWRITE_MAX_CHARS_PER_TURN]}"
        for t in turns
    )
    user_prompt = (
        f"Conversation:\n{transcript}\n\n"
        f"Follow-up question: {message}\n\n"
        "Rewrite the follow-up question as a standalone search query."
    )

    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": REWRITE_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            format=REWRITE_SCHEMA,
            options={"temperature": 0},
        )
        query = json.loads(response["message"]["content"]).get("query", "").strip()
        return query or message
    except Exception as e:
        print(f"Query rewrite failed, using original question: {e}")
        return message


def rag_chat(message: str, history: list, top_k: int, sim_threshold: float):
    yield "_Searching..._"
    search_query = rewrite_query(message, history)

    with get_conn() as conn:
        results = search(conn, search_query, k=int(top_k))

    hits = [
        (id_, source, content, 1.0 - dist)
        for id_, source, content, dist in results
        if 1.0 - dist >= sim_threshold
    ]

    if hits:
        context_block = "\n\n---\n\n".join(
            f"[{i}] ({source})\n{content}"
            for i, (_, source, content, _) in enumerate(hits, start=1)
        )
        source_lines = "\n".join(
            f"- [{i}] `{source}` (Similarity: `{sim:.3f}`)"
            for i, (_, source, _, sim) in enumerate(hits, start=1)
        )
    else:
        context_block = "(no documents above the similarity threshold)"
        source_lines = "- no matches above the similarity threshold"

    sources_footer = f"{SOURCES_MARKER}\n*Search query:* `{search_query}`\n\n{source_lines}"

    system_prompt = (
        "You are a tutor backed by a local RAG database of textbooks. "
        "Answer ONLY using the retrieved context below. Cite passages inline with their number, e.g. [1] or [2][3]. "
        "If the context does not contain the answer, say so explicitly and do not guess or fill in from "
        "general knowledge. Respond in the same language as the user's question.\n\n"
        f"### Retrieved Context\n{context_block}"
    )

    messages = [{"role": "system", "content": system_prompt}]
    messages += history_to_messages(history)
    messages.append({"role": "user", "content": message})

    partial = ""
    stream = ollama.chat(model=OLLAMA_MODEL, messages=messages, stream=True)
    for chunk in stream:
        delta = chunk["message"]["content"]
        if delta:
            partial += delta
            yield partial

    yield partial + sources_footer


def build_ui():
    with gr.Blocks(title="Chemistry RAG · Qwen3 + pgvector + Gemma 4") as demo:
        gr.Markdown(
            "# Chemistry Textbook RAG\n"
            f"**Embeddings:** `Qwen/Qwen3-Embedding-0.6B` · **Vector DB:** `pgvector (HNSW)` · "
            f"**LLM:** `{OLLAMA_MODEL}` · **Sources:** PDFs in `{RAW_DIR}/`"
        )

        with gr.Row():
            top_k = gr.Slider(1, 10, value=4, step=1, label="Top-K Chunks")
            sim_threshold = gr.Slider(0.0, 1.0, value=DEFAULT_SIM_THRESHOLD, step=0.01,
                                      label="Min. Similarity")
            sync_btn = gr.Button("Sync PDFs now", variant="secondary")
            status_box = gr.Textbox(value="Ready", label="Knowledge Base Status", interactive=False)

        sync_btn.click(fn=sync_knowledge_base, outputs=[status_box])

        timer = gr.Timer(value=SYNC_INTERVAL)
        timer.tick(fn=sync_knowledge_base, outputs=[status_box])

        gr.ChatInterface(
            fn=rag_chat,
            type="messages",
            additional_inputs=[top_k, sim_threshold],
            examples=[
                ["What is a Lewis structure and how do I draw one?", 4, DEFAULT_SIM_THRESHOLD],
                ["Explain Le Chatelier's principle with an example.", 4, DEFAULT_SIM_THRESHOLD],
                ["How do SN1 and SN2 reactions differ?", 4, DEFAULT_SIM_THRESHOLD],
            ],
        )

    return demo


if __name__ == "__main__":
    print(sync_knowledge_base())
    app = build_ui()
    app.launch()
