# LLM-Engineering - PART 4 of the tutorial series

Small, self-contained scripts for getting started with LLM engineering: chatting with local and commercial models, building chat UIs, tool-calling agents and a RAG system. All scripts use the OpenAI-compatible API, so the same code runs against [Ollama](https://ollama.com) (local) and hosted providers.

> A short tutorial walking through these scripts is planned.

## Contents

| File | What it does |
|---|---|
| `install.sh` | Sets up Ollama, pulls `gemma4`, creates a venv at `~/venvs/llm_venv` and a `.env` template for API keys |
| `first_chat_local_model.py` | Minimal terminal chat loop with a local model via Ollama |
| `first_chat_closed_model.py` | The same chat loop against a commercial model (OpenAI API) |
| `gradio_starter.py` | Chat UI with Gradio in ~25 lines, works with any OpenAI-compatible endpoint |
| `reflex_starter.py` | The same chat UI built with Reflex |
| `task_agent_with_DB.py` | To-do agent with tool calling: the LLM creates, lists and completes tasks stored in SQLite |
| `RAG_tutor.py` | RAG over your own PDFs: PDF → chunks → Qwen3 embeddings → pgvector, with query rewriting, source citations and auto-sync of new files |

## Setup

```bash
bash install.sh
source ~/venvs/llm_venv/bin/activate
```

Some scripts need extra packages that `install.sh` doesn't cover:

```bash
pip install gradio reflex ollama sentence-transformers pymupdf4llm "psycopg[binary]" pgvector
```

Put your API keys in a `.env` file (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, …). For the starter UIs, set endpoint, key and model at the top of the script.

## RAG tutor

Requirements: PostgreSQL with the `pgvector` extension and a CUDA GPU for the embedding model.

1. Add `PGUSER`, `PGPASSWORD` and optionally `PGHOST`, `PGPORT`, `PGDATABASE` (default `ragdb`) to `.env`
2. Drop PDFs into `data/raw/`
3. Run `python RAG_tutor.py`. New or changed PDFs are indexed automatically every 30 s, or via the "Sync PDFs now" button

Top-K and the minimum similarity threshold can be adjusted in the UI.

## Models

Defaults to `gemma4` via Ollama. Any model that Ollama or an OpenAI-compatible provider serves can be swapped in.
