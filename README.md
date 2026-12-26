# PocketRAG

A 100% local, privacy-first **Hybrid & Agentic RAG** CLI assistant powered by **Ollama**, **ChromaDB**, and **LangGraph**.

Drop `.txt`, `.md`, or `.pdf` files into `data/`, ingest them incrementally without duplicates, and chat with grounded file citations, safe math execution, and persistent conversation memory.

## Architecture

```text
User Query
   │
   ▼
[Router Node]  (structured output + query rewriting + math guardrail)
   ├── chat        ──► Direct chat with token-trimmed history
   ├── documents   ──► Hybrid Search (Chroma Vector + BM25 + RRF)
   │                   ──► Grounded RAG response + file/chunk/page citations
   ├── calculation ──► Safe Python AST arithmetic evaluator (no eval())
   └── complex     ──► Bounded LangGraph Tool Agent (search_documents + calculate)
```

## Key Engineering Features

- **Routed Workflow for Small Local Models:** Uses structured intent routing + few-shot prompting + deterministic Python guardrails instead of unconstrained agent loops, keeping a local 4B model (`qwen3:4b-instruct`) reliable.
- **Idempotent Incremental Ingestion:** Tracks SHA-256 file hashes and deterministic chunk IDs — skips unchanged files, re-indexes edited files, and cleans up deleted sources.
- **Hybrid Retrieval (Dense + Sparse + RRF):** Combines Chroma vector embeddings (`all-minilm:l6-v2`) with a custom Lucene-style BM25 keyword scorer using Reciprocal Rank Fusion and calibrated distance thresholds.
- **Hallucination Resistance:** Two-layer defense combining retrieval thresholds with strict structured-output grounding (`answered: bool`).
- **Persistent Multi-Thread Memory:** Uses LangGraph `SqliteSaver` (`storage/memory.db`) with token-budgeted history trimming.
- **Automated Testing & Evals:** Offline unit tests (`pytest`) plus a 13-case end-to-end AI evaluation suite measuring routing, source citation, keyword accuracy, abstention, and latency.

## Setup

1. **Install Ollama and pull local models:**
   ```bash
   ollama pull qwen3:4b-instruct
   ollama pull all-minilm:l6-v2
   ```

2. **Create a virtual environment & install dependencies:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Ingest documents from `data/`:**
   ```bash
   python main.py ingest
   ```

4. **Start chatting:**
   ```bash
   python main.py chat
   ```

   Useful CLI options & in-chat commands:
   - `python main.py chat --thread work` — use a separate saved conversation thread
   - `python main.py ingest --reset` — wipe and rebuild the vector database
   - In chat: `/sources`, `/new`, `/debug`, `/help`, `exit`

## Tests & Evaluation

```bash
# Fast offline unit tests (calculator security, BM25, memory, formatters)
pytest -v

# End-to-end AI evaluation suite (requires Ollama running)
python main.py eval
```

Latest benchmark on `qwen3:4b-instruct` + `all-minilm:l6-v2` (with domain-neutral router examples):
- **Unit Tests:** 6/6 passed
- **Intent Routing:** 13/13 (100%)
- **Source Citations:** 7/7 (100%)
- **Fact Keywords:** 10/10 (100%)
- **Abstention / Anti-Hallucination:** 12/12 (100%)
- **Avg Latency:** ~5.4s / case