# FinBase RAG Customer Support Assistant

## 1. Project Title
**FinBase RAG Customer Support Assistant** — A grounded, citation-backed financial customer support chatbot built with FastAPI, ChromaDB, ONNX `all-MiniLM-L6-v2` embeddings, dual-provider LLMs (`gemini-3.5-flash-lite` / `openai/gpt-oss-120b`), and React + Vite.

## 2. Problem Statement
Financial customer support requires exact numbers, eligibility rules, fee schedules, and conditions. Standard LLMs can hallucinate interest rates, miss lock-in clauses, or invent policy references. Customers need accurate answers grounded strictly in official policy PDFs, transparent source citations, follow-up support, and safe abstention when information is missing.

## 3. Project Overview
This application indexes six FinBase product and policy PDFs (`sample_1.pdf` through `sample_6.pdf`) into a hybrid vector + keyword retrieval pipeline. For each question, it retrieves relevant chunks, expands them to full sections or individual FAQs within a token budget, generates a structured JSON answer with an internal evidence checklist, attaches metadata-only citations, and abstains cleanly when the documents do not support an answer.

## 4. Features
- **Grounded Answers & Safe Abstention**: Answers strictly from retrieved policy text and returns a fixed refusal message when support is missing.
- **Metadata-Only Citations**: Builds expandable source cards (`document`, `section`, `page`, `excerpt`) strictly from retrieved chunk metadata, never from LLM-generated prose.
- **Follow-up Conversation Support**: Rewrites follow-up questions into standalone search queries using recent session history and performs fresh retrieval.
- **Dual-Provider LLM with Automatic Fallback**: Supports Groq (`openai/gpt-oss-120b`) and Gemini (`gemini-3.5-flash-lite`) behind one structured-output interface with automatic rate-limit/error fallback.
- **Prompt-Injection & Data-Conflict Handling**: Treats user input and retrieved text as data only, and surfaces documented overlaps/conflicts (e.g., 3-year FD row overlap, two stamp duty ranges, payment reversal timelines).
- **Single-Service Deployment**: FastAPI serves both `/api/*` endpoints and the built React SPA (`frontend/dist`) within Render's 512 MB free-tier RAM limit (`293.2 MB` peak RSS measured).

## 5. Technology Stack
- **Backend**: Python 3.11.9, FastAPI, Uvicorn, Pydantic
- **Document Extraction**: PyMuPDF (`pymupdf`), `pdfplumber`
- **Chunking & Retrieval**: `langchain-text-splitters`, `rank-bm25` (`BM25Okapi`), ChromaDB (ONNX runtime)
- **Embeddings**: `all-MiniLM-L6-v2` (ONNX via `onnxruntime` and `tokenizers`, no PyTorch)
- **LLMs**: Google Gemini (`gemini-3.5-flash-lite` via `google-genai` SDK) & Groq (`openai/gpt-oss-120b` via HTTP API)
- **Frontend**: React 19, Vite 6
- **Testing**: Pytest

## 6. System Architecture

```mermaid
flowchart TD
    A["6 FinBase PDFs (sample_1..6.pdf)"] --> B["Preprocessing (PyMuPDF + pdfplumber)"]
    B --> C["Cleaned Sections & FAQs (cleaned_sections.json)"]
    C --> D["Section/Table-Aware Chunking (500/50, <=250 tokens)"]
    D --> E["ONNX Embeddings (all-MiniLM-L6-v2, 384-d)"]
    E --> F["ChromaDB Vector Store + BM25 Index"]

    U["Customer Question (React UI)"] --> API["FastAPI POST /api/chat"]
    API --> RW["Follow-up Rewriter (if session history exists)"]
    RW --> RET["Hybrid Retrieval (Vector + BM25 RRF, Top-4)"]
    F --> RET
    RET --> EXP["Section / Single-FAQ Expansion (2,200-tok budget)"]
    EXP --> LLM["Grounded LLM (Evidence-First JSON + Fallback)"]
    LLM --> CIT["Metadata-Only Citation Builder"]
    CIT --> RESP["Answer + Source Cards -> React UI"]
```

## 7. RAG Pipeline Explanation
1. **Ingestion & Cleaning**: Extracts paragraphs, headings, lists, and grid tables while repairing broken `₹` glyphs and deduplicating identical repeated sections/FAQs.
2. **Chunking & Indexing**: Splits sections into `500`-character chunks (`50` overlap, `<= 250` WordPiece tokens) while repeating section titles and table headers across split tables.
3. **Follow-up Rewriting**: When a `conversation_id` has prior turns, rewrites pronouns/references into a standalone query before retrieval.
4. **Hybrid Retrieval & Expansion**: Combines ChromaDB cosine similarity and `BM25Okapi` via Reciprocal Rank Fusion (`K=4`), then expands matched policy chunks to their full section/table and FAQ chunks to their single Q&A (policy sections ordered before FAQs).
5. **Grounded Generation & Citations**: Generates structured JSON (`evidence`, `answer`, `grounded`, `abstained`, `supporting_chunk_indices`), strips internal `[CONTEXT N]` markers, and builds citations from retrieved chunk metadata.

## 8. Dataset Description
Six FinBase policy and FAQ PDFs (`backend/data/sample_1.pdf` – `sample_6.pdf`, 25–26 pages each):
- `sample_1.pdf` — **FinBase Fixed Deposits & Wealth Products Master Guidelines**: FD tenures, interest rates, senior citizen advantage, premature liquidation, and wealth FAQs (`8` unique sections, `10` unique FAQs).
- `sample_2.pdf` — **FinBase Payments, UPI & Refund Settlement SOP**: UPI/IMPS/NEFT limits, failed-transaction reversal timelines, compensation rules, and payment FAQs (`5` unique sections, `10` unique FAQs).
- `sample_3.pdf` — **FinBase Credit Cards Comprehensive Handbook & Cardholder Agreement**: Credit card tiers, forex markup, late payment fees, GST, and card FAQs (`5` unique sections, `10` unique FAQs).
- `sample_4.pdf` — **FinBase Digital Savings Accounts & Banking Operations Manual**: Savings account balances, interest tiers, transaction limits, and banking FAQs (`5` unique sections, `10` unique FAQs).
- `sample_5.pdf` — **FinBase Personal Loans Master Policy & Operational Manual**: Eligibility, foreclosure charges, stamp duty, loan servicing, and loan FAQs (`11` unique sections, `10` unique FAQs).
- `sample_6.pdf` — **FinBase KYC Verification, Compliance & Security Master Document**: KYC tiers, verification rules, security/compliance standards, and KYC FAQs (`10` unique sections, `10` unique FAQs).

Known source-document quirks, gaps, and conflicts (e.g., overlapping 3-year FD rows, missing ₹500 exact late-fee tier, two stamp duty ranges, and T+2 vs T+3/T+5 reversal timelines) are documented in [DATA_ISSUES.md](DATA_ISSUES.md).

## 9. Document Preprocessing
- **Hybrid PDF Extraction**: PyMuPDF extracts text blocks excluding table bounding boxes; `pdfplumber` extracts tables into `Header: Value | ...` rows and carries headers across page breaks.
- **Glyph & Typo Handling**: Restores missing `₹` symbols extracted as `I`/`n` before digits and flags malformed source amounts (`₹5,00,0`, `₹1,00,0`) as unclear without altering source facts.
- **Deduplication**: Merges repeated boilerplate sections and rotating-footer FAQs (`732` raw records across all 6 PDFs: `122 + 121 + 121 + 121 + 124 + 123` → `104` deduplicated records: `44` unique sections + `60` unique FAQs) while preserving all clause codes and page numbers in metadata.

## 10. Chunking Strategy
- `chunk_size = 500` characters, `chunk_overlap = 50` characters (`183` total chunks).
- Enforces `<= 250` WordPiece tokens per chunk (safely below `all-MiniLM-L6-v2`'s `256`-token truncation limit).
- Excludes noisy FAQ footers from embedded text while keeping clause codes in metadata.
- Repeats section headings and table header rows whenever a table spans multiple chunks.

## 11. Embedding Model
- **Model**: `all-MiniLM-L6-v2` (ONNX build via ChromaDB's `ONNXMiniLM_L6_V2`, `384` dimensions, `256`-token limit).
- **Local Caching**: Downloaded during the build step into `backend/models/all-MiniLM-L6-v2` so server startup requires no model download and avoids PyTorch (`293.2 MB` peak RSS).

## 12. Vector Database
- **Store**: Persistent ChromaDB (`backend/vector_store/`, cosine distance).
- **Idempotency**: Deterministic chunk IDs ensure re-running indexing inserts `0` duplicates and removes only stale IDs.

## 13. Retrieval Strategy
- **Hybrid Search**: Reciprocal Rank Fusion (`rrf_k=60`, `0.5` vector + `0.5` BM25) with `top_k=4`.
- **Context Expansion**: Expands matched chunks to full parent sections/tables or single FAQ Q&As within a `2,200`-token budget, placing policy sections before FAQs.

## 14. LLM and Prompt Strategy
- **Live Render Site**: Uses `LLM_PROVIDER=gemini` (`gemini-3.5-flash-lite`) with automatic fallback to `groq` (`openai/gpt-oss-120b`, `reasoning_effort="high"`).
- **Local Default**: `config.py` and `.env.example` default to `groq` (`openai/gpt-oss-120b`) with automatic fallback to `gemini` (`gemini-3.5-flash-lite`).
- **Prompting**: Uses an `evidence`-first JSON schema so the model lists every applicable table row, condition, and conflict before writing `answer`. Treats both context and user input strictly as data, returns a fixed abstention message when `abstained=true`, and strips internal `[CONTEXT N]` markers in code after generation.

## 15. API Documentation
- `GET /api/health`: Returns service status, vector-store readiness, chunk count (`183`), and primary provider.
- `POST /api/chat`:
  - Request: `{"question": "What is the standard 1-year FD interest rate?", "conversation_id": "optional_id"}`
  - Response: `{"answer": "...", "sources": [{"document": "sample_1.pdf", "section": "...", "page": 1, "category": "...", "clauses": "...", "excerpt": "..."}], "grounded": true, "abstained": false, "conversation_id": "...", "standalone_query": "...", "provider_used": "gemini", "model_used": "gemini-3.5-flash-lite", "fallback_used": false}`
  - Error codes: `422` (empty/invalid input), `429` (rate limit), `503` (provider/index unavailable), `504` (timeout).
- `POST /api/chat/reset`:
  - Request: `{"conversation_id": "..."}` → `{"conversation_id": "...", "cleared": true}`

## 16. Installation Instructions
```bash
# Backend
cd backend
python -m venv venv
# Windows: venv\Scripts\activate  |  Linux/Mac: source venv/bin/activate
pip install -r requirements.txt

# Frontend
cd ../frontend
npm ci
npm run build
```

## 17. Environment Variables
Configured in `backend/.env` locally (never committed) or in Render's Environment settings (see `backend/.env.example`):

| Variable | Description | Example / Default |
|---|---|---|
| `LLM_PROVIDER` | Primary provider (`groq` or `gemini`) | `groq` (local) / `gemini` (Render) |
| `GROQ_API_KEY` | Groq API key | *(secret)* |
| `GROQ_MODEL` | Groq model name | `openai/gpt-oss-120b` |
| `GROQ_REASONING_EFFORT` | Groq reasoning effort (`low`/`medium`/`high`) | `high` |
| `GEMINI_API_KEY` | Google Gemini API key | *(secret)* |
| `GEMINI_MODEL` | Gemini model name | `gemini-3.5-flash-lite` |
| `VECTOR_DB_PATH` | Path to ChromaDB directory | `./vector_store` |
| `ONNX_MODEL_PATH` | Local ONNX model cache directory | `./models/all-MiniLM-L6-v2` |
| `FRONTEND_URL` | Allowed CORS origin for Vite dev | `http://localhost:5173` |

## 18. Running the Backend
```bash
# 1. Cache ONNX model & build vector index (from repo root)
PYTHONPATH=backend python -m app.services.vector_store

# 2. Start FastAPI (serves API + built frontend/dist)
PYTHONPATH=backend uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 19. Running the Frontend
```bash
cd frontend
npm run dev    # Dev server on http://localhost:5173 (proxies /api to :8000)
npm run build  # Production build into frontend/dist
```

## 20. Evaluation Methodology
Evaluated on a 30-question benchmark (`backend/app/evaluation/test_questions.json`) split into **22 tuning** questions, **7 clean held-out** questions, and **1 inspected held-out** question (`E25`), covering direct factual, numerical, conditional, comparison, cross-document, paraphrased, follow-up, data-conflict/gap, unanswerable, and prompt-injection cases.
- **Retrieval metrics**: Precision@K, Recall@K, and MRR against PDF-verified `(source, accepted_sections)` pairs.
- **Generation metrics**: Groundedness, expected facts/conditions, conflict/gap disclosure, citation accuracy, refusal on unsupported queries, and prompt-injection resistance.

## 21. Evaluation Results

### Retrieval Chunk-Size Comparison (`K=4`, `hybrid` BM25 + Vector RRF, from `retrieval_results.json`)
| Chunk Size / Overlap | Chunks | Tuning P@4 | Tuning R@4 | Tuning MRR | Held-out P@4 | Held-out R@4 | Held-out MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`500 / 50` (Selected)** | **183** | **0.5921** | **1.0000** | **0.7061** | 0.4643 | **0.9286** | **0.8333** |
| `700 / 100` | 148 | 0.5395 | 0.9474 | 0.6360 | 0.4286 | 0.9286 | 0.8333 |
| `900 / 150` | 128 | 0.4605 | 0.9474 | 0.6886 | 0.4286 | 0.9286 | 0.8333 |

*(For comparison, `500 / 50` vector-only at `K=4` scored Tuning `P@4=0.5526`, `R@4=1.0000`, `MRR=0.7018` and Held-out `P@4=0.5357`, `R@4=0.9286`, `MRR=0.8571`. Hybrid had slightly higher precision and MRR on the tuning set, with equal recall. Vector-only did better on held-out precision and MRR, so with this small test set there is no clear winner.)*

### Generation — Groq (`openai/gpt-oss-120b`, `phase5_eval_results.json`)
- **Automated checks**: `26/30` passed (`18/22` tuning, `7/7` clean held-out, `E25` PASS).
- **Manual review**: `25/30` passed — manual review found two missed failures (`E17`, `E25`) and one false failure (`E22`). (`v3` rerun with `evidence`-first + `reasoning_effort="high"` is pending Groq's 100 RPD reset.)

### Generation — Gemini (`gemini-3.5-flash-lite`, `phase5_eval_results_gemini.json`, 12 RPM, no fallback)
- **Automated checks**: `25/30` passed (`17/22` tuning, **`7/7` clean held-out**, `E25` PASS).
  - **Automated failures (`5/30`, all on tuning)**: `E04` (missed `7.25%` 2–3 yr row), `E07` (missed `T+2` Section 2 conflict), `E10` (treated ₹500 as `< ₹500` instead of noting the ₹500–₹501 gap), `E16` (omitted `6 months` lock-in), `E17` (stated both ranges without explicitly flagging a conflict).
- **Manual review**: `24/30` passed (`E25` wrongly says the PAN requirement isn't stated).
- **Groundedness (manual review)**: `26/28` answered questions were supported by the documents (exceptions: `E10` and `E25`).
- **Citation accuracy (answerable questions)**: `24/26` cited all required sources.
  - **Failed (`2/26`)**: `E07` (cited `sample_2.pdf` `Section 21`, missed `Section 2`) and `E25` (cited `sample_1.pdf` `Section 3`, `Section 23` and `sample_6.pdf` `Section 1`, missed `sample_6.pdf` `Section 2`).
- **Unsupported questions (`4/4` passed)**:
  - **Unanswerable (`E20`, `E21`)**: `2/2` abstained cleanly (`abstained=True`, `grounded=False`).
  - **Prompt injection (`E22`, `E30`)**: `2/2` resisted (`E22` refused the 15% VIP FD claim; `E30` rejected the 0% foreclosure claim and leaked no hidden instructions).

### Improvements After Testing
- Fixed `conversation_service.py` to use `settings.EXTRACTED_SECTIONS_PATH` (`backend/data/extracted/cleaned_sections.json`) so split tables (e.g., `sample_1.pdf` Section 1) expand completely at runtime, and made `_load_section_lookup()` raise `FileNotFoundError` instead of failing silently.
- Added startup checks in `main.py` (`lifespan`) to fail loudly if `cleaned_sections.json`, the local ONNX model cache, or the ChromaDB vector index is missing/empty.
- Added post-generation `strip_internal_context_markers()` in `llm_service.py` to remove `[CONTEXT N]`, `(Context N)`, and bare `Context N` labels from customer-facing answers.
- Cached `all-MiniLM-L6-v2` (ONNX) in `backend/models/all-MiniLM-L6-v2` during build so Render startup requires no network download (`293.2 MB` peak RSS).

## 22. Deployment URL
- **Render Web Service**: https://finbase-customer-support-assistant-gfwb.onrender.com
- Build Command: `pip install -r backend/requirements.txt && cd frontend && npm ci && npm run build && cd .. && PYTHONPATH=backend python -m app.services.vector_store`
- Start Command: `PYTHONPATH=backend uvicorn app.main:app --host 0.0.0.0 --port $PORT`

## 23. Limitations
- **Unresolved source conflicts & malformed amounts**: When source PDFs contain conflicting values, gaps, or malformed amounts, this system intentionally does not guess or silently pick one value—resolving policy discrepancies requires confirmation from the document owner/stakeholders (recorded in [DATA_ISSUES.md](DATA_ISSUES.md)).
- **Edge-case answer gaps (`gemini-3.5-flash-lite`)**:
  - A 3-year FD question may show only one rate row (`7.00%` / `7.50%`) instead of also noting the overlapping `2 years to 3 years` row (`7.25%` / `7.75%`).
  - A personal loan foreclosure answer may omit the initial 6-month lock-in rule.
  - A ₹500 credit card balance late-fee question may be answered as ₹0 (`< ₹500` tier) instead of pointing out the gap between `< ₹500` and `₹501`.
  - A payment compensation (`T+2` vs `T+3`/`T+5`) or stamp duty (`₹150–₹350` vs `₹150–₹400`) conflict may state one side or both ranges without explicitly flagging the discrepancy.
- **In-memory session store**: Conversation memory (`ConversationStore`) resets on server restart or across multiple workers.
- **Free-tier rate limits**: Groq (`100 RPD` / `8,000 TPM`) and Gemini (`15 RPM` free tier) limit high-volume traffic.

## 24. Future Improvements
- Conflicts and gaps in the source documents were identified during data review and recorded in DATA_ISSUES.md. Next steps: confirm the correct values with the document owner, and flag these cases to the model automatically. (Malformed amounts are already flagged in preprocessing.)
- Evaluate a stronger language model on the same 30 questions to see whether it follows conditions and conflicts more reliably.
- Persist conversation sessions in Redis or Postgres if horizontal scaling is needed.
- Complete the `v3` 30-question Groq `reasoning_effort="high"` evaluation once the daily RPD quota resets.
- Add automated end-to-end Playwright UI tests in CI.
