# FAQ Chatbot with RAG — NovaHR

A FAQ support chatbot built with **RAG** (Retrieval-Augmented Generation). It processes a fictional HR SaaS FAQ document (NovaHR), splits it into chunks, generates embeddings, and indexes them in a local vector store. For each user question, it retrieves the most relevant chunks and generates an answer with an LLM, returning a structured JSON (`user_question`, `system_answer`, `chunks_related`) for transparency and auditability. It also includes an optional **evaluator agent** that scores the quality of each answer.

## Setup

**Requirements:** Python 3.10+ (tested with 3.13).

1. Activate the virtual environment (or create one with `python -m venv venv`).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   and fill in `OPENAI_API_KEY` with your OpenAI API key. The rest of the variables (`LLM_MODEL`, `CHROMA_PERSIST_DIR`, `TOP_K`) have sensible defaults and are optional.

## Usage

### 1. Index the source document

```bash
python src/build_index.py
```

Walks `data/`, loads each supported file (`.txt`, `.docx`, `.pdf`), splits it into chunks, generates their embeddings, and persists them to `storage/chroma_db/` (regenerated on every run; not versioned in git).

### 2. Query the chatbot

```bash
python src/query.py --question "How do I onboard a new employee?"
```

Options:
- `--top-k N`: number of chunks to retrieve (default: `TOP_K` from `.env`, 5).
- `--output file.json`: besides printing the JSON to stdout, saves it to a file.
- `--evaluate`: attaches an `evaluation` field to the JSON with the score (0–10) and justification from the evaluator agent.

Example with evaluation:
```bash
python src/query.py --question "What happens to my data if I cancel the service?" --evaluate
```

See `outputs/sample_queries.json` for real input/output examples.

### 3. Run the tests

```bash
pytest
```

## Project structure

```
M2-PI/
├── .env.example          # environment variable template
├── requirements.txt       # dependencies
├── pytest.ini             # pytest config (adds src/ to the pythonpath)
├── data/
│   └── faq_document.txt   # source document (NovaHR FAQs, ~1300 words)
├── src/
│   ├── config.py           # env vars, paths, chunking parameters
│   ├── loader.py           # document loading (.txt/.docx/.pdf) by extension
│   ├── chunking.py         # document splitting + ingestion into the vector store
│   ├── embeddings.py       # embeddings model (OpenAI)
│   ├── vector_store.py     # building/opening the Chroma vector store
│   ├── build_index.py      # entry point: indexing pipeline
│   ├── llm.py               # chat model + answer-generation chain (RAG)
│   ├── evaluator.py         # answer-quality evaluator agent (bonus)
│   ├── query.py             # entry point: query pipeline
│   └── schemas.py           # Pydantic models (ChunkRef, QueryResult, EvalResult)
├── storage/chroma_db/      # persisted Chroma index (generated, not versioned)
├── outputs/
│   └── sample_queries.json # sample query-answer pairs
└── tests/                  # unit/integration tests (pytest, API calls mocked)
```

## Technical decisions

- **LangChain** as the orchestration framework: it provides ready-made loaders, splitters, integration with Chroma and `ChatOpenAI`/`OpenAIEmbeddings`, and LCEL chains (`prompt | llm | parser`) that are simple to compose for the generation flow and the evaluator.
- **Chunking:** `RecursiveCharacterTextSplitter` with `chunk_size=600` and `chunk_overlap=100`, hierarchical separators (`\n\n\n`, `\n\n`, `\n`, `. `, `" "`). Prioritizes keeping paragraphs and full question-answer pairs intact (the source document is already structured as Q&A sections) before falling back to sentence or word breaks. With the current document this produces **47 chunks**, well above the 20-chunk minimum.
- **Vector store:** Chroma (`langchain-chroma`), persisted to disk under `storage/chroma_db/`. Chosen for being embedded (no external service required) and easy to set up locally, which fits this project's scale.
- **Vector search:** `similarity_search_with_score()` (k-NN over cosine distance) instead of LangChain's `retriever` abstraction, because it exposes the score for each retrieved chunk — needed to make `chunks_related` auditable. MMR was not implemented: for an FAQ document with well-delimited questions, prioritizing the most relevant chunks (instead of diversifying) yields better answers.
- **`TOP_K=5`**: default that balances giving the LLM enough context without diluting relevance with loosely related chunks.
- **Generation prompt** (`llm.py`): instructs the model to answer **only** from the retrieved context, and to explicitly say it doesn't have the information if the chunks aren't enough to answer — this avoids hallucinations beyond the source document.
- **Evaluator agent (bonus)** (`evaluator.py`): a second LCEL chain that uses `with_structured_output(EvalResult)` on `ChatOpenAI` to force a structured output (score 0–10 + justification) without manual parsing. It scores chunk relevance, precision (no invented information), and completeness. It's optional via `--evaluate` in `query.py`, so it doesn't add cost or coupling to the main query pipeline.

## Known limitations

- If a question isn't covered by the source document, the model is instructed to say it doesn't have that information — but since it's LLM-based, there's no absolute guarantee it will never hallucinate; the prompt mitigates but doesn't eliminate that risk.
- The Chroma index is not versioned in git (`storage/` is in `.gitignore`) — `build_index.py` needs to run once before `query.py` can be used.
- `chunks_related[].score` is a **distance** (lower = more similar), not a normalized 0–1 similarity; it wasn't transformed in order to avoid introducing an arbitrary extra scale.
- The evaluator makes one extra LLM call per question — use `--evaluate` only when you need to measure quality, not on every query in production.
