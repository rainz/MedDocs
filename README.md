# SBC RAG Ingestion Pipeline

A production-grade Retrieval-Augmented Generation (RAG) system for medical
insurance Summary of Benefits & Coverage (SBC) documents.

## What it does

| Module | Purpose |
|--------|---------|
| `ingest.py` | Parse SBC PDFs → extract text + tables → chunk → embed → store in ChromaDB |
| `query.py` | Retrieve relevant chunks → answer questions via Claude |

---

## Setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your Anthropic API key
export ANTHROPIC_API_KEY=sk-ant-...
```

---

## Ingestion — loading your SBC PDFs

### Run the demo (no PDFs needed)
```bash
python ingest.py --demo
```
Generates and ingests 3 synthetic SBC plans (BlueCross Gold, Aetna Silver,
UnitedHealth Bronze) so you can explore the system immediately.

### Ingest a single PDF
```bash
python ingest.py --pdf ./plans/my_plan.pdf --plan-name "BlueCross Gold 2024"
```

### Batch ingest an entire folder
```bash
python ingest.py --dir ./sbc_documents/
```
Plan names are inferred from filenames: `BlueCross_Gold_2024.pdf` → `"BlueCross Gold 2024"`

### List what's been ingested
```bash
python ingest.py --list
```

---

## Querying

### Interactive REPL (recommended for exploration)
```bash
python query.py
```
Then type commands:
```
You: ask What is the specialist copay for each plan?
You: compare prescription drug coverage
You: optimize
You: plans
You: quit
```

### One-shot question from the command line
```bash
python query.py --question "What is the out-of-pocket maximum?"
python query.py --compare "emergency room coverage"
python query.py --optimize '{"pcp_visits":4,"specialist_visits":2,"rx_use":"generic","is_family":true}'
```

---

## Architecture

```
SBC PDFs
   │
   ▼
ingest.py
   ├── pdfplumber          → extract text + tables per page
   ├── section detection   → tag chunks by SBC section (deductible, copay, etc.)
   ├── text splitter       → 600-char overlapping chunks
   ├── structured extractor→ regex-based numeric field extraction
   └── ChromaDB            → embed (all-MiniLM-L6-v2) + store with metadata
          │
          ▼
query.py
   ├── query rewriter      → expand casual questions to insurance terminology
   ├── metadata filtering  → restrict retrieval to selected plans/sections
   ├── hybrid retrieval    → semantic search + section-hint pass
   ├── context formatting  → labelled chunks with plan/section/page citations
   └── Claude (Opus)       → generate answers, comparisons, cost advice
```

---

## Ingestion pipeline details

### PDF parsing strategy
SBC documents follow a standard CMS layout with two content types:

1. **Tables** — contain the most important cost-sharing data (copay grids,
   coverage levels). Extracted with `pdfplumber.extract_tables()` and
   formatted as pipe-delimited text to preserve structure.

2. **Prose** — narrative text, exclusions, prior auth requirements.
   De-duplicated against table content, then split into overlapping chunks.

### Section detection
Every chunk is tagged with its semantic SBC section (e.g. `deductible`,
`copay`, `prescription_drugs`, `prior_auth`) using regex matching against
a curated list of CMS SBC section headers. This enables:
- Targeted retrieval (e.g. "only search the Rx section")
- Metadata-filtered queries (e.g. "compare deductibles across all plans")

### Chunking
```
CHUNK_SIZE    = 600 chars   (≈ 100-120 tokens, fits well in context)
CHUNK_OVERLAP = 80 chars    (preserves sentence continuity across chunks)
```
Text is split at paragraph → newline → space boundaries to avoid
cutting mid-sentence.

### Structured field extraction
In addition to embedding, the pipeline runs a regex pass to extract key
numeric fields into a structured manifest:
- Individual/family deductibles
- OOP maximums
- PCP and specialist copays
- Generic Rx cost
- HSA eligibility
- Referral requirements

These are used by the cost optimizer for fast numeric comparisons without
needing to retrieve from the vector DB.

---

## Upgrading the embedding model

The default uses ChromaDB's built-in `all-MiniLM-L6-v2` (free, no API key).
For production, swap to a higher-quality model:

```python
# In ingest.py and query.py, replace get_collection() with:

from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

ef = OpenAIEmbeddingFunction(
    api_key    = os.environ["OPENAI_API_KEY"],
    model_name = "text-embedding-3-small",   # or text-embedding-3-large
)
```

Or use Voyage AI (Anthropic's recommended embedder):
```bash
pip install voyageai
```
```python
import voyageai

class VoyageEmbeddingFunction:
    def __init__(self):
        self.client = voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])
    def __call__(self, input: list[str]) -> list[list[float]]:
        result = self.client.embed(input, model="voyage-3")
        return result.embeddings

ef = VoyageEmbeddingFunction()
```

---

## Scaling to production

| Concern | Recommendation |
|---------|---------------|
| Vector DB | Replace ChromaDB with Pinecone, Weaviate, or pgvector |
| Embeddings | Upgrade to `voyage-3` or `text-embedding-3-large` |
| Structured data | Store extracted fields in Postgres for SQL-based cost math |
| OCR | Add `pytesseract` fallback for scanned PDFs |
| Table parsing | Tune `pdfplumber` table settings per insurer's PDF format |
| Caching | Cache embeddings to avoid re-embedding unchanged documents |
| Auth | Add plan-level access control so users only see their plans |
| Monitoring | Log retrieval scores; flag low-confidence answers for human review |

---

## File structure

```
sbc_rag/
├── ingest.py          # PDF parsing, chunking, embedding, storage
├── query.py           # Retrieval, Q&A, comparison, cost optimization
├── requirements.txt   # Python dependencies
├── README.md          # This file
└── chroma_db/         # Created at runtime
    ├── manifest.json  # Human-readable index of ingested plans
    └── ...            # ChromaDB internal files
```
