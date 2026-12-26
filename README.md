# Assignment 06: Retrieval Evaluation for University of Peshawar RAG

## 1. Project Overview

This project evaluates retrieval quality for the Retrieval-Augmented Generation
(RAG) corpus built from University of Peshawar documents. The focus of this
assignment is retrieval: a 20-question golden set is
used to compare a vector-only baseline with one hybrid-retrieval change.

The documents cover undergraduate admissions, fees, scholarships, examinations,
degree programmes, internship reporting, plagiarism policy, Eduroam, and
academic syllabi. Answerable golden questions identify the chunk IDs that
contain their answers. Questions that should be refused have no expected chunk
IDs.

## 2. Technology Stack

| Component | Technology |
| --- | --- |
| Language | Python 3.14+ |
| Package and environment management | uv |
| PDF extraction | pypdf |
| Chunk and golden-set storage | JSON |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Vector operations | NumPy |
| Keyword retrieval | rank-bm25 (BM25Okapi) |
| Hybrid ranking | Reciprocal Rank Fusion (RRF) |


## 3. Corpus and Chunking

The source PDFs are in [`docs/`](./docs/). [`chunks.py`](./chunks.py) extracts
text page by page and splits it into overlapping character chunks.

| Setting | Value |
| --- | ---: |
| Chunk size | 800 characters |
| Chunk overlap | 150 characters |
| Step size | 650 characters |

Each chunk record in [`chunks.json`](./chunks.json) has an `id`, `source`, and
`text`. IDs use the form `filename.pdf p<page>#<chunk-number>`, for example
`09_EDUROAM_access_guide.pdf p1#0`. The golden set uses these IDs as retrieval
targets.

To regenerate chunks from the PDFs:

```powershell
uv run python chunks.py
```

## 4. Retrieval Versions

Both versions search the same `chunks.json` corpus and use the same embedding
model.

### v0: Vector-only baseline

The v0 baseline embeds the question and chunks with
`sentence-transformers/all-MiniLM-L6-v2`. Embeddings are normalized, so a dot
product ranks chunks by cosine similarity. 

### v1: Hybrid retrieval

The single retrieval change in v1 is the addition of BM25 keyword retrieval.
It combines the vector ranking and BM25 ranking with Reciprocal Rank Fusion,
using `RRF k = 60`, then returns the top `k` chunks.

The two implementations are in [`retrievers.py`](./retrievers.py). The
evaluator runs both versions with the same questions and the same `k`.

## 5. Golden Set and Metric

[`golden.json`](./golden.json) contains 20 questions with these type counts:

| Question type | Count |
| --- | ---: |
| Direct | 6 |
| Paraphrase | 5 |
| Exact term | 3 |
| Multi part | 3 |
| Must refuse | 3 |

Each record includes:

- `question`: the question sent to the retriever
- `answer`: the expected answer
- `chunk_ids`: supporting chunks; an empty list for must-refuse questions
- `type`: question category
- `origin`: `from_documents` or `own_words`

Recall@5 is calculated over answerable questions only:

> Recall@5 = answerable questions with at least one expected chunk in the top 5 / total answerable questions

The three must-refuse questions have no relevant chunks, so they are excluded
from recall. 

## 6. Results (Report)

Both runs used the same 20-question golden set and `k = 5`. The denominator is
17 because the three must-refuse questions have no expected chunks.

| Run | Retriever | Recall@5 | Direct | Paraphrase | Exact term | Multi part |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| v0 | Assignment 5 vector-only baseline | 15/17 (88.2%) | 5/6 | 5/5 | 2/3 | 3/3 |
| v1 | Hybrid BM25 + vector (RRF) | 16/17 (94.1%) | 6/6 | 5/5 | 2/3 | 3/3 |

Hybrid retrieval gained one answerable question, an improvement of 5.9
percentage points. v1 retrieved the expected English & Applied Linguistics fee
chunk that v0 missed. Both versions missed the exact-term question asking for
the `GM-324` code for Fundamentals of GIS. 

The run records are also in [`report.csv`](./report.csv).

## 7. Setup and Running the Evaluation

### Prerequisites

- Python 3.14 or later
- [uv](https://docs.astral.sh/uv/)


### Install dependencies

```powershell
git clone https://github.com/Iqrajan2024/a6-RAG-V1.git
cd a6-RAG-V1
uv sync
```

### Run the required evaluation

With the checked-in `chunks.json` and `golden.json`:

```powershell
uv run eval.py -golden golden.json
```

The command reports recall@5 for v0 and v1, per-type results, and any missed
expected chunk IDs. To choose a different cutoff, use `--k`, for example:

```powershell
uv run eval.py -golden golden.json --k 5
```

Use `--strict` only when requiring every expected chunk for a question:

```powershell
uv run eval.py -golden golden.json --k 5 --strict
```

## 8. Project Structure

```text
a6-RAG-V1/
├── docs/                 # 11 University of Peshawar source PDFs
├── chunks.py             # PDF extraction and chunk generation
├── chunks.json           # Chunk IDs, source names, and text
├── retrievers.py         # v0 vector and v1 hybrid retrieval
├── golden.json           # 20 questions, answers, types, and chunk IDs
├── eval.py               # Recall@k evaluator for both versions
├── report.csv            # Recorded retrieval runs
├── log_run.py            # Append a run to report.csv
├── pyproject.toml        # Project metadata and dependencies
├── uv.lock               # Locked dependency versions
├── python-version        # Project python version
└── README.md
```