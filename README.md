# Fin-RAG
### Layout-Aware Financial Document Intelligence & Hybrid RAG Engine

A retrieval-augmented generation (RAG) system designed for financial documents, with a focus on SEC 10-K filings. Combines layout-aware PDF parsing, hybrid retrieval, cross-encoder reranking, and citation-grounded generation to improve the accuracy of financial question answering.

<p align="center">
  <img src="[https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)" />
  <img src="[https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)" />
  <img src="[https://img.shields.io/badge/LangGraph-Workflow-blue](https://img.shields.io/badge/LangGraph-Workflow-blue)" />
  <img src="[https://img.shields.io/badge/Qdrant-Vector%20Database-DC244C?logo=qdrant&logoColor=white](https://img.shields.io/badge/Qdrant-Vector%20Database-DC244C?logo=qdrant&logoColor=white)" />
  <img src="[https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)" />
</p>

---

## Overview

Financial filings contain dense tables, numerical relationships, and structured disclosures that conventional text-based RAG pipelines often fail to retrieve accurately.

Fin-RAG addresses these challenges through:

- **Layout-aware ingestion:** Preserves financial tables and document structure during PDF extraction.
- **Hybrid retrieval:** Combines semantic dense retrieval with lexical BM25 search.
- **Reciprocal Rank Fusion:** Merges complementary retrieval results.
- **Cross-encoder reranking:** Improves the relevance of retrieved financial context.
- **Citation-grounded generation:** Enforces source-page citations and refuses unsupported answers.
- **Retrieval evaluation:** Quantifies improvements through Recall@5, MRR, and nDCG@5.

## Architecture

```mermaid
flowchart TD
    A[SEC 10-K PDF] --> B[Docling Ingestion]
    B --> C[Layout-Aware Markdown Chunks]
    C --> D[Dense + Sparse Indexing]
    D --> E[(Qdrant)]

    F[User Query] --> G[Query Decomposition]
    G --> H[Hybrid Retrieval]
    E --> H
    H --> I[Reciprocal Rank Fusion]
    I --> J[Cross-Encoder Reranking]
    J --> K[Context Verification]
    K --> L[Grounded Answer + Citations]
    L --> M[FastAPI SSE Response]

    G -.-> N[Langfuse Tracing]
    H -.-> N
    K -.-> N
    M -.-> N
```

### Pipeline Components

| Component | Implementation | Responsibility |
|---|---|---|
| Document ingestion | Docling | Layout-aware PDF parsing and table preservation |
| Dense retrieval | FastEmbed, BGE-small-en-v1.5 | Semantic similarity search |
| Sparse retrieval | BM25 | Keyword and numerical term matching |
| Vector database | Qdrant | Dense and sparse vector indexing |
| Rank fusion | RRF | Combines dense and sparse rankings |
| Reranking | MS-MARCO MiniLM-L-6-v2 | Fine-grained relevance scoring |
| Agent orchestration | LangGraph | Multi-stage retrieval and verification |
| API | FastAPI | Streaming question-answering endpoint |
| Observability | Langfuse | Tracing and evaluation monitoring |

## Retrieval & Generation Workflow

The system uses a three-node LangGraph workflow:

**1. Decompose**

Breaks complex financial questions into focused retrieval queries to improve coverage of relevant disclosures.

**2. Retrieve**

Performs dense and BM25 retrieval against Qdrant, fuses rankings using Reciprocal Rank Fusion, and reranks the resulting candidates using a cross-encoder.

**3. Verify**

Checks retrieved context before generation, enforces `[source p.X]` citations, and explicitly refuses to answer when sufficient supporting evidence is unavailable.

Responses are streamed through FastAPI using Server-Sent Events (SSE), with execution traces captured in Langfuse.

## Retrieval Evaluation

Evaluated on an Apple FY2025 Form 10-K dataset slice.

| Dataset Metric | Value |
|---|---:|
| Document chunks | 53 |
| Extracted financial tables | 15 |
| Evaluation queries | 8 |
| Retrieval depth | Top 5 |

### Ablation Study

Comparison of three retrieval configurations:

| Retrieval Strategy | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|
| Naive Dense Retrieval | 0.625 | 0.331 | 0.401 |
| Hybrid (Dense + BM25 + RRF) | 1.000 | 0.677 | 0.758 |
| Hybrid + Cross-Encoder Reranking | **1.000** | **0.938** | **0.954** |

### Key Improvements

- **60% improvement in Recall@5:** Hybrid retrieval recovered all relevant documents compared to 62.5% with dense-only retrieval.
- **104.5% improvement in MRR:** Rank fusion substantially improved the position of relevant results.
- **38.6% improvement in MRR after reranking:** Cross-encoder scoring further improved retrieval ordering.
- **2.8× MRR:** Final reranked retrieval performance compared to the naive dense baseline.
- **2.4× nDCG@5:** Better ranking quality compared to the naive baseline.

The results demonstrate the complementary value of lexical retrieval, semantic search, and neural reranking on the evaluated dataset.

> **Evaluation scope:** Results are based on 8 retrieval queries over a single company's FY2025 10-K slice. They represent an initial controlled evaluation, not a generalization claim across all financial filings.

## Tech Stack

| Layer | Technologies |
|---|---|
| Language | Python |
| Document Processing | Docling |
| Embeddings | FastEmbed, BGE-small-en-v1.5 |
| Sparse Search | BM25 |
| Vector Database | Qdrant |
| Retrieval Optimization | RRF, Cross-Encoder |
| Reranking Model | MS-MARCO MiniLM-L-6-v2 |
| Agent Framework | LangGraph |
| API & Streaming | FastAPI, SSE |
| Observability | Langfuse |
| Infrastructure | Docker, Docker Compose |
| LLM | Groq API |

## Project Structure

```text
fin-rag/
│
├── data/
│   └── eval_set.json      # Evaluation queries (source PDFs are gitignored)
├── ingest.py              # PDF parsing and chunk generation
├── retriever.py           # Vector indexing and retrieval pipeline
├── agent.py               # LangGraph orchestration
├── api.py                 # FastAPI endpoints and SSE streaming
├── eval.py                # Retrieval ablation and faithfulness evaluation
├── requirements.txt       # Python dependencies
├── Dockerfile             # API container image
├── docker-compose.yml     # Qdrant + API orchestration
├── .env.example           # Environment variable template
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.11+
- Docker and Docker Compose
- Groq API key
- SEC 10-K PDF document

### 1. Clone the Repository

```bash
git clone https://github.com/saanvii024/fin-rag.git
cd fin-rag
```

### 2. Configure Environment

```bash
cp .env.example .env
```

Add your API credentials and configuration:

```env
GROQ_API_KEY=your_groq_api_key
```

### 3. Start Qdrant

```bash
docker compose up -d qdrant
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Ingest Financial Documents

Place an SEC 10-K PDF inside the `data/` directory (e.g., `data/aapl_10k.pdf`).

```bash
python ingest.py
```

The ingestion pipeline extracts document content while preserving financial tables and page-level provenance.

### 6. Build the Retrieval Index

```bash
python retriever.py
```

This generates dense and sparse embeddings and indexes the document chunks in Qdrant.

### 7. Start the API

```bash
uvicorn api:app --reload
```

Alternatively, launch the full Docker Compose stack (Qdrant + FastAPI):

```bash
docker compose up --build
```

## API Usage

The `/query` endpoint accepts financial questions and streams the generated response using Server-Sent Events.

### Example Request

```bash
curl -N -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What was Apple gross margin in 2025 and 2024?"
  }'
```

### Example Questions

- What was Apple's gross margin in FY2025 compared to FY2024?
- How much did Apple spend on research and development?
- How did operating expenses change year over year?
- What does the filing say about services gross margin percentage?

## Evaluation

Run the retrieval evaluation pipeline:

```bash
python eval.py
```

The evaluation compares:

1. Naive dense retrieval.
2. Hybrid dense + BM25 retrieval with RRF.
3. Hybrid retrieval with cross-encoder reranking.

Metrics include:

- **Recall@5:** Fraction of relevant documents retrieved within the top five results.
- **MRR:** Mean Reciprocal Rank of the first relevant result.
- **nDCG@5:** Ranking quality with relevance-sensitive position weighting.

LLM-as-a-judge faithfulness evaluations are also logged to Langfuse using `qwen/qwen3.8-27b`.

## Observability

Langfuse provides visibility into the retrieval and generation pipeline, including execution traces and evaluation signals.

The evaluation workflow additionally logs LLM-as-a-judge faithfulness scores to support qualitative assessment of generated answers.

## Future Improvements

- Expand evaluation across multiple companies and fiscal years.
- Introduce financial-domain embedding models.
- Improve numerical reasoning over complex financial tables.
- Add multi-document comparative financial analysis.
- Evaluate faithfulness and citation precision across larger query sets.
- Introduce adaptive retrieval and query-routing strategies.

---

## Author

**Saanvi Deshmukh** · [GitHub](https://github.com/saanvii024) · [Repository](https://github.com/saanvii024/fin-rag)
