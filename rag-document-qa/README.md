# RAG Document Q&A

Extends the A4 conversation agent with a full RAG pipeline using ChromaDB as vector store.

## Architecture
## Key Design Decisions

**Why RAG over naive PDF stuffing (A4 approach)?**
- Context window limits: large documents exceed GPT's token limit
- Relevance: only semantically similar chunks are sent, reducing noise
- Cost: fewer tokens per query

**Chunking strategy**: 500-token chunks with 50-token overlap using tiktoken's `cl100k_base` encoder. Overlap prevents information loss at chunk boundaries.

**Embedding model**: `text-embedding-3-small` — cheaper than ada-002, similar retrieval performance.

**Vector similarity**: cosine distance via ChromaDB's HNSW index.

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="your-key"
```

## Usage

```python
from rag import RAGAgent

agent = RAGAgent(model="gpt-4o-mini")
agent.ingest_pdf("paper.pdf")
answer = agent.ask("What are the main contributions?")
print(answer)
```

## Run Demo

```bash
# Chunking demo only (no API key needed)
python main.py

# Full pipeline with your PDF
python main.py path/to/document.pdf
```
