"""
RAG (Retrieval-Augmented Generation) Pipeline
Built on top of A4's conversation agent, upgrading from naive PDF stuffing
to semantic search with ChromaDB vector store.

Architecture:
  PDF → chunking → embedding (OpenAI) → ChromaDB
  Query → embedding → semantic search → top-k chunks → GPT answer
"""

import os
import json
from typing import List, Dict, Optional, Tuple
from pypdf import PdfReader
from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions
import tiktoken


# ─────────────────────────────────────────────
# 1. Document Processing
# ─────────────────────────────────────────────

def load_pdf(filepath: str) -> str:
    """Extract full text from a PDF file."""
    reader = PdfReader(filepath)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[Dict]:
    """
    Split text into overlapping chunks for embedding.

    Why overlap? So that a sentence split across a chunk boundary
    can still be retrieved by either chunk.

    Args:
        text: Full document text
        chunk_size: Target tokens per chunk
        overlap: Number of tokens to overlap between consecutive chunks

    Returns:
        List of dicts with 'text', 'chunk_id', and 'char_start'
    """
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)

    chunks = []
    start = 0
    chunk_id = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text_str = enc.decode(chunk_tokens)

        chunks.append({
            "chunk_id": str(chunk_id),
            "text": chunk_text_str,
            "token_count": len(chunk_tokens),
            "char_start": start
        })

        chunk_id += 1
        # Move forward by chunk_size - overlap for sliding window
        start += chunk_size - overlap

    return chunks


# ─────────────────────────────────────────────
# 2. Vector Store
# ─────────────────────────────────────────────

class VectorStore:
    """
    Wraps ChromaDB for document storage and semantic retrieval.

    ChromaDB stores:
      - document text
      - embeddings (vectors)
      - metadata (chunk_id, source filename, token count)

    We use OpenAI's text-embedding-3-small model to create embeddings.
    This is cheaper and faster than text-embedding-ada-002 while
    performing similarly on retrieval tasks.
    """

    def __init__(self, collection_name: str = "documents", persist_dir: str = "./chroma_db"):
        self.client_openai = OpenAI()
        self.embedding_model = "text-embedding-3-small"

        # ChromaDB persistent client — data survives between sessions
        self.chroma_client = chromadb.PersistentClient(path=persist_dir)

        # Use OpenAI embeddings via ChromaDB's built-in function
        self.ef = embedding_functions.OpenAIEmbeddingFunction(
            api_key=os.environ.get("OPENAI_API_KEY"),
            model_name=self.embedding_model
        )

        # Get or create collection
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"}  # cosine similarity for text
        )

    def add_documents(self, chunks: List[Dict], source: str = "unknown"):
        """
        Embed and store document chunks in ChromaDB.

        Args:
            chunks: List of chunk dicts from chunk_text()
            source: Filename or identifier for the source document
        """
        # Prefix IDs with source to avoid collisions across documents
        ids = [f"{source}_{chunk['chunk_id']}" for chunk in chunks]
        texts = [chunk["text"] for chunk in chunks]
        metadatas = [
            {
                "source": source,
                "chunk_id": chunk["chunk_id"],
                "token_count": chunk["token_count"]
            }
            for chunk in chunks
        ]

        # ChromaDB handles embedding automatically via our embedding_function
        self.collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas
        )
        print(f"Added {len(chunks)} chunks from '{source}' to vector store.")

    def query(self, question: str, n_results: int = 5) -> List[Dict]:
        """
        Find the most semantically similar chunks to a question.

        ChromaDB embeds the question and computes cosine similarity
        against all stored chunk embeddings, returning the top n_results.

        Args:
            question: User's natural language question
            n_results: Number of chunks to retrieve

        Returns:
            List of dicts with 'text', 'source', 'distance'
        """
        results = self.collection.query(
            query_texts=[question],
            n_results=min(n_results, self.collection.count())
        )

        retrieved = []
        for i in range(len(results["documents"][0])):
            retrieved.append({
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "chunk_id": results["metadatas"][0][i]["chunk_id"],
                "distance": results["distances"][0][i]
            })

        return retrieved

    def count(self) -> int:
        return self.collection.count()

    def clear(self):
        """Delete all documents from the collection."""
        self.chroma_client.delete_collection(self.collection.name)
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection.name,
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"}
        )
        print("Vector store cleared.")


# ─────────────────────────────────────────────
# 3. RAG Agent
# ─────────────────────────────────────────────

class RAGAgent:
    """
    Extends A4's conversation agent with RAG capabilities.

    Key difference from A4:
      A4: entire PDF → context window → GPT
      RAG: question → semantic search → top-k relevant chunks → GPT

    This matters because:
      1. Context window limits (can't stuff large docs)
      2. Relevance: only send what's needed, reducing noise
      3. Cost: fewer tokens per query
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        self.client = OpenAI()
        self.model = model
        self.vector_store = VectorStore()
        self.conversation_history: List[Dict] = []

    def ingest_pdf(self, filepath: str, chunk_size: int = 500, overlap: int = 50):
        """
        Full ingestion pipeline: PDF → chunks → embeddings → ChromaDB.

        Args:
            filepath: Path to PDF file
            chunk_size: Tokens per chunk
            overlap: Overlapping tokens between chunks
        """
        source = os.path.basename(filepath)
        print(f"\n--- Ingesting: {source} ---")

        # Step 1: Extract text
        text = load_pdf(filepath)
        print(f"Extracted {len(text)} characters from PDF.")

        # Step 2: Chunk
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        print(f"Split into {len(chunks)} chunks (size={chunk_size}, overlap={overlap}).")

        # Step 3: Embed and store
        self.vector_store.add_documents(chunks, source=source)
        print(f"Vector store now contains {self.vector_store.count()} chunks total.")

    def ask(self, question: str, n_chunks: int = 5, show_sources: bool = False) -> str:
        """
        RAG query pipeline:
          1. Embed question
          2. Retrieve top-k relevant chunks from ChromaDB
          3. Build prompt with retrieved context
          4. Send to GPT with conversation history

        Args:
            question: User question
            n_chunks: Number of chunks to retrieve
            show_sources: Whether to print retrieved chunk info

        Returns:
            GPT's answer string
        """
        # Step 1 + 2: Semantic retrieval
        retrieved_chunks = self.vector_store.query(question, n_results=n_chunks)

        if show_sources:
            print(f"\n[Retrieved {len(retrieved_chunks)} chunks]")
            for i, chunk in enumerate(retrieved_chunks):
                print(f"  [{i+1}] source={chunk['source']} "
                      f"chunk={chunk['chunk_id']} "
                      f"distance={chunk['distance']:.4f}")

        # Step 3: Build context from retrieved chunks
        context = "\n\n---\n\n".join([chunk["text"] for chunk in retrieved_chunks])

        # Step 4: Build prompt
        system_prompt = (
            "You are a helpful assistant that answers questions based on the provided context. "
            "If the answer is not in the context, say so clearly. "
            "Cite which part of the context supports your answer."
        )

        rag_prompt = f"""Context (retrieved from document):
{context}

Question: {question}

Answer based on the context above:"""

        # Step 5: Add to conversation history and call GPT
        self.conversation_history.append({"role": "user", "content": rag_prompt})

        messages = [{"role": "system", "content": system_prompt}] + self.conversation_history

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2  # low temperature for factual retrieval
        )

        answer = response.choices[0].message.content

        # Save to history (store clean question, not the full RAG prompt)
        self.conversation_history[-1] = {"role": "user", "content": question}
        self.conversation_history.append({"role": "assistant", "content": answer})

        return answer

    def clear_history(self):
        """Reset conversation history while keeping the vector store."""
        self.conversation_history = []
        print("Conversation history cleared.")

    def save_session(self, filepath: str):
        """Export conversation history to JSON (mirrors A4's export_memory)."""
        with open(filepath, "w") as f:
            json.dump(self.conversation_history, f, indent=2)
        print(f"Session saved to {filepath}")

    def load_session(self, filepath: str):
        """Load conversation history from JSON."""
        with open(filepath, "r") as f:
            self.conversation_history = json.load(f)
        print(f"Session loaded from {filepath} ({len(self.conversation_history)} messages)")
