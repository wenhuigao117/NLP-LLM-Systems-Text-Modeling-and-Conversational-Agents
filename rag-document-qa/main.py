"""
RAG Pipeline Demo
Demonstrates the difference between naive (A4-style) and RAG-based QA.
"""

import os
import sys
from rag import RAGAgent, load_pdf, chunk_text

def demo_chunking():
    """Show how text gets split into chunks."""
    print("\n" + "="*60)
    print("DEMO 1: Document Chunking")
    print("="*60)

    sample_text = """
    Retrieval-Augmented Generation (RAG) combines the strengths of 
    retrieval-based and generative AI systems. Instead of relying solely 
    on parametric knowledge stored in model weights, RAG systems retrieve 
    relevant documents at inference time and condition the generation on 
    that retrieved context.

    The key advantage of RAG is that it allows language models to access 
    up-to-date information without retraining. This is particularly useful 
    for enterprise applications where knowledge bases are frequently updated.

    ChromaDB is an open-source vector database designed for AI applications.
    It stores embeddings alongside metadata and supports efficient similarity 
    search using approximate nearest neighbor algorithms.
    """

    chunks = chunk_text(sample_text, chunk_size=80, overlap=10)
    print(f"Text split into {len(chunks)} chunks:")
    for chunk in chunks:
        print(f"\n  Chunk {chunk['chunk_id']} ({chunk['token_count']} tokens):")
        print(f"  {chunk['text'][:100]}...")


def demo_rag_pipeline(pdf_path: str):
    """Full RAG pipeline: ingest PDF, query, compare with naive approach."""
    print("\n" + "="*60)
    print("DEMO 2: RAG Pipeline")
    print("="*60)

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not set.")
        print("Set it with: export OPENAI_API_KEY='your-key-here'")
        return

    agent = RAGAgent(model="gpt-4o-mini")

    # --- Ingest ---
    print(f"\nIngesting: {pdf_path}")
    agent.ingest_pdf(pdf_path, chunk_size=500, overlap=50)

    # --- RAG Query ---
    questions = [
        "What is the main topic of this document?",
        "What are the key findings or conclusions?",
        "Are there any limitations mentioned?"
    ]

    print("\n--- RAG Answers (with semantic retrieval) ---")
    for q in questions:
        print(f"\nQ: {q}")
        answer = agent.ask(q, n_chunks=5, show_sources=True)
        print(f"A: {answer[:300]}...")

    # --- Compare: naive vs RAG ---
    print("\n" + "-"*60)
    print("WHY RAG IS BETTER THAN STUFFING THE WHOLE PDF:")
    full_text = load_pdf(pdf_path)
    print(f"  Full PDF: ~{len(full_text.split())} words")
    print(f"  RAG retrieves: ~5 chunks x 500 tokens = ~2,500 tokens")
    print(f"  Naive approach: entire document in context = much more expensive")
    print(f"  RAG also reduces noise: only relevant sections are sent to GPT")

    # --- Save session ---
    agent.save_session("rag_session.json")
    print("\nSession saved. You can reload it later with agent.load_session().")


def interactive_mode(pdf_path: str):
    """Interactive Q&A with a PDF."""
    print("\n" + "="*60)
    print("INTERACTIVE MODE — Type 'quit' to exit, 'clear' to reset history")
    print("="*60)

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not set.")
        return

    agent = RAGAgent(model="gpt-4o-mini")
    agent.ingest_pdf(pdf_path)

    print(f"\nDocument loaded. Ask questions about: {pdf_path}")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() == "quit":
            break
        elif question.lower() == "clear":
            agent.clear_history()
        elif question:
            answer = agent.ask(question, n_chunks=5)
            print(f"\nAssistant: {answer}")


if __name__ == "__main__":
    # Demo 1: Chunking (no API key needed)
    demo_chunking()

    # Demo 2 + Interactive: needs a PDF and API key
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
        if os.path.exists(pdf_path):
            demo_rag_pipeline(pdf_path)
            print("\n" + "="*60)
            run_interactive = input("Run interactive mode? [y/N]: ").strip().lower()
            if run_interactive == "y":
                interactive_mode(pdf_path)
        else:
            print(f"PDF not found: {pdf_path}")
    else:
        print("\nTo run full demo with a PDF:")
        print("  python main.py path/to/your.pdf")
        print("\nTo use in your own code:")
        print("  from rag import RAGAgent")
        print("  agent = RAGAgent()")
        print("  agent.ingest_pdf('doc.pdf')")
        print("  answer = agent.ask('What is this about?')")
