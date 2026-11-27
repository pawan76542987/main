"""Automated test suite verifying the RAG pipeline and tutor logic."""

import sys
from rag.document_processor import DocumentProcessor
from rag.embeddings import GeminiEmbeddingService
from rag.vector_store import VectorStore
from tutor.engine import AITutorEngine


def test_rag_pipeline():
    print("=== Step 1: Testing Document Processor ===")
    sample_text = b"""# Binary Search Trees
A Binary Search Tree (BST) is a node-based binary tree data structure which has the following properties:
- The left subtree of a node contains only nodes with keys lesser than the node's key.
- The right subtree of a node contains only nodes with keys greater than the node's key.
- The left and right subtree each must also be a binary search tree.

## Time Complexity
The time complexity of search, insert, and delete operations is O(h) where h is height of the tree.
In worst case, tree degenerates to linked list and height becomes N, so complexity is O(N).
"""
    processor = DocumentProcessor(chunk_size=300, chunk_overlap=50)
    chunks = processor.process_file(sample_text, "test_bst.md")
    print(f"-> Generated {len(chunks)} chunks.")
    assert len(chunks) >= 2, f"Expected at least 2 chunks, got {len(chunks)}"

    print("=== Step 2: Testing Embeddings & Vector Store ===")
    emb_service = GeminiEmbeddingService()
    vstore = VectorStore(storage_dir=".test_vector_store", embedding_service=emb_service)
    vstore.clear()
    vstore.add_chunks(chunks)
    stats = vstore.get_document_stats()
    print(f"-> Store stats: {stats['total_documents']} doc(s), {stats['total_chunks']} chunk(s).")
    assert stats["total_chunks"] == len(chunks)

    print("=== Step 3: Testing Similarity Search ===")
    results = vstore.search("worst case time complexity binary search tree", top_k=2)
    print(f"-> Retrieved {len(results)} chunks.")
    assert len(results) > 0, "Expected at least 1 retrieved chunk"
    best_chunk, score = results[0]
    print(f"-> Top chunk score: {score:.3f}")
    print(f"-> Content snippet: {best_chunk.text[:100]}...")
    assert "complexity" in best_chunk.text.lower() or "bst" in best_chunk.text.lower()

    print("=== Step 4: Testing AI Tutor Engine (Offline / Mock Mode) ===")
    engine = AITutorEngine(vector_store=vstore)
    reply, sources = engine.tutor_chat(
        user_message="Why does a BST become slow in the worst case?",
        chat_history=[],
        mode="socratic"
    )
    print(f"-> Tutor response preview:\n{reply[:200]}...")
    print(f"-> Retrieved sources count: {len(sources)}")
    assert len(sources) > 0

    print("=== Step 5: Testing Quiz Generator ===")
    quiz = engine.generate_quiz(topic="Binary Search Tree", num_questions=2)
    print(f"-> Generated {len(quiz)} questions.")
    assert len(quiz) >= 1
    assert "question" in quiz[0] and "options" in quiz[0] and "correct_index" in quiz[0]

    # Clean up test store
    vstore.clear()
    print("\n✅ All tests passed successfully!")


if __name__ == "__main__":
    test_rag_pipeline()
