"""RAG Retrieval Evaluation Script - Hit@5 Metric Benchmark."""

import os
import json
from dotenv import load_dotenv

load_dotenv()

from rag.document_processor import DocumentProcessor
from rag.embeddings import GeminiEmbeddingService
from rag.vector_store import VectorStore

# Define 5 benchmark evaluation queries with ground truth target keywords
EVAL_DATASET = [
    {
        "id": "Q1",
        "query": "What is the worst-case time complexity of searching in an unbalanced Binary Search Tree?",
        "ground_truth_keywords": ["unbalanced", "binary search tree", "o(n)", "linked list"]
    },
    {
        "id": "Q2",
        "query": "How does separate chaining resolve collisions in a Hash Table?",
        "ground_truth_keywords": ["chaining", "collision", "linked list", "bucket", "hash"]
    },
    {
        "id": "Q3",
        "query": "What is the recurrence relation for the 0/1 Knapsack problem in Dynamic Programming?",
        "ground_truth_keywords": ["knapsack", "dp[i][w]", "weights", "values", "capacity"]
    },
    {
        "id": "Q4",
        "query": "What data structure is used in Breadth-First Search BFS for graph traversal?",
        "ground_truth_keywords": ["breadth-first", "bfs", "queue", "fifo"]
    },
    {
        "id": "Q5",
        "query": "What are the requirements and data structure used in Dijkstra shortest path algorithm?",
        "ground_truth_keywords": ["dijkstra", "priority queue", "min-heap", "non-negative", "shortest path"]
    }
]


def run_hit_at_5_evaluation():
    # 1. Ingest sample material
    sample_path = "sample_materials/computer_science_fundamentals.md"
    with open(sample_path, "rb") as f:
        doc_bytes = f.read()

    processor = DocumentProcessor(chunk_size=700, chunk_overlap=100)
    chunks = processor.process_file(doc_bytes, "computer_science_fundamentals.md")

    # 2. Setup VectorStore with Gemini embeddings
    emb = GeminiEmbeddingService()
    vstore = VectorStore(storage_dir=".eval_vector_store", embedding_service=emb)
    vstore.clear()
    vstore.add_chunks(chunks)

    # 3. Evaluate Hit@5
    results_0_1 = []
    details = []

    for item in EVAL_DATASET:
        retrieved = vstore.search(item["query"], top_k=5)
        
        # Check if any chunk in top-5 hits the ground truth keywords
        hit = 0
        hit_chunk_snippet = ""
        for rank, (chunk, score) in enumerate(retrieved, start=1):
            text_lower = chunk.text.lower()
            matched = any(kw in text_lower for kw in item["ground_truth_keywords"])
            if matched:
                hit = 1
                hit_chunk_snippet = f"Rank #{rank} (Score: {score:.2f}) -> {chunk.text[:90]}..."
                break

        results_0_1.append(hit)
        details.append({
            "id": item["id"],
            "query": item["query"],
            "hit_at_5": hit,
            "matched_snippet": hit_chunk_snippet
        })

    # Clean up test store
    vstore.clear()

    return results_0_1, details


if __name__ == "__main__":
    scores, details = run_hit_at_5_evaluation()
    print("\n================ EVALUATION REPORT ================")
    print(f"Hit@5 Results (0/1 Form): {scores}")
    print(f"Overall Hit@5 Accuracy: {sum(scores)}/{len(scores)} ({sum(scores)/len(scores)*100:.1f}%)")
    print("===================================================\n")
    for d in details:
        status = "✅ HIT (1)" if d["hit_at_5"] == 1 else "❌ MISS (0)"
        print(f"[{d['id']}] {status}")
        print(f"Query: {d['query']}")
        print(f"Match: {d['matched_snippet']}\n")
