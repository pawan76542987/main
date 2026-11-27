import os
import json
import re
import time
from statistics import mean
from google import genai
from dotenv import load_dotenv

load_dotenv()

from rag.document_processor import DocumentProcessor
from rag.embeddings import GeminiEmbeddingService
from rag.vector_store import VectorStore
from tutor.engine import AITutorEngine

# ----------------------------------------
# 1. GEMINI EVALUATOR SETUP
# ----------------------------------------

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


# ----------------------------------------
# 2. RETRIEVAL METRICS
# ----------------------------------------

def hit_rate_at_k(retrieved_ids, relevant_ids, k=5):
    """
    Checks whether at least one relevant document
    appears in the top K retrieved documents.
    """
    top_k = retrieved_ids[:k]

    return int(any(doc_id in relevant_ids for doc_id in top_k))


def reciprocal_rank(retrieved_ids, relevant_ids):
    """
    Finds the rank of the first relevant document.
    """
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1 / rank

    return 0.0


# ----------------------------------------
# 3. REFUSAL DETECTION
# ----------------------------------------

def detect_refusal(answer):
    """
    Basic refusal detection.
    For production, use manual labels or an LLM judge.
    """
    refusal_phrases = [
        "i cannot answer",
        "i can't answer",
        "i don't know",
        "not available in the document",
        "not mentioned in the document",
        "i cannot help with that",
        "i'm unable to answer"
    ]

    answer = answer.lower()

    return any(phrase in answer for phrase in refusal_phrases)


# ----------------------------------------
# 4. GROUNDEDNESS AND CORRECTNESS
# ----------------------------------------

def llm_judge(question, context, answer, reference_answer=None):
    """
    Uses Gemini to evaluate:
    1. Groundedness: Is the answer supported by context?
    2. Correctness: Is the answer factually correct?

    Scores are between 0 and 1.
    """

    prompt = f"""
You are an evaluator for a RAG chatbot.

Evaluate the following response.

QUESTION:
{question}

RETRIEVED DOCUMENT CONTEXT:
{context}

REFERENCE ANSWER:
{reference_answer if reference_answer else "Not provided"}

CHATBOT ANSWER:
{answer}

Evaluate these two metrics:

1. Groundedness:
Are the claims in the chatbot answer supported by
the retrieved document context?

2. Correctness:
Is the chatbot answer factually correct compared
with the reference answer and reliable knowledge?

If no reference answer is provided, return null
for correctness rather than guessing.

Return ONLY valid JSON in this format:

{{
    "groundedness": 0.0,
    "correctness": null,
    "reason": "Short explanation"
}}

Use scores between 0 and 1.
"""

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    # Extract JSON from the model response
    result = response.text.strip()
    result = re.sub(r"^```json\s*|^```\s*|\s*```$", "", result)

    return json.loads(result)


# ----------------------------------------
# 5. COMPLETE EVALUATION FOR ONE QUESTION
# ----------------------------------------

def evaluate_question(
    question,
    retrieved_docs,
    answer,
    relevant_doc_ids,
    reference_answer=None,
    k=5,
    cost=0.0,
    delay=0.0,
    was_refused=None
):

    # Extract retrieved document IDs and text
    retrieved_ids = [doc["id"] for doc in retrieved_docs]

    context = "\n".join(
        doc["text"] for doc in retrieved_docs
    )

    # Retrieval metrics
    hit = hit_rate_at_k(
        retrieved_ids, relevant_doc_ids, k
    )

    mrr = reciprocal_rank(
        retrieved_ids, relevant_doc_ids
    )

    # Refusal metric
    refusal = (
        detect_refusal(answer)
        if was_refused is None
        else was_refused
    )

    # LLM evaluation
    judged = llm_judge(
        question,
        context,
        answer,
        reference_answer
    )

    return {
        "question": question,
        "hit_rate_at_k": hit,
        "mrr": mrr,
        "groundedness": judged["groundedness"],
        "correctness": judged["correctness"],
        "refusal": int(refusal),
        "cost": cost,
        "delay_seconds": delay,
        "judge_reason": judged.get("reason", "")
    }


# ----------------------------------------
# 6. EVALUATE MULTIPLE QUESTIONS
# ----------------------------------------

def calculate_summary(results):

    def average_metric(key):
        values = [
            r[key] for r in results
            if r[key] is not None
        ]
        return mean(values) if values else None

    total = len(results)

    return {
        "Hit Rate at K": average_metric("hit_rate_at_k"),
        "MRR": average_metric("mrr"),
        "Groundedness": average_metric("groundedness"),
        "Correctness": average_metric("correctness"),
        "Refusal Rate": average_metric("refusal"),
        "Average Cost": average_metric("cost"),
        "Average Delay (seconds)": average_metric("delay_seconds"),
        "Total Questions": total
    }


# ----------------------------------------
# 7. DISPLAY RESULTS
# ----------------------------------------

def display_results(results):

    print("\n========== RAG EVALUATION ==========\n")

    for i, result in enumerate(results, start=1):
        print(f"\nQuestion {i}: {result['question']}")
        for key, value in result.items():
            if key != "question":
                print(f"{key}: {value}")

    summary = calculate_summary(results)

    print("\n========== FINAL SUMMARY ==========\n")

    for metric, score in summary.items():
        print(f"{metric}: {score}")


# ----------------------------------------
# 8. EXECUTION ON AI TUTOR RAG PIPELINE
# ----------------------------------------

if __name__ == "__main__":
    # Ingest course notes
    sample_path = "sample_materials/computer_science_fundamentals.md"
    with open(sample_path, "rb") as f:
        doc_bytes = f.read()

    processor = DocumentProcessor(chunk_size=700, chunk_overlap=100)
    chunks = processor.process_file(doc_bytes, "cs_notes.md")

    emb = GeminiEmbeddingService()
    vstore = VectorStore(storage_dir=".eval_store", embedding_service=emb)
    vstore.clear()
    vstore.add_chunks(chunks)

    engine = AITutorEngine(vector_store=vstore, model_name=MODEL)

    test_questions = [
        {
            "question": "What is the worst-case time complexity of searching in an unbalanced Binary Search Tree and why?",
            "relevant_doc_ids": ["doc_cs_notes_md_c9", "doc_cs_notes_md_c10"],
            "reference_answer": "In the worst-case, if elements are inserted in sorted order, the BST degenerates into a singly linked list with height N, leading to O(N) search time."
        },
        {
            "question": "How does separate chaining resolve collisions in a Hash Table?",
            "relevant_doc_ids": ["doc_cs_notes_md_c5", "doc_cs_notes_md_c6", "doc_cs_notes_md_c7"],
            "reference_answer": "In separate chaining, each bucket points to a linked list. When multiple keys hash to the same bucket index, the new element is appended to that bucket's list."
        },
        {
            "question": "What is the recurrence relation for the 0/1 Knapsack problem in Dynamic Programming?",
            "relevant_doc_ids": ["doc_cs_notes_md_c12", "doc_cs_notes_md_c14", "doc_cs_notes_md_c15"],
            "reference_answer": "DP[i][w] = max(DP[i-1][w], DP[i-1][w - w_i] + v_i), representing the maximum value using a subset of the first i items with weight at most w."
        },
        {
            "question": "What data structure is used in Breadth-First Search (BFS) and what is its main application?",
            "relevant_doc_ids": ["doc_cs_notes_md_c16", "doc_cs_notes_md_c17"],
            "reference_answer": "BFS uses a FIFO Queue to explore vertices level-by-level, and its main application is finding the shortest path in an unweighted graph."
        },
        {
            "question": "What edge weights does Dijkstra's algorithm require and what data structure does it use?",
            "relevant_doc_ids": ["doc_cs_notes_md_c16", "doc_cs_notes_md_c19"],
            "reference_answer": "Dijkstra's algorithm requires non-negative edge weights and uses a Min-Priority Queue (Min-Heap) to greedily select unvisited nodes."
        }
    ]

    results = []
    print("Running evaluation across benchmark questions...")

    for item in test_questions:
        q = item["question"]
        t0 = time.time()

        # Run direct explainer mode for test evaluation
        reply, retrieved = engine.tutor_chat(user_message=q, chat_history=[], mode="explainer", top_k=5)
        delay = time.time() - t0

        retrieved_docs_formatted = [
            {"id": chunk.chunk_id, "text": chunk.text}
            for chunk, score in retrieved
        ]

        res = evaluate_question(
            question=q,
            retrieved_docs=retrieved_docs_formatted,
            answer=reply,
            relevant_doc_ids=item["relevant_doc_ids"],
            reference_answer=item["reference_answer"],
            k=5,
            cost=0.0001,
            delay=round(delay, 2)
        )
        results.append(res)

    display_results(results)

    hit_answers = [r["hit_rate_at_k"] for r in results]
    print(f"\nHit@5 in 0/1 Form: {hit_answers}")

    vstore.clear()
