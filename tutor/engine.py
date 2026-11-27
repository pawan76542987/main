"""AI Tutor Engine coordinating RAG retrieval, Gemini generation, and pedagogical modes."""

import os
import json
import re
from typing import List, Dict, Any, Optional, Tuple, Iterator
from rag.vector_store import VectorStore
from rag.document_processor import DocumentChunk
from .prompts import (
    SOCRATIC_SYSTEM_PROMPT,
    DIRECT_EXPLAINER_PROMPT,
    HINT_SYSTEM_PROMPT,
    QUIZ_GENERATION_PROMPT,
    QUIZ_FEEDBACK_PROMPT
)


class AITutorEngine:
    """Core pedagogical engine powered by RAG and Google Gemini."""

    def __init__(
        self,
        vector_store: VectorStore,
        api_key: Optional[str] = None,
        model_name: str = "gemini-3.5-flash-lite"
    ):
        self.vector_store = vector_store
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.model_name = model_name
        self._client = None
        self._init_gemini()

    def set_api_key(self, api_key: str):
        """Update API key and propagate to vector store embedding service."""
        self.api_key = api_key.strip()
        self.vector_store.embedding_service.set_api_key(self.api_key)
        self._init_gemini()

    def set_model(self, model_name: str):
        """Change the active Gemini model."""
        self.model_name = model_name

    def _init_gemini(self):
        if not self.api_key:
            self._client = None
            return

        try:
            # Modern google-genai SDK
            from google import genai
            self._client = genai.Client(api_key=self.api_key)
            self._sdk_mode = "genai"
        except Exception:
            try:
                # Legacy google-generativeai SDK
                import google.generativeai as genai_legacy
                genai_legacy.configure(api_key=self.api_key)
                self._client = genai_legacy
                self._sdk_mode = "legacy"
            except Exception as e:
                print(f"[Warning] Failed to initialize Gemini model: {e}")
                self._client = None

    def tutor_chat(
        self,
        user_message: str,
        chat_history: List[Dict[str, str]],
        mode: str = "socratic",
        top_k: int = 4
    ) -> Tuple[str, List[Tuple[DocumentChunk, float]]]:
        """
        Conduct a pedagogical tutoring turn with RAG context retrieval.
        Returns: (tutor_reply_text, retrieved_chunks_with_scores)
        """
        # 1. Retrieve relevant course chunks
        retrieved_results = self.vector_store.search(user_message, top_k=top_k)

        # 2. Select system persona prompt
        if mode == "socratic":
            system_instruction = SOCRATIC_SYSTEM_PROMPT
        elif mode == "explainer":
            system_instruction = DIRECT_EXPLAINER_PROMPT
        elif mode == "hints":
            system_instruction = HINT_SYSTEM_PROMPT
        else:
            system_instruction = SOCRATIC_SYSTEM_PROMPT

        # 3. Format RAG Context
        context_text = self._format_context(retrieved_results)

        # 4. Construct prompt with context & conversation history
        full_prompt = self._build_chat_prompt(
            system_instruction=system_instruction,
            context_text=context_text,
            chat_history=chat_history,
            user_message=user_message
        )

        # 5. Call LLM (or mock response if no API key is provided)
        if not self._client or not self.api_key:
            mock_reply = self._generate_mock_reply(user_message, retrieved_results, mode)
            return mock_reply, retrieved_results

        reply_text = self._call_llm(full_prompt, system_instruction)
        return reply_text, retrieved_results

    def generate_quiz(
        self,
        topic: Optional[str] = None,
        num_questions: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Generate multiple choice diagnostic questions from indexed course material.
        """
        # Retrieve chunks for the specified topic or broad sample from vector store
        if topic and topic.strip():
            retrieved = self.vector_store.search(topic, top_k=6)
            chunks = [r[0] for r in retrieved]
        else:
            # Broad sample of stored chunks
            chunks = self.vector_store.chunks[:10] if len(self.vector_store.chunks) > 0 else []

        if not chunks:
            return self._fallback_sample_quiz()

        context_text = "\n\n---\n\n".join([
            f"[Source: {c.source_name} (Chunk #{c.chunk_index})]\n{c.text}"
            for c in chunks
        ])

        prompt = QUIZ_GENERATION_PROMPT.format(
            num_questions=num_questions,
            context=context_text
        )

        if not self._client or not self.api_key:
            return self._fallback_sample_quiz()[:num_questions]

        try:
            raw_output = self._call_llm(prompt, system_instruction="You are a strict JSON curriculum generator. Output JSON only.")
            cleaned_json = self._clean_json_output(raw_output)
            quiz_data = json.loads(cleaned_json)
            if isinstance(quiz_data, list) and len(quiz_data) > 0:
                return quiz_data
        except Exception as e:
            print(f"[Error] Failed to generate quiz JSON: {e}")

        return self._fallback_sample_quiz()[:num_questions]

    def evaluate_quiz_answer(
        self,
        question: str,
        options: List[str],
        selected_option: str,
        correct_option: str,
        explanation: str
    ) -> str:
        """Generate pedagogical feedback for a quiz question."""
        if not self._client or not self.api_key:
            if selected_option == correct_option:
                return f"✅ **Spot on!** Great job grasping the core concept. {explanation}"
            else:
                return f"❌ **Not quite.** Let's reflect on this: the correct answer is **{correct_option}**. Notice: {explanation}"

        prompt = QUIZ_FEEDBACK_PROMPT.format(
            question=question,
            options=", ".join(options),
            selected_option=selected_option,
            correct_option=correct_option,
            explanation=explanation
        )

        return self._call_llm(prompt, system_instruction="You are a supportive, insightful AI Tutor.")

    def _format_context(self, retrieved: List[Tuple[DocumentChunk, float]]) -> str:
        """Format retrieved chunks into a clear prompt block."""
        if not retrieved:
            return "No specific study materials have been uploaded or matched for this question yet."

        context_parts = []
        for rank, (chunk, score) in enumerate(retrieved, start=1):
            page_info = f", Page {chunk.page_number}" if chunk.page_number else ""
            context_parts.append(
                f"[Source #{rank}: {chunk.source_name}{page_info} | Relevance: {score:.2f}]\n{chunk.text}"
            )
        return "\n\n" + "\n\n---\n\n".join(context_parts)

    def _build_chat_prompt(
        self,
        system_instruction: str,
        context_text: str,
        chat_history: List[Dict[str, str]],
        user_message: str
    ) -> str:
        """Assemble full conversation context."""
        history_str = ""
        for msg in chat_history[-6:]:  # Keep recent history
            role = "Student" if msg["role"] == "user" else "Tutor"
            history_str += f"{role}: {msg['content']}\n"

        prompt = f"""### RETRIEVED COURSE STUDY MATERIALS (RAG):
{context_text}

### RECENT CONVERSATION HISTORY:
{history_str}

Student: {user_message}
Tutor:"""
        return prompt

    def _call_llm(self, prompt: str, system_instruction: str, max_retries: int = 3) -> str:
        """Execute call to Gemini API with automatic exponential retry on transient spikes."""
        import time
        last_error = ""
        for attempt in range(max_retries):
            try:
                if self._sdk_mode == "genai":
                    response = self._client.models.generate_content(
                        model=self.model_name,
                        contents=prompt,
                        config={
                            "system_instruction": system_instruction,
                            "temperature": 0.4
                        }
                    )
                    return response.text or ""
                else:
                    # Legacy SDK
                    model = self._client.GenerativeModel(
                        model_name=self.model_name,
                        system_instruction=system_instruction,
                        generation_config={"temperature": 0.4}
                    )
                    response = model.generate_content(prompt)
                    return response.text or ""
            except Exception as e:
                last_error = str(e)
                if attempt < max_retries - 1:
                    time.sleep(2.0 * (attempt + 1))

        return f"⚠️ **Gemini API Notice**: Encountered an issue connecting to the model ({last_error}). Please verify your Google Gemini API Key in the sidebar."

    def _clean_json_output(self, text: str) -> str:
        """Strip markdown code block markers from JSON responses."""
        text = text.strip()
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        return text.strip()

    def _generate_mock_reply(
        self,
        user_message: str,
        retrieved: List[Tuple[DocumentChunk, float]],
        mode: str
    ) -> str:
        """Demo reply shown when no API key is yet configured."""
        context_preview = ""
        if retrieved:
            best_chunk, score = retrieved[0]
            context_preview = f"\n\n📚 *I found relevant notes from **{best_chunk.source_name}** (Relevance: {score:.2f}):*\n> \"{best_chunk.text[:220]}...\""

        return (
            f"👋 **Welcome to your AI Tutor!**\n\n"
            f"I have received your question: *\"{user_message}\"*\n\n"
            f"{context_preview}\n\n"
            f"💡 **To unlock real-time live tutoring and active Socratic dialogue**, please enter your **Google Gemini API Key** in the sidebar. "
            f"You can get a free API key at [Google AI Studio](https://aistudio.google.com/app/apikey)."
        )

    def _fallback_sample_quiz(self) -> List[Dict[str, Any]]:
        """Pre-packaged high-yield diagnostic questions for instant demo/testing."""
        return [
            {
                "question": "In Big-O analysis, what is the worst-case time complexity of searching for an element in an unbalanced Binary Search Tree (BST)?",
                "options": [
                    "O(1)",
                    "O(log N)",
                    "O(N)",
                    "O(N log N)"
                ],
                "correct_index": 2,
                "explanation": "In an unbalanced BST (such as inserting elements in strictly sorted order), the tree degenerates into a singly linked list with height N, leading to O(N) search time.",
                "difficulty": "Medium",
                "source_topic": "Binary Search Trees & Complexity"
            },
            {
                "question": "How does a Hash Table achieve average O(1) time complexity for insertions and lookups?",
                "options": [
                    "By keeping all elements sorted in a balanced tree",
                    "By computing a hash function that directly maps a key to an array index",
                    "By running binary search across linked nodes",
                    "By duplicating every key across multiple buckets"
                ],
                "correct_index": 1,
                "explanation": "A hash function maps keys directly to bucket indices in a pre-allocated array, enabling direct memory addressing in O(1) on average.",
                "difficulty": "Easy",
                "source_topic": "Hash Tables"
            },
            {
                "question": "What is the primary difference between Memoization (top-down) and Tabulation (bottom-up) in Dynamic Programming?",
                "options": [
                    "Memoization uses an iterative loop while Tabulation uses recursion",
                    "Tabulation solves subproblems on-demand, whereas Memoization precomputes all possibilities",
                    "Memoization caches recursive call results on-demand, while Tabulation iteratively fills a table starting from base cases",
                    "Tabulation requires exponential memory compared to memoization"
                ],
                "correct_index": 2,
                "explanation": "Top-down memoization adds a cache to a recursive function call, solving subproblems on-demand. Bottom-up tabulation starts from the simplest base cases and iteratively builds up the table.",
                "difficulty": "Hard",
                "source_topic": "Dynamic Programming"
            }
        ]
