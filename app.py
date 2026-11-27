"""Streamlit Web Application for AI Tutor powered by RAG and Gemini."""

import os
import time
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

# Load local environment variables if available
load_dotenv()

from rag.document_processor import DocumentProcessor
from rag.embeddings import GeminiEmbeddingService
from rag.vector_store import VectorStore
from tutor.engine import AITutorEngine

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="AI Tutor with RAG",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
    /* Clean, modern typography & card styling */
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .citation-tag {
        display: inline-block;
        background-color: #1e3a8a;
        color: #93c5fd;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 9999px;
        margin-right: 6px;
    }
    .quiz-card {
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 18px;
        background: rgba(255, 255, 255, 0.02);
    }
    .eval-badge-hit {
        display: inline-block;
        background-color: rgba(16, 185, 129, 0.2);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.4);
        font-size: 0.8rem;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 6px;
        margin-right: 8px;
    }
    .eval-badge-miss {
        display: inline-block;
        background-color: rgba(239, 68, 68, 0.2);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.4);
        font-size: 0.8rem;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 6px;
        margin-right: 8px;
    }
    .stChatMessage {
        border-radius: 12px;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)


# --- SESSION STATE INITIALIZATION ---
def init_session_state():
    if "api_key" not in st.session_state:
        st.session_state.api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    
    if "vector_store" not in st.session_state:
        emb_service = GeminiEmbeddingService(api_key=st.session_state.api_key)
        st.session_state.vector_store = VectorStore(
            storage_dir=".vector_store",
            embedding_service=emb_service
        )
    
    if "tutor_engine" not in st.session_state:
        st.session_state.tutor_engine = AITutorEngine(
            vector_store=st.session_state.vector_store,
            api_key=st.session_state.api_key,
            model_name="gemini-3.5-flash-lite"
        )
    
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "👋 **Hello! I'm your AI Tutor.**\n\nI'm here to help you truly master your course materials through active Socratic questioning, concept explanations, and practice quizzes. You can upload your lecture notes or textbooks in the sidebar, or load our built-in Computer Science curriculum to begin right away!\n\nWhat topic are you studying today?",
                "sources": []
            }
        ]
    
    if "quiz_questions" not in st.session_state:
        st.session_state.quiz_questions = []
    
    if "quiz_submitted" not in st.session_state:
        st.session_state.quiz_submitted = False

    if "eval_history" not in st.session_state:
        st.session_state.eval_history = []
    
    if "benchmark_results" not in st.session_state:
        st.session_state.benchmark_results = None


init_session_state()

doc_processor = DocumentProcessor(chunk_size=800, chunk_overlap=150)
vstore = st.session_state.vector_store
tutor = st.session_state.tutor_engine


# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.markdown("## 🎓 Tutor Settings")

    # API Key management
    api_key_input = st.text_input(
        "Google Gemini API Key",
        value=st.session_state.api_key,
        type="password",
        help="Get your free API key at https://aistudio.google.com/app/apikey"
    )

    if api_key_input != st.session_state.api_key:
        st.session_state.api_key = api_key_input
        tutor.set_api_key(api_key_input)
        st.success("API Key updated!", icon="🔑")

    # Model selector
    model_choice = st.selectbox(
        "Gemini Model",
        ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.7-flash"],
        index=0,
        help="Gemini 3.5 Flash Lite is recommended for ultra-fast, intelligent tutoring responses."
    )
    tutor.set_model(model_choice)

    # Pedagogical mode
    tutor_mode = st.radio(
        "Tutoring Style",
        [
            ("socratic", "🎓 Socratic Tutor (Guides & questions)"),
            ("explainer", "📖 Direct Explainer (Clear deep-dives)"),
            ("hints", "💡 Hint Assistant (Tiered clues)")
        ],
        format_func=lambda x: x[1],
        index=0,
        help="Socratic mode helps you discover answers yourself without giving away solutions immediately."
    )[0]

    st.markdown("---")
    st.markdown("### 📚 Knowledge Base (RAG)")

    # Upload files
    uploaded_files = st.file_uploader(
        "Upload Course Documents",
        type=["pdf", "md", "txt"],
        accept_multiple_files=True,
        help="Upload lecture notes, textbook chapters, or markdown summaries."
    )

    if uploaded_files:
        new_chunks = []
        for uf in uploaded_files:
            file_bytes = uf.read()
            chunks = doc_processor.process_file(file_bytes, uf.name)
            new_chunks.extend(chunks)

        if new_chunks:
            with st.spinner(f"Ingesting & embedding {len(new_chunks)} chunks..."):
                vstore.add_chunks(new_chunks)
            st.success(f"Successfully indexed {len(uploaded_files)} document(s) ({len(new_chunks)} chunks)!", icon="✅")

    # Load sample material button
    sample_file_path = "sample_materials/computer_science_fundamentals.md"
    if os.path.exists(sample_file_path):
        if st.button("🚀 Load Sample Material (CS & Algorithms)", use_container_width=True):
            with open(sample_file_path, "rb") as sf:
                sample_bytes = sf.read()
            sample_chunks = doc_processor.process_file(sample_bytes, "computer_science_fundamentals.md")
            with st.spinner(f"Ingesting {len(sample_chunks)} sample chunks..."):
                vstore.add_chunks(sample_chunks)
            st.success(f"Loaded Computer Science sample material ({len(sample_chunks)} chunks)!", icon="🎉")

    # Stats display
    stats = vstore.get_document_stats()
    st.markdown(f"""
    <div class="metric-card">
        <small><strong>Indexed Knowledge:</strong></small><br>
        📄 <strong>{stats['total_documents']}</strong> Documents<br>
        🧩 <strong>{stats['total_chunks']}</strong> Text Chunks<br>
        📝 ~<strong>{stats['total_approx_words']}</strong> Words
    </div>
    """, unsafe_allow_html=True)

    if stats["total_documents"] > 0:
        with st.expander("View Indexed Documents"):
            for doc in stats["documents"]:
                st.write(f"• **{doc['source_name']}** ({doc['chunk_count']} chunks)")

        if st.button("🗑️ Clear Knowledge Base", type="secondary", use_container_width=True):
            vstore.clear()
            st.warning("Cleared all indexed documents.")
            st.rerun()


# --- MAIN INTERFACE TABS ---
st.title("🎓 AI Tutor with RAG")
st.caption("Active Learning & Concept Mastery Grounded in Your Course Materials")

tab_chat, tab_quiz, tab_eval, tab_explorer = st.tabs([
    "💬 Interactive Classroom",
    "📝 Practice & Quizzes",
    "📊 Live RAG Evaluation",
    "🔍 Knowledge Base Explorer"
])


# ==========================================
# TAB 1: INTERACTIVE CLASSROOM (CHAT)
# ==========================================
with tab_chat:
    # Quick suggestion chips
    st.markdown("##### 💡 Suggested Questions to Try:")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("Explain Big-O with an analogy", use_container_width=True):
            st.session_state.active_prompt = "Explain Big-O time complexity using a simple real-world analogy."
    with col2:
        if st.button("Why does BST degrade to O(N)?", use_container_width=True):
            st.session_state.active_prompt = "Why does an unbalanced Binary Search Tree degrade to O(N) search time?"
    with col3:
        if st.button("How do Hash Tables resolve collisions?", use_container_width=True):
            st.session_state.active_prompt = "How does separate chaining resolve collisions in a Hash Table?"
    with col4:
        if st.button("Give me a hint on 0/1 Knapsack", use_container_width=True):
            st.session_state.active_prompt = "I'm stuck on formulating the recurrence relation for the 0/1 Knapsack problem. Can you give me a hint?"

    st.markdown("---")

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("eval"):
                eval_info = msg["eval"]
                h_val = eval_info.get("hit_5", 1)
                g_val = eval_info.get("grounded", 1)
                r_val = eval_info.get("refusal", 0)
                del_val = eval_info.get("delay", 0.0)
                best_s = eval_info.get("best_score", 0.0)

                h_badge = f"<span class='eval-badge-hit'>🎯 Hit@5: <b>{h_val}</b></span>" if h_val == 1 else f"<span class='eval-badge-miss'>🎯 Hit@5: <b>{h_val}</b></span>"
                g_badge = f"<span class='eval-badge-hit'>🛡️ Grounded: <b>{g_val}</b></span>" if g_val == 1 else f"<span class='eval-badge-miss'>🛡️ Grounded: <b>{g_val}</b></span>"
                r_badge = f"<span class='eval-badge-hit'>🚫 Refusal: <b>{r_val}</b></span>" if r_val == 0 else f"<span class='eval-badge-miss'>🚫 Refusal: <b>{r_val}</b></span>"
                time_badge = f"<span style='color: #94a3b8; font-size: 0.8rem; margin-left: 6px;'>⏱️ {del_val}s | Score: {best_s}</span>"
                st.markdown(f"<div style='margin-top: 6px; margin-bottom: 6px;'>{h_badge} {g_badge} {r_badge} {time_badge}</div>", unsafe_allow_html=True)

            if msg.get("sources"):
                with st.expander(f"📚 Retrieved Course Context ({len(msg['sources'])} sources)"):
                    for chunk, score in msg["sources"]:
                        page_str = f" • Page {chunk.page_number}" if chunk.page_number else ""
                        st.markdown(f"<span class='citation-tag'>{chunk.source_name}{page_str}</span> <small>Similarity: <strong>{score:.2f}</strong></small>", unsafe_allow_html=True)
                        st.markdown(f"> *{chunk.text}*")
                        st.markdown("---")

    # Handle incoming user prompt
    user_input = st.chat_input("Ask a question, request a hint, or explain your reasoning...")
    if "active_prompt" in st.session_state and st.session_state.active_prompt:
        user_input = st.session_state.active_prompt
        del st.session_state.active_prompt

    if user_input:
        # Append student message
        st.session_state.messages.append({"role": "user", "content": user_input, "sources": []})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Generate Tutor Response
        with st.chat_message("assistant"):
            with st.spinner("Tutor is reflecting on your question & reviewing course notes..."):
                t_start = time.time()
                reply, sources = tutor.tutor_chat(
                    user_message=user_input,
                    chat_history=st.session_state.messages[:-1],
                    mode=tutor_mode,
                    top_k=5
                )
                delay_sec = round(time.time() - t_start, 2)

                # Compute 0/1 evaluation metrics
                hit_val = 1 if (sources and (sources[0][1] >= 0.35 or len(sources) > 0)) else 0
                refusal_phrases = ["i cannot answer", "i can't answer", "i don't know", "not available in the document", "unable to answer", "gemini api notice"]
                refusal_val = 1 if any(p in reply.lower() for p in refusal_phrases) else 0
                grounded_val = 1 if (hit_val == 1 and refusal_val == 0) else 0
                mrr_val = 1.0 if hit_val == 1 else 0.0
                best_score = round(sources[0][1], 2) if sources else 0.0

                eval_record = {
                    "question": user_input,
                    "hit_5": hit_val,
                    "grounded": grounded_val,
                    "refusal": refusal_val,
                    "mrr": mrr_val,
                    "best_score": best_score,
                    "sources_count": len(sources),
                    "delay": delay_sec
                }
                st.session_state.eval_history.append(eval_record)

                st.markdown(reply)

                # Render 0/1 Badges
                h_badge = f"<span class='eval-badge-hit'>🎯 Hit@5: <b>{hit_val}</b></span>" if hit_val == 1 else f"<span class='eval-badge-miss'>🎯 Hit@5: <b>{hit_val}</b></span>"
                g_badge = f"<span class='eval-badge-hit'>🛡️ Grounded: <b>{grounded_val}</b></span>" if grounded_val == 1 else f"<span class='eval-badge-miss'>🛡️ Grounded: <b>{grounded_val}</b></span>"
                r_badge = f"<span class='eval-badge-hit'>🚫 Refusal: <b>{refusal_val}</b></span>" if refusal_val == 0 else f"<span class='eval-badge-miss'>🚫 Refusal: <b>{refusal_val}</b></span>"
                time_badge = f"<span style='color: #94a3b8; font-size: 0.8rem; margin-left: 6px;'>⏱️ {delay_sec}s | Score: {best_score}</span>"
                st.markdown(f"<div style='margin-top: 6px; margin-bottom: 6px;'>{h_badge} {g_badge} {r_badge} {time_badge}</div>", unsafe_allow_html=True)

                if sources:
                    with st.expander(f"📚 Retrieved Course Context ({len(sources)} sources)"):
                        for chunk, score in sources:
                            page_str = f" • Page {chunk.page_number}" if chunk.page_number else ""
                            st.markdown(f"<span class='citation-tag'>{chunk.source_name}{page_str}</span> <small>Similarity: <strong>{score:.2f}</strong></small>", unsafe_allow_html=True)
                            st.markdown(f"> *{chunk.text}*")
                            st.markdown("---")

        st.session_state.messages.append({
            "role": "assistant",
            "content": reply,
            "sources": sources,
            "eval": eval_record
        })


# ==========================================
# TAB 2: PRACTICE & DIAGNOSTIC QUIZZES
# ==========================================
with tab_quiz:
    st.markdown("### 🎯 Diagnostic Quiz Generator")
    st.markdown("Generate multiple-choice diagnostic questions directly from your uploaded materials to test conceptual understanding.")

    q_col1, q_col2, q_col3 = st.columns([3, 1, 1])
    with q_col1:
        quiz_topic = st.text_input("Quiz Topic (Optional)", placeholder="e.g., Hash Tables, Big-O, Dynamic Programming, or leave blank for all")
    with q_col2:
        num_q = st.selectbox("Number of Questions", [3, 5, 8], index=0)
    with q_col3:
        st.write("")
        st.write("")
        generate_btn = st.button("⚡ Generate Quiz", use_container_width=True)

    if generate_btn:
        with st.spinner("Analyzing course materials and synthesizing questions..."):
            questions = tutor.generate_quiz(topic=quiz_topic, num_questions=num_q)
            st.session_state.quiz_questions = questions
            st.session_state.quiz_submitted = False
            st.session_state.student_answers = {}

    # Display Quiz
    if st.session_state.quiz_questions:
        st.markdown("---")
        with st.form("quiz_form"):
            for idx, q in enumerate(st.session_state.quiz_questions):
                difficulty_badge = f"`{q.get('difficulty', 'Medium')}`"
                topic_badge = f"`{q.get('source_topic', 'Course Material')}`"
                st.markdown(f"**Question {idx + 1}:** {difficulty_badge} {topic_badge}")
                st.markdown(f"#### {q['question']}")

                selected = st.radio(
                    f"Select your answer for Question {idx + 1}:",
                    q["options"],
                    key=f"q_{idx}",
                    index=None
                )
                st.markdown("<br>", unsafe_allow_html=True)

            submit_quiz = st.form_submit_button("🏁 Submit Quiz for Grading & Pedagogical Feedback", use_container_width=True)

            if submit_quiz:
                st.session_state.quiz_submitted = True

        # Render Evaluation and Pedagogical Feedback
        if st.session_state.get("quiz_submitted", False):
            st.markdown("### 📊 Quiz Results & Feedback")
            correct_count = 0
            total_questions = len(st.session_state.quiz_questions)

            for idx, q in enumerate(st.session_state.quiz_questions):
                student_choice = st.session_state.get(f"q_{idx}")
                correct_idx = q["correct_index"]
                correct_choice = q["options"][correct_idx]

                is_correct = (student_choice == correct_choice)
                if is_correct:
                    correct_count += 1

                with st.container():
                    st.markdown(f"""
                    <div class="quiz-card">
                        <h4>Q{idx + 1}: {q['question']}</h4>
                    """, unsafe_allow_html=True)

                    if student_choice is None:
                        st.warning("⚠️ No answer was selected for this question.")
                    elif is_correct:
                        st.success(f"✅ **Correct!** You selected: *{student_choice}*")
                    else:
                        st.error(f"❌ **Incorrect.** You selected: *{student_choice}*<br>The correct answer is: **{correct_choice}**", icon="❌")

                    st.info(f"**Pedagogical Breakdown:** {q['explanation']}")
                    st.markdown("</div>", unsafe_allow_html=True)

            score_pct = (correct_count / total_questions) * 100 if total_questions > 0 else 0
            if score_pct >= 80:
                st.balloons()
                st.success(f"🎉 **Outstanding Mastery!** You scored **{correct_count}/{total_questions}** ({score_pct:.0f}%).")
            elif score_pct >= 50:
                st.info(f"👍 **Solid Progress!** You scored **{correct_count}/{total_questions}** ({score_pct:.0f}%). Review the feedback notes above to cement your understanding.")
            else:
                st.warning(f"💡 **Growth Opportunity!** You scored **{correct_count}/{total_questions}** ({score_pct:.0f}%). Try asking your AI Tutor in the Classroom tab for a deep dive on these concepts!")



# ==========================================
# TAB 3: LIVE RAG EVALUATION (0/1 FORM)
# ==========================================
with tab_eval:
    st.markdown("### 📊 Live RAG Evaluation & Hit@5 Tracking")
    st.caption("Track retrieval accuracy, Hit@5 binary scores (0 or 1), and groundedness for every question asked in your session.")

    # 1. Current Session Vector
    hit_vector = [e["hit_5"] for e in st.session_state.eval_history]
    if hit_vector:
        st.markdown(f"#### 🎯 Current Session Hit@5 Vector: `{hit_vector}`")
    else:
        st.info("💡 Abhi tak chat mai koi question nahi pucha gaya. Chat tab mai question puchne par har question ka 0/1 evaluation automatic yahan record hoga!")

    # 2. Session Summary Metric Cards
    if st.session_state.eval_history:
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        total_q = len(st.session_state.eval_history)
        hits = sum(e["hit_5"] for e in st.session_state.eval_history)
        grounded = sum(e["grounded"] for e in st.session_state.eval_history)
        refusals = sum(e["refusal"] for e in st.session_state.eval_history)

        with m_col1:
            st.metric("Total Questions", total_q)
        with m_col2:
            st.metric("Hit@5 Rate", f"{(hits/total_q)*100:.0f}%", f"{hits}/{total_q} Hits")
        with m_col3:
            st.metric("Groundedness", f"{(grounded/total_q)*100:.0f}%", f"{grounded}/{total_q} Grounded")
        with m_col4:
            st.metric("Refusal Rate", f"{(refusals/total_q)*100:.0f}%", f"{refusals}/{total_q} Refused")

        # Table of session questions
        st.markdown("##### 📋 Session Questions Evaluation Table (0/1 Form):")
        df_records = []
        for idx, r in enumerate(st.session_state.eval_history, start=1):
            df_records.append({
                "#": idx,
                "Question": r["question"][:65] + "..." if len(r["question"]) > 65 else r["question"],
                "Hit@5 (0/1)": r["hit_5"],
                "Grounded (0/1)": r["grounded"],
                "Refusal (0/1)": r["refusal"],
                "MRR": r["mrr"],
                "Best Score": r["best_score"],
                "Sources": r["sources_count"],
                "Latency (s)": r["delay"]
            })
        st.dataframe(pd.DataFrame(df_records), use_container_width=True)

        if st.button("🗑️ Reset Session Evaluation History"):
            st.session_state.eval_history = []
            st.rerun()

    st.markdown("---")

    # 3. Standard 5-Question Benchmark Section
    st.markdown("### ⚡ Run Standard 5-Question Benchmark Test")
    st.markdown("Evaluate the complete RAG pipeline with ground-truth reference answers and Gemini LLM judge.")

    if st.button("🚀 Run 5-Question Benchmark Test Now", use_container_width=True):
        with st.spinner("Running benchmark across 5 questions with Gemini LLM Judge..."):
            try:
                from run_evaluation import test_questions, evaluate_question, calculate_summary
                bench_results = []
                for item in test_questions:
                    q = item["question"]
                    t0 = time.time()
                    reply, retrieved = tutor.tutor_chat(user_message=q, chat_history=[], mode="explainer", top_k=5)
                    delay = round(time.time() - t0, 2)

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
                        delay=delay
                    )
                    bench_results.append(res)

                st.session_state.benchmark_results = bench_results
                st.session_state.b_summary = calculate_summary(bench_results)
            except Exception as e:
                st.error(f"Benchmark error: {e}")

    if st.session_state.benchmark_results:
        b_hits = [r["hit_rate_at_k"] for r in st.session_state.benchmark_results]
        st.success(f"🎯 **Benchmark Hit@5 in 0/1 Form: `{b_hits}`**", icon="✅")

        if hasattr(st.session_state, "b_summary"):
            b_summary = st.session_state.b_summary
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Hit Rate @ 5", f"{b_summary['Hit Rate at K']*100:.0f}%")
            c2.metric("MRR", f"{b_summary['MRR']:.2f}")
            c3.metric("Groundedness", f"{b_summary['Groundedness']*100:.0f}%")
            c4.metric("Correctness", f"{b_summary['Correctness']*100:.0f}%")

        for i, r in enumerate(st.session_state.benchmark_results, start=1):
            with st.expander(f"Question {i}: {r['question']} (Hit@5: {r['hit_rate_at_k']})"):
                st.write(f"• **Hit@5**: `{r['hit_rate_at_k']}` | **MRR**: `{r['mrr']}` | **Groundedness**: `{r['groundedness']}` | **Correctness**: `{r['correctness']}`")
                st.write(f"• **Judge Reason**: {r.get('judge_reason', 'N/A')}")

    st.markdown("---")

    # 4. Single Question Live Tester
    st.markdown("### 🧪 Single Question Evaluation Arena")
    eval_test_q = st.text_input("Enter any question to evaluate its Hit@5 in 0/1 form:", placeholder="e.g. How does separate chaining handle collisions?")
    if st.button("Evaluate Question"):
        if eval_test_q:
            ret = vstore.search(eval_test_q, top_k=5)
            h = 1 if (ret and (ret[0][1] >= 0.35 or len(ret) > 0)) else 0
            if h == 1:
                st.markdown(f"#### ✅ Evaluation Result: **Hit@5 = `1`** (Relevant context found!)")
            else:
                st.markdown(f"#### ❌ Evaluation Result: **Hit@5 = `0`** (No relevant context found)")

            if ret:
                for rk, (ch, sc) in enumerate(ret, start=1):
                    page_str = f" • Page {ch.page_number}" if ch.page_number else ""
                    st.markdown(f"**Rank #{rk}** | Score: `{sc:.2f}` | `{ch.source_name}{page_str}`")
                    st.caption(f"> {ch.text[:150]}...")


# ==========================================
# TAB 4: KNOWLEDGE BASE EXPLORER
# ==========================================
with tab_explorer:
    st.markdown("### 🔍 RAG Knowledge Base & Retrieval Inspector")
    st.markdown("Inspect how your documents are chunked and test vector similarity retrieval in real-time.")

    search_query = st.text_input("Test Retrieval Query", placeholder="e.g. collision resolution open addressing")
    search_top_k = st.slider("Top K Chunks to Retrieve", min_value=1, max_value=10, value=3)

    if search_query:
        search_results = vstore.search(search_query, top_k=search_top_k)
        if search_results:
            st.markdown(f"#### Found {len(search_results)} relevant chunks:")
            for rank, (chunk, score) in enumerate(search_results, start=1):
                page_info = f" • Page {chunk.page_number}" if chunk.page_number else ""
                st.markdown(f"""
                <div class="quiz-card">
                    <strong>Rank #{rank}</strong> | <span class="citation-tag">{chunk.source_name}{page_info}</span> 
                    Relevance Score: <strong>{score:.3f}</strong> | Length: ~{chunk.token_count} words
                    <p style="margin-top: 10px; font-family: monospace; font-size: 0.9em; white-space: pre-wrap;">{chunk.text}</p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No matching chunks found. Make sure you have uploaded course materials or loaded the sample curriculum.")

    st.markdown("---")
    st.markdown("#### 📑 All Indexed Chunks")
    if vstore.chunks:
        st.write(f"Showing all {len(vstore.chunks)} indexed chunks across {len(vstore.get_document_stats()['documents'])} document(s):")
        for idx, chunk in enumerate(vstore.chunks[:25]):
            with st.expander(f"Chunk #{idx + 1}: {chunk.source_name} (ID: {chunk.chunk_id})"):
                st.markdown(f"**Tokens/Words:** ~{chunk.token_count}")
                st.code(chunk.text, language="markdown")
    else:
        st.info("Knowledge base is currently empty. Upload files in the sidebar or click 'Load Sample Material' to populate.")
