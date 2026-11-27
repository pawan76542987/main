# 🎓 AI Tutor using RAG (Retrieval-Augmented Generation)

An intelligent, active-learning AI Tutor powered by **Retrieval-Augmented Generation (RAG)** and **Google Gemini**.

Instead of merely regurgitating answers or solving student homework directly, this AI Tutor uses **Socratic pedagogy** to guide students step-by-step, check for deep conceptual understanding, provide tiered hints, and automatically synthesize diagnostic quizzes directly from course materials.

---

## 🌟 Key Features

1. **Active Socratic Tutoring**:
   - Uses guided questioning, analogies, and cognitive scaffolding.
   - Prevents student over-reliance by offering tiered hints rather than giving away immediate solutions.

2. **RAG Knowledge Base**:
   - **Multi-Format Ingestion**: Upload course PDFs, Markdown notes, or plain text files.
   - **Recursive Chunking**: Smart boundary splitting with overlap and metadata preservation (file name, page number, token counts).
   - **Vector Store & Similarity Search**: Fast cosine similarity retrieval with keyword boosting.
   - **Source Citations**: Every explanation cites the specific source file and page.

3. **Multi-Mode Pedagogical Engine**:
   - 🎓 **Socratic Tutor**: Focuses on guided reasoning and thought-provoking questions.
   - 📖 **Direct Explainer**: Comprehensive, crystal-clear conceptual deep dives with LaTeX math ($...$) and real-world analogies.
   - 💡 **Hint Assistant**: 3-tier progressive hints (Concept Compass $\rightarrow$ Strategic Clue $\rightarrow$ Next Step Action).

4. **Automated Diagnostic Quiz Generator**:
   - Automatically generates multiple-choice questions (MCQs) directly from uploaded course notes.
   - Evaluates answers, breaks down distractors, and provides supportive pedagogical feedback.

5. **Knowledge Base Explorer**:
   - Real-time similarity search playground with relevance scores.
   - Inspect individual text chunks and document metrics.

---

## 🏗️ Architecture

```
                                +---------------------------+
                                |  Course Materials (PDFs)  |
                                +-------------+-------------+
                                              |
                                              v
                                +---------------------------+
                                | DocumentProcessor & Chunk |
                                +-------------+-------------+
                                              |
                                              v
                                +---------------------------+
                                | Gemini text-embedding-004 |
                                +-------------+-------------+
                                              |
                                              v
+------------------+            +---------------------------+
|  Student Query   | ---------> |  VectorStore (NumPy Sim)  |
+------------------+            +-------------+-------------+
                                              | Top-k Chunks
                                              v
+-----------------------------------------------------------+
|                   AITutorEngine                           |
|  - Socratic Scaffolding Prompt / Explainer / Hint System  |
|  - Gemini 2.5 Flash / 1.5 Flash Model                     |
|  - Ingested Citations & Confidence Scoring                |
+-----------------------------+-----------------------------+
                              |
                              v
                +---------------------------+
                |   Streamlit Web Interface |
                +---------------------------+
```

---

## 🚀 Quickstart

### 1. Prerequisites & Environment
Ensure you are in the project folder:
```bash
cd /Users/princekumar/.gemini/antigravity/scratch/ai-tutor-rag
```

Activate the pre-configured virtual environment:
```bash
source .venv/bin/activate
```

*(Optional) Configure your Gemini API Key in `.env`:*
```bash
cp .env.example .env
# Edit .env and paste your GEMINI_API_KEY
```
> **Note**: You can also enter or change your API key directly inside the Streamlit web sidebar at any time! Get a free key at [Google AI Studio](https://aistudio.google.com/app/apikey).

### 2. Launch the Streamlit App
```bash
./.venv/bin/streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 3. Immediate Testing: 1-Click Sample Curriculum
1. Click the **"🚀 Load Sample Material (CS & Algorithms)"** button in the sidebar.
2. In the chat tab, click any of the prompt chips (e.g. *"Explain Big-O with an analogy"* or *"Why does an unbalanced BST degrade to O(N)?"*).
3. Switch to the **"📝 Practice & Quizzes"** tab to take an auto-generated diagnostic test!

---

## 📁 Project Structure

```
ai-tutor-rag/
├── app.py                      # Main Streamlit web application
├── test_rag.py                 # Automated sanity test suite
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variables template
├── rag/                        # RAG Pipeline
│   ├── document_processor.py   # PDF, Markdown, TXT parsing & chunking
│   ├── embeddings.py           # Gemini embedding client with fallback
│   └── vector_store.py         # Vector similarity search & persistence
├── tutor/                      # Pedagogical AI Engine
│   ├── prompts.py              # Socratic, Explainer, Hint & Quiz prompts
│   └── engine.py               # AITutorEngine connecting RAG + Gemini
└── sample_materials/           # Pre-loaded study guides
    └── computer_science_fundamentals.md
```

---

## 🧪 Testing

To run the automated test suite verifying chunking, vector indexing, search, and quiz generation:
```bash
./.venv/bin/python test_rag.py
```
# main
