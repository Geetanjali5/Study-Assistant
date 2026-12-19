# StudyMeta AI — Smart Study & Document Assistant

An AI-powered study and document assistant built with Flask, ChromaDB, SentenceTransformers, and Groq LLM. Upload study materials (PDF, PPTX, DOCX, XLSX, CSV, TXT, MD, HTML), paste lecture notes, or fetch web articles to ask conversational questions, generate revision notes, practice with interactive MCQs, and study using flippable flashcards.

## Features

- **Multi-Source Ingestion**: Upload multiple files at once, paste raw study notes, or fetch web article URLs.
- **Overlapping Chunking & Cosine RAG**: Splits documents using `RecursiveCharacterTextSplitter` and indexes embeddings (`all-MiniLM-L6-v2`) in a persistent ChromaDB cosine collection with hybrid semantic + keyword retrieval.
- **Document Library & Scoping**: Manage multiple documents, select specific files to focus on, or delete individual documents.
- **Conversational Streaming Chat**: Real-time SSE streaming responses with Markdown rendering, conversation memory, answer styles (`Detailed`, `Concise`, `ELI5`), voice input, read-aloud TTS, and `.md` export.
- **One-Click Study Tools**:
  - Executive Summary & Overview
  - Exam-Ready Revision Notes
  - Key Concepts & Glossary Table
  - ELI5 Intuition Explanations
  - Side-by-Side Document Comparison
  - Interactive Graded MCQ Quiz
  - Flippable Active-Recall Flashcards

## Setup & Run

1. **Clone the repository** and enter the project folder:
   ```bash
   git clone <your-repo-url>
   cd AI_Assistant
   ```

2. **Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Configure environment variables**:
   Copy `.env.example` to `.env` and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

4. **Start the server**:
   ```powershell
   python app.py
   ```
   Open `http://localhost:5000` in your browser.
