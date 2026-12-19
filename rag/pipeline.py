"""
RAG & Study AI Pipeline — Multi-document conversational RAG, holistic overview routing,
SSE streaming, and structured study tools (Summary, Revision Notes, Key Concepts,
Interactive Quiz, Flashcards, Document Comparison, and ELI5 Tutor).
"""

import json
import os
import re
from typing import Any, Dict, Generator, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from rag.retriever import RAGRetriever

load_dotenv()

MAX_CONTEXT_CHARS = 12000

_SMALL_TALK = {
    "hi": "Hello! Upload any study material (PDF, DOCX, PPTX, notes, or URL) and ask a question — or use the Study Tools like **Summarize**, **Revision Notes**, **Quiz**, or **Flashcards**.",
    "hello": "Hi there! Ready to help you study. Ask me anything about your uploaded documents or generate a quiz, summary, or flashcards.",
    "hey": "Hey! What would you like to study or revise from your documents today?",
    "thanks": "You're welcome! Let me know if you want a quiz or flashcards on any topic.",
    "thank you": "You're welcome! Happy studying.",
    "thankyou": "You're welcome! Happy studying.",
    "bye": "Goodbye! Good luck with your studies.",
    "goodbye": "Take care and good luck revising!",
}

_OVERVIEW_RE = re.compile(
    r"\b(summarize|summarise|summary|overview|what is this (doc|document|pdf|file|notes?) about|"
    r"key takeaways|main points|tl;dr|tldr|full notes|entire document|whole document)\b",
    re.IGNORECASE,
)


def get_llm(temperature: float = 0.15, max_tokens: int = 2048) -> ChatGroq:
    """Initializes and returns the Groq LLM."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise ValueError("GROQ_API_KEY not found. Set it in .env.")
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    return ChatGroq(
        groq_api_key=key,
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _format_history(history: Optional[List[Dict[str, str]]]) -> str:
    if not history:
        return ""
    recent = history[-6:]
    lines = []
    for turn in recent:
        role = "Student" if turn.get("role") == "user" else "Assistant"
        content = (turn.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content[:600]}")
    return "\n".join(lines)


def _depth_instruction(depth: str) -> str:
    if depth == "concise":
        return "Keep your answer crisp, direct, and bulleted for fast reading."
    if depth == "eli5":
        return (
            "Explain in super simple, beginner-friendly language using everyday analogies, "
            "avoiding unnecessary jargon, and breaking steps down clearly."
        )
    return "Give a thorough, well-structured, exam-ready explanation with clear Markdown headings or bullet points."


def _build_sources_and_context(
    chunks: List[Dict[str, Any]],
    max_chars: int = MAX_CONTEXT_CHARS,
) -> Tuple[List[Dict[str, Any]], str]:
    sources: List[Dict[str, Any]] = []
    context_parts: List[str] = []
    total_chars = 0

    for idx, doc in enumerate(chunks, start=1):
        meta = doc.get("metadata") or {}
        text = (doc.get("document") or "").strip()
        if not text:
            continue

        filename = meta.get("source_file") or meta.get("source") or "unknown"
        page = meta.get("page", "N/A")
        score = float(doc.get("similarity_score", 1.0))

        snippet = f"[Source {idx} | {filename} | p.{page}]\n{text}"
        if total_chars + len(snippet) > max_chars and context_parts:
            break

        context_parts.append(snippet)
        total_chars += len(snippet)

        sources.append(
            {
                "index": idx,
                "doc_id": meta.get("doc_id", ""),
                "source": filename,
                "page": page,
                "score": round(score, 4),
                "preview": text[:160] + ("..." if len(text) > 160 else ""),
                "full_text": text[:1500],
            }
        )

    return sources, "\n\n---\n\n".join(context_parts)


def _parse_answer_and_followups(raw: str) -> Tuple[str, List[str]]:
    marker = "---FOLLOWUPS---"
    if marker not in raw:
        return raw.strip(), []

    answer_part, followup_part = raw.split(marker, 1)
    follow_ups: List[str] = []
    for line in followup_part.strip().splitlines():
        cleaned = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip()
        if cleaned and len(cleaned) > 4:
            follow_ups.append(cleaned)
        if len(follow_ups) >= 3:
            break

    return answer_part.strip(), follow_ups


def _retrieve_for_query(
    query: str,
    retriever: RAGRetriever,
    top_k: int,
    min_score: float,
    doc_ids: Optional[List[str]],
) -> List[Dict[str, Any]]:
    # If user asks for a holistic summary/overview in chat, sample across the whole doc(s)
    if _OVERVIEW_RE.search(query):
        sampled = retriever.vector_store.get_document_chunks(
            doc_ids=doc_ids,
            max_chunks=max(top_k, 16),
        )
        for item in sampled:
            item["similarity_score"] = 1.0
        if sampled:
            return sampled

    return retriever.retrieve(
        query=query,
        top_k=top_k,
        score_threshold=min_score,
        doc_ids=doc_ids,
    )


def _build_chat_messages(
    query: str,
    context: str,
    history: Optional[List[Dict[str, str]]],
    depth: str,
) -> List[Any]:
    system_prompt = (
        "You are StudyMeta AI, a helpful and knowledgeable study assistant. "
        "Answer using the provided document content clearly, naturally, and accurately, "
        "as if a great tutor is explaining it directly to a student. "
        "If the document does not cover something asked, say so plainly.\n"
        f"{_depth_instruction(depth)}\n"
        "Do NOT include bracketed source tags like [Source 1] or [Source 2] in your answer.\n"
        "Format your response cleanly with Markdown (headings, bullet lists, bold terms, or tables when helpful)."
    )

    history_block = _format_history(history)
    user_parts = [f"Document Content:\n{context}"]
    if history_block:
        user_parts.append(f"Recent Conversation:\n{history_block}")
    user_parts.append(f"Question: {query}")

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content="\n\n".join(user_parts)),
    ]


def rag_advanced(
    query: str,
    retriever: RAGRetriever,
    llm: ChatGroq,
    top_k: int = 5,
    min_score: float = 0.15,
    return_context: bool = False,
    doc_ids: Optional[List[str]] = None,
    history: Optional[List[Dict[str, str]]] = None,
    depth: str = "detailed",
) -> dict:
    """
    Conversational RAG pipeline with document filtering and overview routing.
    """
    normalized = query.strip().lower().rstrip("!.?")
    if normalized in _SMALL_TALK:
        return {
            "answer": _SMALL_TALK[normalized],
            "sources": [],
            "confidence": 1.0,
            "follow_ups": [],
        }

    results = _retrieve_for_query(query, retriever, top_k, min_score, doc_ids)
    if not results:
        return {
            "answer": "I couldn't find relevant sections in your uploaded document(s) for that question. Try rephrasing or uploading additional notes.",
            "sources": [],
            "confidence": 0.0,
            "follow_ups": [],
            "context": "",
        }

    sources, context = _build_sources_and_context(results)
    confidence = max((s["score"] for s in sources), default=0.0)
    messages = _build_chat_messages(query, context, history, depth)

    response = llm.invoke(messages)
    answer, _ = _parse_answer_and_followups(response.content or "")
    answer = re.sub(r"\s*\[Source\s+\d+\]", "", answer).strip()

    output: Dict[str, Any] = {
        "answer": answer,
        "sources": [],
        "confidence": round(confidence, 4),
        "follow_ups": [],
    }
    if return_context:
        output["context"] = context
    return output


def rag_stream(
    query: str,
    retriever: RAGRetriever,
    llm: ChatGroq,
    top_k: int = 5,
    min_score: float = 0.15,
    doc_ids: Optional[List[str]] = None,
    history: Optional[List[Dict[str, str]]] = None,
    depth: str = "detailed",
) -> Generator[Tuple[str, Any], None, None]:
    """
    Streams clean RAG responses as (event_type, payload) tuples for Server-Sent Events.
    """
    normalized = query.strip().lower().rstrip("!.?")
    if normalized in _SMALL_TALK:
        yield ("sources", {"sources": [], "confidence": 1.0})
        yield ("token", {"text": _SMALL_TALK[normalized]})
        yield ("done", {"follow_ups": [], "confidence": 1.0})
        return

    results = _retrieve_for_query(query, retriever, top_k, min_score, doc_ids)
    if not results:
        msg = "I couldn't find relevant sections in your uploaded document(s) for that question. Try rephrasing or uploading additional notes."
        yield ("sources", {"sources": [], "confidence": 0.0})
        yield ("token", {"text": msg})
        yield ("done", {"follow_ups": [], "confidence": 0.0})
        return

    sources, context = _build_sources_and_context(results)
    confidence = round(max((s["score"] for s in sources), default=0.0), 4)
    yield ("sources", {"sources": [], "confidence": confidence})

    messages = _build_chat_messages(query, context, history, depth)

    for chunk in llm.stream(messages):
        delta = getattr(chunk, "content", "") or ""
        if delta:
            yield ("token", {"text": delta})

    yield ("done", {"follow_ups": [], "confidence": confidence})


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """
    Extracts and parses the first valid JSON object from an LLM response.
    """
    text = (raw_text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Model did not return valid JSON structure.")

    candidate = text[start : end + 1]
    return json.loads(candidate)


def run_study_action(
    action: str,
    retriever: RAGRetriever,
    llm: ChatGroq,
    doc_ids: Optional[List[str]] = None,
    depth: str = "detailed",
    count: int = 5,
    topic: str = "",
) -> Dict[str, Any]:
    """
    Executes one-click study tools across the selected documents:
    summary, notes, key_concepts, eli5, compare, quiz, flashcards.
    """
    action = (action or "").strip().lower()
    valid_actions = {"summary", "notes", "key_concepts", "eli5", "compare", "quiz", "flashcards"}
    if action not in valid_actions:
        raise ValueError(f"Unsupported study action '{action}'.")

    all_docs = retriever.vector_store.list_documents()
    if not all_docs:
        raise ValueError("No documents uploaded yet. Please upload a study document first.")

    if action == "compare":
        target_count = len(doc_ids) if doc_ids else len(all_docs)
        if target_count < 2:
            raise ValueError("Upload (or select) at least 2 documents to compare them.")

    # Pull representative chunks across the entire document(s)
    chunks = retriever.vector_store.get_document_chunks(doc_ids=doc_ids, max_chunks=24)
    if topic.strip():
        topic_hits = retriever.retrieve(topic.strip(), top_k=10, score_threshold=0.1, doc_ids=doc_ids)
        if topic_hits:
            chunks = topic_hits

    for c in chunks:
        c.setdefault("similarity_score", 1.0)

    sources, context = _build_sources_and_context(chunks, max_chars=MAX_CONTEXT_CHARS)

    if action == "quiz":
        num_q = max(3, min(int(count or 5), 10))
        prompt = (
            f"Based ONLY on the study material below, create {num_q} multiple-choice practice questions "
            f"{f'focused on: {topic}' if topic.strip() else 'covering key ideas across the material'}.\n"
            "Return ONLY valid JSON with this exact schema (no markdown fences, no extra prose):\n"
            '{"title": "Practice Quiz", "questions": [{"question": "...", "options": ["A", "B", "C", "D"], '
            '"correct_index": 0, "explanation": "Why this is correct (with source reference)", "topic": "Subtopic"}]}\n'
            f"Rules: exactly 4 options per question; correct_index must be 0, 1, 2, or 3.\n\nStudy Material:\n{context}"
        )
        response = llm.invoke([HumanMessage(content=prompt)])
        quiz_data = _extract_json_object(response.content or "")
        return {"action": "quiz", "quiz": quiz_data, "sources": sources}

    if action == "flashcards":
        num_c = max(4, min(int(count or 6), 12))
        prompt = (
            f"Based ONLY on the study material below, create {num_c} active-recall study flashcards "
            f"{f'focused on: {topic}' if topic.strip() else 'covering the most important concepts, formulas, or facts'}.\n"
            "Return ONLY valid JSON with this exact schema (no markdown fences, no extra prose):\n"
            '{"title": "Study Flashcards", "cards": [{"front": "Question or concept prompt", '
            '"back": "Clear, memorable answer or definition", "hint": "Short memory cue", "topic": "Subtopic"}]}\n\n'
            f"Study Material:\n{context}"
        )
        response = llm.invoke([HumanMessage(content=prompt)])
        cards_data = _extract_json_object(response.content or "")
        return {"action": "flashcards", "flashcards": cards_data, "sources": sources}

    prompts = {
        "summary": (
            "Create a comprehensive, well-structured **Executive Summary & Overview** of the study material.\n"
            "Include:\n"
            "1. **Main Topic & Purpose** (2–3 sentences)\n"
            "2. **Section / Theme Breakdown** (bulleted highlights)\n"
            "3. **Key Takeaways** (most important points to remember)\n"
            f"{_depth_instruction(depth)}"
        ),
        "notes": (
            "Convert the study material into **Exam-Ready Revision Notes**.\n"
            "Organize with clear Markdown headings, concise bullet points, **bold key terms**, "
            "formulas/rules/steps (if present), and a quick **Exam Checklist / Watch-outs** section at the end."
        ),
        "key_concepts": (
            "Extract all **Key Concepts, Terms, Definitions, Dates, or Formulas** from the material.\n"
            "Present them as a clean **Markdown table** (`Term / Concept | Meaning / Details`) "
            "followed by brief notes on how these concepts connect."
        ),
        "eli5": (
            "Teach the core ideas of this study material as if explaining to a curious beginner (**ELI5 Tutor Mode**).\n"
            "Use simple language, relatable everyday analogies, step-by-step intuition, and a quick recap at the end."
        ),
        "compare": (
            "Compare the different documents provided in the context.\n"
            "Include:\n"
            "1. **Overview of Each Document**\n"
            "2. **Markdown Comparison Table** across key dimensions/topics\n"
            "3. **Key Similarities**\n"
            "4. **Key Differences & Unique Coverage**"
        ),
    }

    instruction = prompts[action]
    if topic.strip():
        instruction += f"\nFocus especially on the topic: {topic.strip()}."

    instruction += "\n\nDo NOT include bracketed source tags like [Source 1] or [Source 2] in your answer."

    response = llm.invoke(
        [
            SystemMessage(content="You are StudyMeta AI, an expert academic tutor and study assistant. Stay grounded in the provided documents and write naturally."),
            HumanMessage(content=f"{instruction}\n\nStudy Material:\n{context}"),
        ]
    )
    answer, _ = _parse_answer_and_followups(response.content or "")
    answer = re.sub(r"\s*\[Source\s+\d+\]", "", answer).strip()
    return {
        "action": action,
        "answer": answer,
        "sources": [],
        "follow_ups": [],
    }
