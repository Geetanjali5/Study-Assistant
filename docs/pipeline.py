"""
RAG Pipeline
Uses Groq LLM (llama-3.1-8b-instant) to generate answers from retrieved context.
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from rag.retriever import RAGRetriever

load_dotenv()


def get_llm() -> ChatGroq:
    """
    Initialize and return the Groq LLM.
    """
    key = os.getenv("GROQ_API_KEY")

    if not key:
        raise ValueError("GROQ_API_KEY not found. Set it in your .env file.")

    return ChatGroq(
        groq_api_key=key,
        model_name="llama-3.1-8b-instant",
        temperature=0.1,
        max_tokens=1024,
    )


def rag_advanced(
    query: str,
    retriever: RAGRetriever,
    llm: ChatGroq,
    top_k: int = 2,
    min_score: float = 0.2,
    return_context: bool = False,
) -> dict:
    """
    Retrieve relevant documents and generate an answer.
    """

    # ----------------------------------------------------
    # Handle normal conversation
    # ----------------------------------------------------
    user_msg = query.strip().lower()

    conversation = {
        "hi": "Hello!  How can I help you with your uploaded document?",
        "hello": "Hi!  How can I help you with your uploaded document?",
        "hey": "Hey!  How can I help you?",
        "thanks": "You're welcome! ",
        "thank you": "You're welcome! ",
        "thankyou": "You're welcome! ",
        "ok thanks": "You're welcome! ",
        "ok thankyou": "You're welcome! ",
        "bye": "Goodbye! Have a great day! ",
        "goodbye": "Take care! ",
        "good morning": "Good morning! ",
        "good afternoon": "Good afternoon! ",
        "good evening": "Good evening! ",
        "so sweet of you": "Aww, thank you! That means a lot.",
        "this is a compliment": "Haha, thank you! I appreciate it.",
        "good job": "Thank you!  I'm glad I could help.",
        "awesome": "Thank you! ",
        "nice": "Glad you liked it! ",
    }

    if user_msg in conversation:
        return {
            "answer": conversation[user_msg],
            "sources": [],
            "confidence": 1.0,
        }

    # ----------------------------------------------------
    # Retrieve documents
    # ----------------------------------------------------
    results = retriever.retrieve(
        query=query,
        top_k=top_k,
        score_threshold=min_score,
    )

    # No results found
    if not results:
        return {
            "answer": "No relevant information was found in the uploaded document.",
            "sources": [],
            "confidence": 0.0,
            "context": "",
        }

    # ----------------------------------------------------
    # Build Context (Limit size to avoid Groq token errors)
    # ----------------------------------------------------
    MAX_CHARS = 3000

    context_parts = []

    for doc in results[:2]:
        context_parts.append(doc["document"][:1000])

    context = "\n\n".join(context_parts)
    context = context[:MAX_CHARS]

    # ----------------------------------------------------
    # Sources
    # ----------------------------------------------------
    sources = []

    for doc in results:
        sources.append(
            {
                "source": doc["metadata"].get(
                    "source_file",
                    doc["metadata"].get("source", "Unknown"),
                ),
                "page": doc["metadata"].get("page", "N/A"),
                "score": round(doc["similarity_score"], 4),
                "preview": doc["document"][:120] + "...",
            }
        )

    confidence = max(doc["similarity_score"] for doc in results)

    # ----------------------------------------------------
    # Prompt
    # ----------------------------------------------------
    prompt = f"""
You are a helpful AI assistant.

Answer ONLY using the provided context.

If the answer cannot be found in the context, reply exactly:

"I couldn't find that information in the uploaded document."

Keep your answers concise, accurate, and easy to understand.

Context:
{context}

Question:
{query}

Answer:
"""

    # ----------------------------------------------------
    # Generate response
    # ----------------------------------------------------
    response = llm.invoke(prompt)

    output = {
        "answer": response.content,
        "sources": sources,
        "confidence": round(confidence, 4),
    }

    if return_context:
        output["context"] = context

    return output