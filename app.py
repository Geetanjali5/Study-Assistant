import json
import os
import sys
import uuid

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context
from flask_cors import CORS
from werkzeug.utils import secure_filename

# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
load_dotenv(os.path.join(BASE_DIR, ".env"))

# ============================================================
# RAG IMPORTS
# ============================================================

from loaders.document_loader import (
    SUPPORTED_EXTENSIONS,
    load_and_chunk_document,
    load_text_document,
    load_url_document,
)
from rag.embeddings import EmbeddingManager
from rag.pipeline import get_llm, rag_advanced, rag_stream, run_study_action
from rag.retriever import RAGRetriever
from rag.vector_store import VectorStore

# ============================================================
# FLASK APP
# ============================================================

FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

app = Flask(
    __name__,
    static_folder=FRONTEND_DIR,
    static_url_path="",
)
CORS(app)

# ============================================================
# CONFIGURATION
# ============================================================

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
VECTOR_STORE_DIR = os.path.join(BASE_DIR, "data", "vector_store")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB max upload
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0


@app.after_request
def add_no_cache_headers(response):
    if response.mimetype in ("text/html", "application/javascript", "text/css", "text/javascript"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response

# ============================================================
# INITIALIZE RAG COMPONENTS
# ============================================================

print("=" * 60)
print("Initializing StudyMeta AI Assistant...")
print("=" * 60)

embedding_manager = EmbeddingManager()
vector_store = VectorStore(persist_directory=VECTOR_STORE_DIR)
retriever = RAGRetriever(vector_store, embedding_manager)
_llm = None

print("StudyMeta AI Assistant initialized successfully!")


def get_cached_llm():
    global _llm
    if _llm is None:
        print("Initializing Groq LLM...")
        _llm = get_llm()
        print("LLM initialized successfully.")
    return _llm


def _validate_api_key():
    if not os.getenv("GROQ_API_KEY"):
        return jsonify(
            {
                "error": (
                    "GROQ_API_KEY not found. "
                    "Please set GROQ_API_KEY in your .env file."
                )
            }
        ), 400
    return None


# ============================================================
# FRONTEND & HEALTH
# ============================================================


@app.route("/", methods=["GET"])
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify(
        {
            "success": True,
            "message": "StudyMeta AI backend is running",
            "port": 5000,
        }
    )


@app.route("/api/status", methods=["GET"])
def status():
    try:
        chunk_count = vector_store.get_count()
        docs = vector_store.list_documents()
        return jsonify(
            {
                "status": "ready",
                "documents_loaded": chunk_count,
                "document_count": len(docs),
                "documents": docs,
                "has_documents": chunk_count > 0,
            }
        )
    except Exception as e:
        return jsonify(
            {
                "status": "error",
                "error": str(e),
                "documents_loaded": 0,
                "document_count": 0,
                "documents": [],
                "has_documents": False,
            }
        ), 500


# ============================================================
# DOCUMENT LIBRARY MANAGEMENT
# ============================================================


@app.route("/api/documents", methods=["GET"])
def list_documents():
    try:
        docs = vector_store.list_documents()
        return jsonify({"success": True, "documents": docs, "total_chunks": vector_store.get_count()})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/documents/<doc_id>", methods=["DELETE"])
def delete_document(doc_id: str):
    try:
        deleted = vector_store.delete_document(doc_id)
        if deleted == 0:
            return jsonify({"success": False, "error": "Document not found"}), 404
        docs = vector_store.list_documents()
        return jsonify(
            {
                "success": True,
                "deleted_chunks": deleted,
                "documents": docs,
                "total_chunks": vector_store.get_count(),
            }
        )
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ============================================================
# UPLOAD — MULTI-FILE, TEXT NOTES, & URL
# ============================================================


@app.route("/api/upload", methods=["POST"])
def upload_document():
    files = request.files.getlist("files") or request.files.getlist("file")
    files = [f for f in files if f and f.filename]

    if not files:
        return jsonify({"success": False, "error": "No file provided"}), 400

    replace_existing = request.form.get("replace", "false").lower() == "true"
    if replace_existing:
        vector_store.reset()

    uploaded_results = []
    errors = []
    total_new_chunks = 0

    for file in files:
        filename = secure_filename(file.filename)
        if not filename:
            errors.append(f"Invalid filename: {file.filename}")
            continue

        ext = os.path.splitext(filename)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            errors.append(
                f"Unsupported file type '{ext}' for '{filename}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
            continue

        unique_name = f"{uuid.uuid4().hex[:8]}_{filename}"
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
        doc_id = f"doc_{uuid.uuid4().hex[:10]}"

        try:
            file.save(file_path)
            chunks = load_and_chunk_document(
                file_path=file_path,
                doc_id=doc_id,
                filename=filename,
            )
            if not chunks:
                errors.append(f"Could not extract readable text from '{filename}'.")
                continue

            texts = [c.page_content for c in chunks]
            embeddings = embedding_manager.generate_embeddings(texts)
            vector_store.add_documents(chunks, embeddings)

            total_new_chunks += len(chunks)
            uploaded_results.append(
                {
                    "doc_id": doc_id,
                    "filename": filename,
                    "chunks_loaded": len(chunks),
                }
            )
        except Exception as e:
            errors.append(f"Failed to process '{filename}': {str(e)}")
        finally:
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                except Exception:
                    pass

    if not uploaded_results:
        return jsonify(
            {
                "success": False,
                "error": " | ".join(errors) if errors else "Failed to upload file(s).",
            }
        ), 400

    docs = vector_store.list_documents()
    return jsonify(
        {
            "success": True,
            "filename": uploaded_results[0]["filename"],
            "uploaded": uploaded_results,
            "errors": errors,
            "chunks_loaded": total_new_chunks,
            "total_documents": vector_store.get_count(),
            "documents": docs,
            "message": f"Indexed {len(uploaded_results)} file(s) ({total_new_chunks} chunks).",
        }
    ), 200


@app.route("/api/upload-text", methods=["POST"])
def upload_text():
    data = request.get_json(silent=True) or {}
    title = str(data.get("title", "Study Notes")).strip() or "Study Notes"
    text = str(data.get("text", "")).strip()

    if len(text) < 20:
        return jsonify(
            {"success": False, "error": "Please paste at least 20 characters of study text."}
        ), 400

    doc_id = f"note_{uuid.uuid4().hex[:10]}"
    try:
        chunks = load_text_document(text=text, title=title, doc_id=doc_id)
        if not chunks:
            return jsonify({"success": False, "error": "No usable text content found."}), 400

        embeddings = embedding_manager.generate_embeddings([c.page_content for c in chunks])
        vector_store.add_documents(chunks, embeddings)

        return jsonify(
            {
                "success": True,
                "doc_id": doc_id,
                "filename": title,
                "chunks_loaded": len(chunks),
                "total_documents": vector_store.get_count(),
                "documents": vector_store.list_documents(),
            }
        ), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/upload-url", methods=["POST"])
def upload_url():
    data = request.get_json(silent=True) or {}
    url = str(data.get("url", "")).strip()
    if not url:
        return jsonify({"success": False, "error": "Please provide a URL."}), 400

    doc_id = f"url_{uuid.uuid4().hex[:10]}"
    try:
        title, chunks = load_url_document(url=url, doc_id=doc_id)
        if not chunks:
            return jsonify({"success": False, "error": "No readable text found at URL."}), 400

        embeddings = embedding_manager.generate_embeddings([c.page_content for c in chunks])
        vector_store.add_documents(chunks, embeddings)

        return jsonify(
            {
                "success": True,
                "doc_id": doc_id,
                "filename": title,
                "chunks_loaded": len(chunks),
                "total_documents": vector_store.get_count(),
                "documents": vector_store.list_documents(),
            }
        ), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


# ============================================================
# QUERY & STREAMING RAG
# ============================================================


def _parse_query_payload(data: dict):
    user_query = str(data.get("query", "")).strip()
    try:
        top_k = int(data.get("top_k", 4))
    except (TypeError, ValueError):
        top_k = 4
    top_k = max(1, min(top_k, 16))

    doc_ids = data.get("doc_ids")
    if isinstance(doc_ids, list):
        doc_ids = [str(d) for d in doc_ids if d]
    else:
        doc_ids = None

    history = data.get("history") if isinstance(data.get("history"), list) else []
    depth = str(data.get("depth", "detailed")).lower()
    if depth not in {"concise", "detailed", "eli5"}:
        depth = "detailed"

    return user_query, top_k, doc_ids, history, depth


@app.route("/api/query", methods=["POST"])
def query():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Request body must contain JSON."}), 400

    user_query, top_k, doc_ids, history, depth = _parse_query_payload(data)
    if not user_query:
        return jsonify({"error": "Query cannot be empty."}), 400

    if vector_store.get_count() == 0:
        return jsonify(
            {"error": "No documents loaded. Please upload a study document first.", "answer": None}
        ), 400

    key_err = _validate_api_key()
    if key_err:
        return key_err

    try:
        llm = get_cached_llm()
        result = rag_advanced(
            query=user_query,
            retriever=retriever,
            llm=llm,
            top_k=top_k,
            min_score=0.15,
            doc_ids=doc_ids,
            history=history,
            depth=depth,
        )
        return jsonify(
            {
                "answer": result.get("answer", ""),
                "sources": result.get("sources", []),
                "confidence": result.get("confidence", 0),
                "follow_ups": result.get("follow_ups", []),
                "query": user_query,
            }
        ), 200
    except Exception as e:
        print("QUERY ERROR:", e)
        return jsonify({"error": str(e)}), 500


@app.route("/api/query/stream", methods=["POST"])
def query_stream():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Request body must contain JSON."}), 400

    user_query, top_k, doc_ids, history, depth = _parse_query_payload(data)
    if not user_query:
        return jsonify({"error": "Query cannot be empty."}), 400

    if vector_store.get_count() == 0:
        return jsonify({"error": "No documents loaded. Please upload a document first."}), 400

    key_err = _validate_api_key()
    if key_err:
        return key_err

    def event_stream():
        try:
            llm = get_cached_llm()
            for event_type, payload in rag_stream(
                query=user_query,
                retriever=retriever,
                llm=llm,
                top_k=top_k,
                min_score=0.15,
                doc_ids=doc_ids,
                history=history,
                depth=depth,
            ):
                yield f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except Exception as e:
            yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ============================================================
# STUDY TOOLS (SUMMARY, NOTES, CONCEPTS, QUIZ, FLASHCARDS, COMPARE)
# ============================================================


@app.route("/api/study-action", methods=["POST"])
def study_action():
    data = request.get_json(silent=True) or {}
    action = str(data.get("action", "")).strip().lower()
    if not action:
        return jsonify({"error": "Study action is required."}), 400

    if vector_store.get_count() == 0:
        return jsonify({"error": "Please upload at least one study document first."}), 400

    key_err = _validate_api_key()
    if key_err:
        return key_err

    doc_ids = data.get("doc_ids")
    if isinstance(doc_ids, list):
        doc_ids = [str(d) for d in doc_ids if d]
    else:
        doc_ids = None

    depth = str(data.get("depth", "detailed")).lower()
    topic = str(data.get("topic", "")).strip()
    try:
        count = int(data.get("count", 5))
    except (TypeError, ValueError):
        count = 5

    try:
        llm = get_cached_llm()
        result = run_study_action(
            action=action,
            retriever=retriever,
            llm=llm,
            doc_ids=doc_ids,
            depth=depth,
            count=count,
            topic=topic,
        )
        return jsonify(result), 200
    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        print("STUDY ACTION ERROR:", e)
        return jsonify({"error": str(e)}), 500


# ============================================================
# RESET
# ============================================================


@app.route("/api/reset", methods=["DELETE"])
def reset():
    try:
        vector_store.reset()
        return jsonify(
            {
                "success": True,
                "message": "Vector store cleared. Ready for new study documents.",
            }
        ), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ============================================================
# ERROR HANDLERS
# ============================================================


@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found", "path": request.path}), 404


@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify(
        {"error": "Method not allowed", "method": request.method, "path": request.path}
    ), 405


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"error": "File is too large. Maximum size is 50 MB."}), 413


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    debug_mode = os.getenv("RENDER") is None and os.getenv("FLASK_DEBUG", "true").lower() == "true"

    print("\n" + "=" * 60)
    print("STUDYMETA AI ASSISTANT SERVER")
    print("=" * 60)
    print(f"App:     http://localhost:{port}")
    print(f"Health:  http://localhost:{port}/api/health")
    print(f"Status:  http://localhost:{port}/api/status")
    print("=" * 60 + "\n")

    app.run(debug=debug_mode, host="0.0.0.0", port=port)
