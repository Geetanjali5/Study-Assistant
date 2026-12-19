"""
Document Loader & Chunker — supports PDF, TXT, MD, DOC/DOCX, PPTX, Excel (xlsx/xls),
CSV, HTML, JSON, raw pasted study notes, and web article URLs.
Splits extracted documents into overlapping chunks for accurate RAG retrieval.
"""

import json
import os
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from typing import List, Optional, Tuple
from urllib.parse import urlparse

import pandas as pd
from bs4 import BeautifulSoup
from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyMuPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from langchain_community.document_loaders import UnstructuredFileLoader
except Exception:  # pragma: no cover - optional dependency
    UnstructuredFileLoader = None

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
    ".doc",
    ".docx",
    ".xlsx",
    ".xls",
    ".csv",
    ".html",
    ".htm",
    ".json",
    ".xml",
    ".pptx",
    ".ppt",
    ".rtf",
    ".odt",
}


def chunk_documents(
    documents: List[Document],
    doc_id: str,
    filename: str,
    file_type: str = "",
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> List[Document]:
    """
    Splits loaded documents into overlapping chunks and attaches consistent metadata.
    """
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    split_docs = splitter.split_documents(documents)
    uploaded_at = datetime.now(timezone.utc).isoformat()

    cleaned_chunks: List[Document] = []
    for idx, doc in enumerate(split_docs):
        content = (doc.page_content or "").strip()
        if not content:
            continue

        meta = dict(doc.metadata or {})
        raw_page = meta.get("page", meta.get("slide", "N/A"))
        if isinstance(raw_page, int):
            # PyMuPDFLoader uses 0-indexed pages; normalize to 1-indexed for display.
            page_val = raw_page + 1 if meta.get("_one_indexed") is not True else raw_page
        else:
            page_val = raw_page if raw_page not in (None, "") else "N/A"

        meta.pop("_one_indexed", None)
        meta["doc_id"] = doc_id
        meta["source"] = filename
        meta["source_file"] = filename
        meta["file_type"] = file_type or os.path.splitext(filename)[1].lower() or "text"
        meta["page"] = page_val
        meta["chunk_index"] = len(cleaned_chunks)
        meta["uploaded_at"] = uploaded_at

        cleaned_chunks.append(Document(page_content=content, metadata=meta))

    return cleaned_chunks


def load_document(file_path: str) -> List[Document]:
    """
    Loads raw Document objects from a file path before chunking.
    """
    ext = os.path.splitext(file_path)[1].lower()
    filename = os.path.basename(file_path)
    print(f"Loading document: {file_path} (type: {ext})")

    try:
        if ext == ".pdf":
            loader = PyMuPDFLoader(file_path)
            documents = loader.load()

        elif ext in (".txt", ".md", ".xml"):
            documents = _load_text_with_fallback(file_path)

        elif ext == ".docx":
            loader = Docx2txtLoader(file_path)
            documents = loader.load()

        elif ext in (".xlsx", ".xls"):
            documents = _load_excel(file_path)

        elif ext == ".csv":
            try:
                loader = CSVLoader(file_path, encoding="utf-8")
                documents = loader.load()
            except UnicodeDecodeError:
                loader = CSVLoader(file_path, encoding="latin-1")
                documents = loader.load()

        elif ext in (".html", ".htm"):
            documents = _load_html(file_path)

        elif ext == ".json":
            documents = _load_json(file_path)

        elif ext == ".pptx":
            documents = _load_pptx(file_path)

        else:
            if UnstructuredFileLoader is None:
                raise ImportError(
                    f"Loader for '{ext}' requires the optional 'unstructured' package."
                )
            loader = UnstructuredFileLoader(file_path)
            documents = loader.load()

        for doc in documents:
            doc.metadata = dict(doc.metadata or {})
            doc.metadata.setdefault("source", filename)

        print(f"Loaded {len(documents)} raw section(s) from {filename}")
        return documents

    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        raise


def load_and_chunk_document(
    file_path: str,
    doc_id: str,
    filename: Optional[str] = None,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> List[Document]:
    """
    Loads a file and splits it into overlapping chunks ready for embedding.
    """
    display_name = filename or os.path.basename(file_path)
    ext = os.path.splitext(display_name)[1].lower()
    raw_docs = load_document(file_path)
    return chunk_documents(
        raw_docs,
        doc_id=doc_id,
        filename=display_name,
        file_type=ext,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def load_text_document(
    text: str,
    title: str,
    doc_id: str,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> List[Document]:
    """
    Creates chunked Documents from pasted study notes or raw text.
    """
    clean_title = (title or "Pasted Study Notes").strip()
    clean_text = (text or "").strip()
    if not clean_text:
        return []

    raw_doc = Document(
        page_content=clean_text,
        metadata={"source": clean_title, "page": 1, "_one_indexed": True},
    )
    return chunk_documents(
        [raw_doc],
        doc_id=doc_id,
        filename=clean_title,
        file_type="notes",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def load_url_document(
    url: str,
    doc_id: str,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> Tuple[str, List[Document]]:
    """
    Fetches an article/web page URL and extracts readable study content into chunks.
    Returns (page_title, chunked_documents).
    """
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Please provide a valid http:// or https:// URL.")

    req = urllib.request.Request(
        url.strip(),
        headers={"User-Agent": "StudyMetaAI/1.0 (Educational Document Assistant)"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        content_type = resp.headers.get("Content-Type", "")
        raw_bytes = resp.read(5 * 1024 * 1024)  # Cap at 5 MB

    html_text = raw_bytes.decode("utf-8", errors="replace")

    if "text/plain" in content_type or "text/markdown" in content_type:
        title = parsed.netloc + (parsed.path if parsed.path != "/" else "")
        text = html_text.strip()
    else:
        soup = BeautifulSoup(html_text, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
            tag.decompose()
        title_tag = soup.title.string.strip() if soup.title and soup.title.string else ""
        title = title_tag or parsed.netloc
        main = soup.find("main") or soup.find("article") or soup.body or soup
        lines = [line.strip() for line in main.get_text(separator="\n").splitlines()]
        text = "\n".join(line for line in lines if line)

    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        raise ValueError("Could not extract readable text from that URL.")

    raw_doc = Document(
        page_content=text,
        metadata={"source": title, "url": url.strip(), "page": 1, "_one_indexed": True},
    )
    chunks = chunk_documents(
        [raw_doc],
        doc_id=doc_id,
        filename=title[:80],
        file_type="url",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return title[:80], chunks


def _load_text_with_fallback(file_path: str) -> List[Document]:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return TextLoader(file_path, encoding=enc).load()
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8", b"", 0, 1, "Could not decode text file")


def _load_html(file_path: str) -> List[Document]:
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        soup = BeautifulSoup(f.read(), "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    lines = [line.strip() for line in soup.get_text(separator="\n").splitlines()]
    text = "\n".join(line for line in lines if line)
    return [Document(page_content=text, metadata={"page": 1, "_one_indexed": True})] if text else []


def _load_json(file_path: str) -> List[Document]:
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    pretty = json.dumps(data, indent=2, ensure_ascii=False)
    return [Document(page_content=pretty, metadata={"page": 1, "_one_indexed": True})]


def _load_pptx(file_path: str) -> List[Document]:
    """
    Extracts slide text directly from .pptx XML without heavy external dependencies.
    """
    documents: List[Document] = []
    with zipfile.ZipFile(file_path, "r") as zf:
        slide_names = sorted(
            [n for n in zf.namelist() if re.match(r"^ppt/slides/slide\d+\.xml$", n)],
            key=lambda s: int(re.search(r"slide(\d+)\.xml$", s).group(1)),
        )
        for slide_idx, slide_name in enumerate(slide_names, start=1):
            xml_bytes = zf.read(slide_name)
            root = ET.fromstring(xml_bytes)
            texts = [
                elem.text.strip()
                for elem in root.iter()
                if elem.tag.endswith("}t") and elem.text and elem.text.strip()
            ]
            if texts:
                documents.append(
                    Document(
                        page_content=f"Slide {slide_idx}:\n" + "\n".join(texts),
                        metadata={"page": slide_idx, "_one_indexed": True},
                    )
                )
    return documents


def _load_excel(file_path: str) -> List[Document]:
    """
    Loads Excel file using pandas and converts each sheet to Document sections.
    """
    documents: List[Document] = []
    filename = os.path.basename(file_path)

    xls = pd.ExcelFile(file_path)
    for sheet_idx, sheet_name in enumerate(xls.sheet_names, start=1):
        df = pd.read_excel(xls, sheet_name=sheet_name)
        text = f"Sheet: {sheet_name}\n\n" + df.to_string(index=False)
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "sheet": sheet_name,
                    "page": sheet_idx,
                    "_one_indexed": True,
                    "rows": len(df),
                    "columns": len(df.columns),
                },
            )
        )
    return documents
