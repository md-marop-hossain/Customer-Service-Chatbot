import os
import re
import io
import time
import orjson
import pickle
import numpy as np
import faiss
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
from functools import lru_cache
from typing import Optional, Dict, List, Tuple
from fastapi.responses import JSONResponse, FileResponse
import traceback
import tiktoken
import nest_asyncio
from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException
from pydantic import BaseModel
from openai import OpenAI

# NEW: lightweight, free search
from duckduckgo_search import DDGS

from settings import settings
from retriever import HybridRetriever, extract_page

# ---------- Env & Client ----------
from dotenv import load_dotenv
load_dotenv()

if settings.TESSDATA_PREFIX:
    os.environ["TESSDATA_PREFIX"] = settings.TESSDATA_PREFIX
if settings.TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD

client = OpenAI(api_key=settings.OPENAI_API_KEY)
nest_asyncio.apply()

# ---------- Globals (multi-collection) ----------
index_map: Dict[str, faiss.IndexFlatIP] = {}
chunks_map: Dict[str, List[str]] = {}
retriever_map: Dict[str, HybridRetriever] = {}
active_collection = "default"

# Track uploaded PDFs & filenames per collection for clickable citations
UPLOAD_DIR = getattr(settings, "UPLOAD_DIR", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
pdf_path_map: Dict[str, str] = {}          # {collection_id: absolute path}
pdf_name_map: Dict[str, str] = {}          # {collection_id: original filename}

# ---------- Embeddings ----------
ENC_EMB = tiktoken.encoding_for_model("text-embedding-3-large")


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
    return vectors / norms


def get_embeddings_safe(texts: List[str]) -> np.ndarray:
    texts = [t.strip() for t in texts if isinstance(t, str) and t.strip()]
    if not texts:
        return np.array([])
    try:
        resp = client.embeddings.create(model="text-embedding-3-large", input=texts)
        embs = np.vstack([np.array(d.embedding, dtype="float32") for d in resp.data])
        return _normalize(embs)
    except Exception as e:
        print("Embedding error:", e)
        return np.array([])


@lru_cache(maxsize=2048)
def cached_query_emb(query: str) -> np.ndarray:
    return get_embeddings_safe([query])


# ---------- Extraction ----------
PAGE_RE = re.compile(r"\[Page\s+(\d+)\]")


def clean_text(text: str) -> str:
    text = (text or "").replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_text_with_ocr_fallback(pdf_bytes: bytes, lang: str = "eng") -> Tuple[str, int]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    all_text = []
    for i, page in enumerate(doc):
        text = page.get_text("text") or ""
        text = clean_text(text)
        if len(text) < settings.OCR_THRESHOLD:
            pix = page.get_pixmap(dpi=300)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            try:
                text = pytesseract.image_to_string(img, lang=lang)
            except pytesseract.TesseractError:
                text = pytesseract.image_to_string(img, lang="eng")
            text = clean_text(text)
        if text:
            all_text.append(f"[Page {i + 1}] {text}")
    return "\n\n".join(all_text), len(doc)


# ---------- Chunking (page-preserving) ----------
PAGE_HEADER_RE = re.compile(r"\[Page\s+(\d+)\]\s*")


def token_len(s: str) -> int:
    return len(ENC_EMB.encode(s))


def sentence_split(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def split_by_pages(text: str) -> List[Tuple[int, str]]:
    parts = PAGE_HEADER_RE.split(text)
    result: List[Tuple[int, str]] = []
    it = iter(parts)
    _ = next(it, "")
    while True:
        pnum = next(it, None)
        if pnum is None:
            break
        body = next(it, "")
        try:
            page_no = int(pnum)
        except ValueError:
            continue
        result.append((page_no, body.strip()))
    return result


def page_chunks(page_no: int, page_text: str, max_tokens: int = 500) -> List[str]:
    sents = sentence_split(page_text)
    chunks: List[str] = []
    buf: List[str] = []
    cur_tokens = 0

    def flush_buf():
        nonlocal buf, cur_tokens
        if not buf:
            return
        body = " ".join(buf).strip()
        if body:
            chunks.append(f"[Page {page_no}] {body}")
        buf = []
        cur_tokens = 0

    for s in sents:
        s_tokens = token_len(s)
        if cur_tokens + s_tokens <= max_tokens:
            buf.append(s)
            cur_tokens += s_tokens
        else:
            flush_buf()
            if s_tokens > max_tokens:
                words = s.split()
                tmp: List[str] = []
                for w in words:
                    tmp.append(w)
                    if token_len(" ".join(tmp)) > max_tokens:
                        part = " ".join(tmp[:-1]).strip()
                        if part:
                            chunks.append(f"[Page {page_no}] {part}")
                        tmp = [w]
                if tmp:
                    chunks.append(f"[Page {page_no}] {' '.join(tmp)}")
            else:
                buf = [s]
                cur_tokens = s_tokens
    flush_buf()
    return chunks


def build_chunks(text: str) -> List[str]:
    all_chunks: List[str] = []
    for pno, ptext in split_by_pages(text):
        all_chunks.extend(page_chunks(pno, ptext))
    return all_chunks


# ---------- Indexing ----------
def build_faiss_and_store(chunks: List[str], index_dir: str) -> Tuple[faiss.IndexFlatIP, List[str]]:
    if not chunks:
        raise RuntimeError("No chunks to index")

    # Batch embeddings
    BATCH = 128
    embs_all: List[np.ndarray] = []
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i+BATCH]
        emb = get_embeddings_safe(batch)
        if emb.size == 0:
            raise RuntimeError("Failed to embed batch")
        embs_all.append(emb)
    embeddings = np.vstack(embs_all).astype("float32")

    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss_index.add(embeddings)

    os.makedirs(index_dir, exist_ok=True)
    faiss.write_index(faiss_index, os.path.join(index_dir, "faiss_index.idx"))
    with open(os.path.join(index_dir, "valid_chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)

    return faiss_index, chunks


# ---------- Retrieval & QA ----------
SYSTEM_RULES = (
    "You are a precise assistant. Prefer the PDF context when available. "
    "Use ONLY the provided context blocks (PDF and optional web). "
    "Always answer in this structured format:\n\n"
    "1) **Summary** — 2 to 3 sentences in plain English.\n"
    "2) **Key Points** — concise, numbered list of the main facts.\n"
    "3) **Details / Description** — short paragraphs or bullet notes expanding on the key points.\n"
    "4) **Citations** — show as footnotes ([1], [2]), which the server will render with page numbers or links.\n\n"
    "Rules:\n"
    "- Prefer numbers, dates, and concrete facts.\n"
    "- Avoid vague words or hedging.\n"
    "- Keep sentences short and clear.\n"
    "- English only.\n"
    "- If the answer is not present in any provided context, reply exactly: Not found in the document."
)



def _pages_from_chunks(chunks: List[str]) -> List[int]:
    pages = set()
    for ch in chunks:
        for p in PAGE_RE.findall(ch):
            try:
                pages.add(int(p))
            except ValueError:
                pass
    return sorted(pages)


def _pdf_display_name(cid: str) -> str:
    return pdf_name_map.get(cid) or "Source PDF"


def _pdf_link_for_page(cid: str, page: int) -> str:
    return f"/download/{cid}#page={page}"


# ---------- NEW: Web search helpers ----------
def web_search_snippets(query: str, max_results: int = 5, region: str = "wt-wt") -> List[Dict[str, str]]:
    """
    Use DuckDuckGo Search (free). Returns [{'title','href','body'}, ...].
    """
    results: List[Dict[str, str]] = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, region=region, safesearch="moderate", max_results=max_results):
                # r has keys: title, href, body
                if r and r.get("href") and r.get("title"):
                    results.append({"title": r.get("title", ""), "href": r.get("href", ""), "body": r.get("body", "")})
    except Exception as e:
        print("Web search error:", e)
    return results


def build_web_context(snips: List[Dict[str, str]]) -> Tuple[str, List[str]]:
    """
    Create a compact text block for the model and collect pretty footnotes.
    Returns (context_text, web_footnotes_markdown).
    """
    if not snips:
        return "", []
    lines = []
    notes = []
    for i, s in enumerate(snips, start=1):
        title = s["title"].strip()
        url = s["href"].strip()
        body = re.sub(r"\s+", " ", (s.get("body") or "")).strip()
        # Context line (short)
        lines.append(f"[WEB {i}] {title} — {body[:300]}")
        # Footnote (clickable)
        notes.append(f"[{i}] {title} — {url}")
    return "\n".join(lines), notes


def build_messages(pdf_context: str, query: str, web_context: str = ""):
    final_context = pdf_context
    if web_context:
        final_context = f"{pdf_context}\n\n-----\nExternal Context (web):\n{web_context}"
    return [
        {"role": "system", "content": SYSTEM_RULES},
        {"role": "user", "content": f"Context:\n{final_context}"},
        {"role": "user", "content": f"Question: {query}\nReturn the structured format above."},
    ]


def format_with_footnotes(structured_text: str, used_chunks: List[str], collection_id: str,
                          web_notes: Optional[List[str]] = None) -> str:
    if not structured_text or structured_text.strip().lower().startswith("not found"):
        return "Not found in the document"

    # PDF footnotes
    pages = _pages_from_chunks(used_chunks)
    pdf_section = ""
    if pages:
        name = _pdf_display_name(collection_id)
        pdf_notes = [f"[{i}] {name} — Page {p} — [link]({_pdf_link_for_page(collection_id, p)})"
                     for i, p in enumerate(pages, start=1)]
        pdf_section = "**Citations**\n" + "\n".join(pdf_notes)

    # WEB footnotes
    web_section = ""
    if web_notes:
        web_section = "**Web citations**\n" + "\n".join(web_notes)

    # Assemble, keeping your structured body intact
    blocks = [structured_text, "---"]
    if pdf_section:
        blocks.append(pdf_section)
    if web_section:
        if pdf_section:
            blocks.append("")  # spacing between groups
        blocks.append(web_section)
    return "\n\n".join(blocks).strip()


def search_similar_chunks(query: str, k: int, collection_id: str) -> Tuple[List[str], List[float]]:
    idx = index_map.get(collection_id)
    chunks = chunks_map.get(collection_id, [])
    if idx is None or not chunks:
        return [], []
    embs = cached_query_emb(query)
    if embs.size == 0:
        return [], []
    D, I = idx.search(embs.astype("float32"), k)
    ids = [i for i in I[0] if 0 <= i < len(chunks)]
    hits = [chunks[i] for i in ids]
    sims = [float(D[0][j]) for j in range(len(ids))]
    return hits, sims


def generate_answer_from_context(query: str, context_chunks: List[str], collection_id: str,
                                 use_web: bool = False) -> str:
    # Optional web context
    web_ctx = ""
    web_notes: List[str] = []
    if use_web:
        snips = web_search_snippets(query, max_results=5)
        web_ctx, web_notes = build_web_context(snips)

    # If no PDF context but web is enabled, allow web-only answers
    if not context_chunks and not web_ctx:
        return "Not found in the document"
    pdf_context = "\n\n".join(context_chunks)

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=build_messages(pdf_context, query, web_context=web_ctx),
            temperature=0.2,
            top_p=1.0,
            max_tokens=700,
            frequency_penalty=0,
            presence_penalty=0,
        )
        raw_structured = response.choices[0].message.content.strip()
        return format_with_footnotes(raw_structured, context_chunks, collection_id, web_notes=web_notes)
    except Exception as e:
        print("Chat error:", e)
        return "Not found in the document"


# ---------- Security ----------
def require_api_key(x_api_key: Optional[str]):
    if settings.RAG_API_KEY and x_api_key != settings.RAG_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


# ---------- Memory ----------
conversation_memory: Dict[str, List[Dict[str, str]]] = {}
FOLLOW_UP_HINTS = ("what about", "then", "this", "that")


def build_disambiguated_query(session_id: str, current_q: str) -> str:
    history = conversation_memory.get(session_id, [])
    if not history:
        return current_q
    q_lower = current_q.strip().lower()
    if any(hint in q_lower for hint in FOLLOW_UP_HINTS) or len(current_q.split()) <= 4:
        recent = "\n".join(h["q"] for h in history[-2:])
        return f"Previous:\n{recent}\nCurrent:\n{current_q}"
    return current_q


# ---------- FastAPI ----------
app = FastAPI()


class Query(BaseModel):
    question: str
    session_id: Optional[str] = None
    collection_id: Optional[str] = None
    use_web: Optional[bool] = False  # NEW


@app.get("/")
def root():
    return {"status": "RAG API Running", "endpoints": ["/healthz", "/status", "/download/{collection_id}",
                                                       "/ingest", "/ask", "/evaluate", "/chat"]}


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/status")
def status():
    try:
        cm = globals().get("chunks_map", {})
        active = globals().get("active_collection", "default")
        collections = {}
        if isinstance(cm, dict):
            for cid, ch in cm.items():
                try:
                    n = len(ch) if ch is not None else 0
                except Exception:
                    n = 0
                collections[cid] = {"chunks": int(n), "pdf": pdf_name_map.get(cid)}
        has_index = any(v["chunks"] > 0 for v in collections.values())
        return {"ok": True, "has_index": bool(has_index), "collections": collections, "active": active}
    except Exception as e:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "trace": traceback.format_exc()[-2000:]})


@app.get("/download/{collection_id}")
def download_pdf(collection_id: str, x_api_key: Optional[str] = Header(default=None)):
    require_api_key(x_api_key)
    path = pdf_path_map.get(collection_id)
    if not path or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="PDF not found for this collection")
    filename = pdf_name_map.get(collection_id) or f"{collection_id}.pdf"
    return FileResponse(path, media_type="application/pdf", filename=filename)


@app.post("/ingest")
async def ingest(
    file: UploadFile = File(None),
    lang: str = Form("eng"),
    collection_id: str = Form("default"),
    x_api_key: Optional[str] = Header(default=None),
):
    require_api_key(x_api_key)
    if file is None:
        return {"ok": False, "error": "No file uploaded"}

    steps = []
    t_start = time.time()

    # Step: receive & save PDF to disk (enables clickable citations)
    t0 = time.time()
    pdf_bytes = await file.read()
    dest_path = os.path.join(UPLOAD_DIR, f"{collection_id}.pdf")
    with open(dest_path, "wb") as f:
        f.write(pdf_bytes)
    pdf_path_map[collection_id] = os.path.abspath(dest_path)
    pdf_name_map[collection_id] = file.filename
    steps.append({"step": "received_file", "ms": round((time.time() - t0) * 1000, 2)})

    # Step: extract
    t1 = time.time()
    text, total_pages = extract_text_with_ocr_fallback(pdf_bytes, lang=lang)
    steps.append({"step": "extracted", "pages": total_pages, "ms": round((time.time() - t1) * 1000, 2)})

    # Step: chunk
    t2 = time.time()
    chunks = build_chunks(text)
    steps.append({"step": "chunked", "chunks": len(chunks), "ms": round((time.time() - t2) * 1000, 2)})

    # Step: embed + index
    t3 = time.time()
    index_dir = os.path.join(settings.INDEX_DIR, collection_id)
    new_index, new_chunks = build_faiss_and_store(chunks, index_dir)
    steps.append({"step": "embedded_indexed", "chunks": len(new_chunks), "ms": round((time.time() - t3) * 1000, 2)})

    # Hot-reload maps
    index_map[collection_id] = new_index
    chunks_map[collection_id] = new_chunks

    # Build hybrid retriever
    def dense(q: str, k: int):
        return search_similar_chunks(q, k=k, collection_id=collection_id)

    retriever_map[collection_id] = HybridRetriever(
        dense_search_fn=dense,
        chunks=new_chunks,
        k_faiss=settings.K_FAISS,
        k_bm25=settings.K_BM25,
        k_merged=settings.K_MERGED,
        alpha_dense=settings.FUSION_ALPHA,
        cross_encoder_model=None,
    )

    global active_collection
    active_collection = collection_id

    total_ms = round((time.time() - t_start) * 1000, 2)

    return {
        "ok": True,
        "filename": file.filename,
        "pages": total_pages,
        "num_chunks": len(new_chunks),
        "collection_id": collection_id,
        "steps": steps,
        "total_ms": total_ms,
    }


@app.post("/ask")
def ask_rag(data: Query, x_api_key: Optional[str] = Header(default=None)):
    require_api_key(x_api_key)
    cid = data.collection_id or active_collection
    hr = retriever_map.get(cid)
    if hr is None:
        # If no index but web is enabled, fall back to web-only
        if data.use_web:
            answer = generate_answer_from_context(data.question, [], cid, use_web=True)
            return {"question": data.question, "answer": answer, "top_chunks": []}
        return {"question": data.question, "answer": "Not found in the document — no index loaded.", "top_chunks": []}

    # Confidence gate
    dense_chunks, dense_sims = search_similar_chunks(data.question, k=5, collection_id=cid)
    if (not dense_sims or max(dense_sims) < settings.CONF_MIN) and not data.use_web:
        return {"question": data.question, "answer": "Not found in the document. Try specifying a section or keyword.", "top_chunks": []}

    top_chunks, meta = hr.search(data.question, k_prompt=settings.K_PROMPT)
    answer = generate_answer_from_context(data.question, top_chunks, cid, use_web=bool(data.use_web))
    return {"question": data.question, "answer": answer, "top_chunks": top_chunks, "meta": meta}


@app.post("/evaluate")
def evaluate_rag(data: Query, x_api_key: Optional[str] = Header(default=None)):
    require_api_key(x_api_key)
    cid = data.collection_id or active_collection
    dense_chunks, dense_sims = search_similar_chunks(data.question, k=settings.K_FAISS, collection_id=cid)
    avg = float(np.mean(dense_sims)) if dense_sims else 0.0
    answer = generate_answer_from_context(data.question, dense_chunks[: settings.K_PROMPT], cid, use_web=bool(data.use_web))
    return {
        "question": data.question,
        "answer": answer,
        "cosine_similarity": {"average": round(avg, 4), "scores": [round(s, 4) for s in dense_sims]},
        "groundedness_check": "(Use judge model here if desired)",
    }


@app.post("/chat")
def chat_rag(data: Query, x_api_key: Optional[str] = Header(default=None)):
    require_api_key(x_api_key)
    session = data.session_id or "default"
    cid = data.collection_id or active_collection
    history = conversation_memory.get(session, [])

    q_lower = data.question.lower().strip()
    if "previous question" in q_lower:
        if history:
            prev_q = history[-1]["q"]
            answer = f"Your previous question was: \"{prev_q}\""
        else:
            answer = "You haven't asked any previous questions yet."
        history.append({"q": data.question, "a": answer})
        conversation_memory[session] = history[-10:]
        return {"question": data.question, "answer": answer, "top_chunks": [], "history": conversation_memory[session]}

    if "previous answer" in q_lower:
        if history:
            prev_a = history[-1]["a"]
            answer = f"My previous answer was: \"{prev_a}\""
        else:
            answer = "I haven't given any answers yet."
        history.append({"q": data.question, "a": answer})
        conversation_memory[session] = history[-10:]
        return {"question": data.question, "answer": answer, "top_chunks": [], "history": conversation_memory[session]}

    # Confidence gate
    dense_chunks, dense_sims = search_similar_chunks(data.question, k=5, collection_id=cid)
    if (not dense_sims or max(dense_sims) < settings.CONF_MIN) and not data.use_web:
        answer = "Not found in the document. Try specifying a section or keyword."
        history.append({"q": data.question, "a": answer})
        conversation_memory[session] = history[-10:]
        return {"question": data.question, "answer": answer, "top_chunks": [], "history": conversation_memory[session]}

    # Hybrid retrieval
    hr = retriever_map.get(cid)
    if hr is None:
        def dense(q: str, k: int):
            return search_similar_chunks(q, k=k, collection_id=cid)
        hr = HybridRetriever(dense_search_fn=dense, chunks=chunks_map.get(cid, []))
        retriever_map[cid] = hr

    top_chunks, meta = hr.search(data.question, k_prompt=settings.K_PROMPT)
    answer = generate_answer_from_context(data.question, top_chunks, cid, use_web=bool(data.use_web))

    # Snippet highlights (insert before citations if present)
    snips = []
    for c in top_chunks[:3]:
        p = extract_page(c)
        clean = re.sub(r"^\[Page\s+\d+\]\s*", "", c)[:180].strip()
        if clean:
            snips.append(f"- {clean} (Page {p})" if p else f"- {clean}")

    if snips and answer != "Not found in the document":
        marker = "\n\n---\n**Citations**"
        if marker in answer:
            head, tail = answer.split(marker, 1)
            answer = head + "\n\n**Details/Examples (from context):**\n" + "\n".join(snips) + marker + tail
        else:
            answer = f"{answer}\n\n**Details/Examples (from context):**\n" + "\n".join(snips)

    # Memory & logs
    history.append({"q": data.question, "a": answer})
    conversation_memory[session] = history[-10:]

    log = orjson.dumps({
        "event": "chat_answer",
        "collection": cid,
        "q": data.question,
        "pages": meta.get("top_pages") if isinstance(meta, dict) else None,
        "fused": meta.get("fused_count") if isinstance(meta, dict) else None,
        "use_web": bool(data.use_web),
    }).decode()
    print(log)

    return {"question": data.question, "answer": answer, "top_chunks": top_chunks, "meta": meta, "history": conversation_memory[session]}
