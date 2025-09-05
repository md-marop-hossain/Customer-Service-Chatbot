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

from settings import settings
from retriever import HybridRetriever, extract_page

from dotenv import load_dotenv
load_dotenv()

# --- Optional Tesseract settings ---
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

# Track uploaded PDFs & filenames per collection
UPLOAD_DIR = getattr(settings, "UPLOAD_DIR", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
pdf_path_map: Dict[str, str] = {}
pdf_name_map: Dict[str, str] = {}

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
        buf.clear()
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

    BATCH = 128
    embs_all: List[np.ndarray] = []
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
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
    "You are a precise assistant. Use ONLY the provided PDF context. "
    "Write the answer using exactly these section headings (each on its own line):\n"
    "Summary\nKey Points\nDetails / Description\nCitations\n\n"
    "Content rules:\n"
    "- Summary: 2–3 sentences, plain English.\n"
    "- Key Points: numbered list (1., 2., 3.) with short lines.\n"
    "- Details / Description: 1–3 short bullets or one short paragraph.\n"
    "- Citations: reference page numbers as [1], [2], etc. Do not invent links.\n"
    "If the answer is not in the context, reply exactly: Not found in the document."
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


def build_messages(context: str, query: str):
    return [
        {"role": "system", "content": SYSTEM_RULES},
        {"role": "user", "content": f"Context:\n{context}"},
        {"role": "user", "content": f"Question: {query}\nReturn ONLY the 4 sections above, with content beneath each."},
    ]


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


# --------- Formatting: parse & rebuild sections cleanly ---------
# Accept headings with/without ** and varying spaces/case.
HDR_SUM = re.compile(r"^\s*\**\s*summary\s*\**\s*$", re.IGNORECASE | re.MULTILINE)
HDR_KP = re.compile(r"^\s*\**\s*key\s*points\s*\**\s*$", re.IGNORECASE | re.MULTILINE)
HDR_DET = re.compile(r"^\s*\**\s*details\s*/\s*description\s*\**\s*$", re.IGNORECASE | re.MULTILINE)
HDR_CIT = re.compile(r"^\s*\**\s*citations\s*\**\s*$", re.IGNORECASE | re.MULTILINE)

def _section_spans(text: str) -> Dict[str, Tuple[int, int]]:
    """
    Find start/end spans for each section. Returns dict of
    {name: (content_start_idx, content_end_idx)} with names in ['summary','kps','details','cites'].
    """
    # Normalize newlines
    t = "\n" + text.strip() + "\n"

    # Find heading starts
    marks = []
    for name, rx in (("summary", HDR_SUM), ("kps", HDR_KP), ("details", HDR_DET), ("cites", HDR_CIT)):
        m = rx.search(t)
        if m:
            # content starts after heading line end
            content_start = m.end()
            marks.append((m.start(), name, content_start))
    if not marks:
        return {}

    # Sort by heading position and compute end bounds
    marks.sort(key=lambda x: x[0])
    spans: Dict[str, Tuple[int, int]] = {}
    for i, (_, name, start) in enumerate(marks):
        end = len(t)
        if i + 1 < len(marks):
            end = marks[i + 1][0]
        spans[name] = (start, end)

    # Map back to original text indices (remove our prefixed/suffixed newline)
    # But we will slice from t and strip later, so we can just return spans on t
    spans["_text"] = t  # carry t along
    return spans

def _extract(text: str, spans: Dict[str, Tuple[int, int]], key: str) -> str:
    t = spans.get("_text", "")
    if key not in spans:
        return ""
    s, e = spans[key]
    return t[s:e].strip()

def _listify_numbered(raw: str) -> List[str]:
    """
    Convert any run-on '1. ... 2. ...' into a clean list: ['1. ...','2. ...',...]
    Falls back to sentence split if no explicit numbering.
    """
    if not raw:
        return []
    # Normalize spaces
    raw = re.sub(r"[ \t]+", " ", raw.strip())
    # Ensure each 'n.' starts on its own line (without breaking years like 2025.)
    tmp = re.sub(r"(?<!\n)(?<!\d)(\d{1,2}\.\s+)", r"\n\1", raw)
    items = []
    for m in re.finditer(r"^\s*(\d{1,2}\.\s+)(.+?)(?=(?:\n\s*\d{1,2}\.\s+)|\Z)", tmp, flags=re.S | re.M):
        head, body = m.group(1), m.group(2).strip()
        # Collapse any accidental mid-sentence newlines
        body = re.sub(r"\s*\n\s*", " ", body)
        items.append(f"{head}{body}")
    if items:
        return items
    # Fallback: split into up to 5 short sentences as bullets
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw) if s.strip()]
    return [f"{i+1}. {s}" for i, s in enumerate(sents[:5])]

def _fallback_details_from_chunks(top_chunks: List[str]) -> str:
    parts = []
    for c in top_chunks[:2]:
        p = extract_page(c)
        clean = re.sub(r"^\[Page\s+\d+\]\s*", "", c).strip()
        if clean:
            parts.append(clean)
    if not parts:
        return "Additional context not available."
    text = " ".join(parts)
    # keep it short
    return (text[:450] + "…") if len(text) > 450 else text

def _compose_markdown(summary: str, keypoints: List[str], details: str, pages: List[int]) -> str:
    out = []
    out.append(f"**Summary** — {summary.strip()}" if summary else "**Summary** —")
    out.append("")  # blank line before Key Points
    out.append("**Key Points**")
    if keypoints:
        out.extend(keypoints)
    else:
        out.append("1. (no key points extracted)")
    out.append("")
    out.append(f"**Details / Description** — {details.strip()}" if details else "**Details / Description** —")
    out.append("")
    cites = " ".join(f"[{i}]" for i, _ in enumerate(pages, start=1)) if pages else ""
    out.append(f"**Citations** — {cites}".rstrip())
    return "\n".join(out).strip()

def format_for_ui(raw_structured: str, used_chunks: List[str]) -> str:
    """
    Parse the model's sections and rebuild clean Markdown with proper line breaks and numbering.
    Also prevents the extra 'Citations [1] For Task …' block from ever appearing.
    """
    if not raw_structured or raw_structured.strip().lower().startswith("not found"):
        return "Not found in the document"

    # Remove any trailing auto-added citation block that sometimes appears
    raw_structured = re.sub(r"\n-{2,}\nCitations\s*\[[\s\S]+$", "", raw_structured, flags=re.IGNORECASE)

    spans = _section_spans(raw_structured)
    if not spans:
        # If parsing failed, just return the original text (safe fallback)
        return raw_structured.strip()

    summary = _extract(raw_structured, spans, "summary")
    kps_raw = _extract(raw_structured, spans, "kps")
    details = _extract(raw_structured, spans, "details")
    # We ignore the model's 'citations' content and compute pages from used_chunks

    # Clean up 'Summary' extraneous guidance if model echoed instructions
    summary = re.sub(r"^\s*-\s*", "", summary.strip())
    summary = re.sub(r"^(?:2-3|2 to 3).+?sentences[.:]\s*", "", summary, flags=re.I)

    # Key points -> numbered list on separate lines
    keypoints = _listify_numbered(kps_raw)

    # Details fallback if 'Not applicable'
    if re.search(r"^\s*(N/?A|Not applicable)\s*\.?$", details or "", flags=re.I):
        details = _fallback_details_from_chunks(used_chunks)

    pages = _pages_from_chunks(used_chunks)
    return _compose_markdown(summary, keypoints, details, pages)


def generate_answer_from_context(query: str, context_chunks: List[str], collection_id: str) -> str:
    if not context_chunks:
        return "Not found in the document"
    context = "\n\n".join(context_chunks)
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=build_messages(context, query),
            temperature=0.2,
            top_p=1.0,
            max_tokens=700,
            frequency_penalty=0,
            presence_penalty=0,
        )
        raw_structured = response.choices[0].message.content.strip()
        return format_for_ui(raw_structured, context_chunks)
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


# ---------- FastAPI ----------
app = FastAPI()


class Query(BaseModel):
    question: str
    session_id: Optional[str] = None
    collection_id: Optional[str] = None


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

    # Step: receive & save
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

    # Build retriever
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
        return {"question": data.question, "answer": "Not found in the document — no index loaded.", "top_chunks": []}

    dense_chunks, dense_sims = search_similar_chunks(data.question, k=5, collection_id=cid)
    if not dense_sims or max(dense_sims) < settings.CONF_MIN:
        return {"question": data.question, "answer": "Not found in the document. Try specifying a section or keyword.", "top_chunks": []}

    top_chunks, meta = hr.search(data.question, k_prompt=settings.K_PROMPT)
    answer = generate_answer_from_context(data.question, top_chunks, cid)
    return {"question": data.question, "answer": answer, "top_chunks": top_chunks, "meta": meta}


@app.post("/evaluate")
def evaluate_rag(data: Query, x_api_key: Optional[str] = Header(default=None)):
    require_api_key(x_api_key)
    cid = data.collection_id or active_collection
    dense_chunks, dense_sims = search_similar_chunks(data.question, k=settings.K_FAISS, collection_id=cid)
    avg = float(np.mean(dense_sims)) if dense_sims else 0.0
    answer = generate_answer_from_context(data.question, dense_chunks[: settings.K_PROMPT], cid)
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

    dense_chunks, dense_sims = search_similar_chunks(data.question, k=5, collection_id=cid)
    if not dense_sims or max(dense_sims) < settings.CONF_MIN:
        answer = "Not found in the document. Try specifying a section or keyword."
        history.append({"q": data.question, "a": answer})
        conversation_memory[session] = history[-10:]
        return {"question": data.question, "answer": answer, "top_chunks": [], "history": conversation_memory[session]}

    hr = retriever_map.get(cid)
    if hr is None:
        def dense(q: str, k: int):
            return search_similar_chunks(q, k=k, collection_id=cid)
        hr = HybridRetriever(dense_search_fn=dense, chunks=chunks_map.get(cid, []))
        retriever_map[cid] = hr

    top_chunks, meta = hr.search(data.question, k_prompt=settings.K_PROMPT)
    answer = generate_answer_from_context(data.question, top_chunks, cid)

    history.append({"q": data.question, "a": answer})
    conversation_memory[session] = history[-10:]

    log = orjson.dumps({
        "event": "chat_answer",
        "collection": cid,
        "q": data.question,
        "pages": meta.get("top_pages") if isinstance(meta, dict) else None,
        "fused": meta.get("fused_count") if isinstance(meta, dict) else None,
    }).decode()
    print(log)

    return {"question": data.question, "answer": answer, "top_chunks": top_chunks, "meta": meta, "history": conversation_memory[session]}
