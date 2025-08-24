# rag_ui.py — Advanced UI with dark/light theme, ingest step progress,
# editable question, robust backend status, auto-clear input, and optional web search
import os
import time
import uuid
from datetime import datetime

import requests
import streamlit as st

API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000")

# Generic project name since you upload many PDF types
st.set_page_config(page_title="Document QA Chatbot (RAG + Web optional)", page_icon="🧠", layout="wide")

# ----------------- Theme -----------------
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

def theme_css(mode: str) -> str:
    if mode == "light":
        return """
        <style>
        :root { --bg:#f7f9fc; --panel:#ffffff; --accent:#2a8241; --text:#0b0f14; --muted:#52667c; --border:#dbe3ec; }
        body { background: var(--bg); }
        .block-container { padding-top: 1.5rem; }
        .header-row { display:flex; align-items:center; gap:12px; flex-wrap:wrap; justify-content:space-between; }
        .title { margin:0;color:var(--text) }
        .badge { background:var(--panel); color:var(--muted); padding:4px 10px; border-radius:10px; font-size:12px; border:1px solid var(--border); white-space:nowrap; }
        .subtitle { color:var(--muted); font-size:14px; margin:6px 0 0; }
        .card { background:var(--panel); border:1px solid var(--border); border-radius:16px; padding:16px; }
        .chat-message { padding:12px 14px; margin:8px 0; border-radius:14px; max-width:80%; font-size:16px; line-height:1.45; }
        .user-message { background-color: var(--accent); color:#ffffff; text-align:right; margin-left:auto; }
        .bot-message { background-color:#f2f6fb; border:1px solid var(--border); color:var(--text); text-align:left; margin-right:auto; }
        .timestamp { font-size:12px; color:var(--muted); margin-top:4px; }
        .hint { font-size:12px; color:var(--muted); margin-top:6px; }
        .step { display:flex; align-items:center; gap:8px; margin:6px 0; }
        .ok { color: var(--accent); }
        .pending { color: var(--muted); }
        </style>
        """
    else:
        return """
        <style>
        :root { --bg:#0b0f14; --panel:#11161c; --accent:#2a8241; --text:#e7eef7; --muted:#8aa0b8; --border:#1c2631; }
        body { background: var(--bg); }
        .block-container { padding-top: 1.5rem; }
        .header-row { display:flex; align-items:center; gap:12px; flex-wrap:wrap; justify-content:space-between; }
        .title { margin:0;color:var(--text) }
        .badge { background:var(--panel); color:var(--muted); padding:4px 10px; border-radius:10px; font-size:12px; border:1px solid var(--border); white-space:nowrap; }
        .subtitle { color:var(--muted); font-size:14px; margin:6px 0 0; }
        .card { background:var(--panel); border:1px solid var(--border); border-radius:16px; padding:16px; }
        .chat-message { padding:12px 14px; margin:8px 0; border-radius:14px; max-width:80%; font-size:16px; line-height:1.45; }
        .user-message { background-color: var(--accent); color:#ffffff; text-align:right; margin-left:auto; }
        .bot-message { background-color:#0e131a; border:1px solid var(--border); color:var(--text); text-align:left; margin-right:auto; }
        .timestamp { font-size:12px; color:var(--muted); margin-top:4px; }
        .hint { font-size:12px; color:var(--muted); margin-top:6px; }
        .step { display:flex; align-items:center; gap:8px; margin:6px 0; }
        .ok { color: var(--accent); }
        .pending { color: var(--muted); }
        </style>
        """

st.markdown(theme_css(st.session_state.theme), unsafe_allow_html=True)

# ----------------- Header -----------------
st.markdown(
    """
    <div class="header-row">
        <h2 class="title">Document QA Chatbot</h2>
        <span class="badge">Grounded answers with page & web citations</span>
    </div>
    <p class="subtitle">Upload any PDF, index it, and ask questions. Enable web search if you want the answer to include current, external context.</p>
    """,
    unsafe_allow_html=True,
)

# ----------------- Session -----------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "indexed" not in st.session_state:
    st.session_state.indexed = False
if "collection_id" not in st.session_state:
    st.session_state.collection_id = "default"
if "api_key" not in st.session_state:
    st.session_state.api_key = ""
if "use_web" not in st.session_state:
    st.session_state.use_web = False

# ----------------- Helpers -----------------
def headers_with_key() -> dict:
    return {"X-API-Key": st.session_state.api_key} if st.session_state.api_key else {}

def safe_get_json(url: str, headers: dict | None = None, timeout: int = 10):
    try:
        resp = requests.get(url, headers=headers or {}, timeout=timeout)
        if resp.ok:
            try:
                return True, resp.json(), resp.status_code, resp.text[:200]
            except ValueError:
                return False, None, resp.status_code, f"Non-JSON body: {resp.text[:200]}"
        return False, None, resp.status_code, resp.text[:200]
    except requests.exceptions.RequestException as e:
        return False, None, None, str(e)

# ----------------- Sidebar -----------------
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    theme_choice = st.radio(
        "Theme", ["dark", "light"],
        index=0 if st.session_state.theme == "dark" else 1,
        horizontal=True
    )
    if theme_choice != st.session_state.theme:
        st.session_state.theme = theme_choice
        st.rerun()

    st.markdown("### 🔐 Security")
    st.session_state.api_key = st.text_input(
        "API key (optional)", type="password", value=st.session_state.api_key
    )

    st.markdown("### 🗂️ Collection")
    st.session_state.collection_id = st.text_input(
        "Collection ID", value=st.session_state.collection_id,
        help="Give each dataset a name (e.g., 'policy-2025', 'handbook', 'contracts')."
    )

    st.markdown("### 🌐 Retrieval options")
    st.session_state.use_web = st.checkbox(
        "Enable web search (augment PDF with external context)", value=st.session_state.use_web
    )

    st.markdown("### 📄 Document Ingestion")
    uploaded = st.file_uploader(
        "Upload a PDF", type=["pdf"],
        help="We will extract text (OCR if needed) and build a vector index."
    )
    lang = st.selectbox("OCR language", ["eng"], index=0)

    start_ingest = st.button("Start Ingestion", use_container_width=True, disabled=(uploaded is None))
    if start_ingest and uploaded is not None:
        with st.spinner("Uploading and indexing…"):
            files = {"file": (uploaded.name, uploaded.getvalue(), "application/pdf")}
            data = {"lang": lang, "collection_id": st.session_state.collection_id}
            progress = st.progress(5, text="Uploading file…")
            try:
                res = requests.post(
                    f"{API_URL}/ingest",
                    files=files,
                    data=data,
                    headers=headers_with_key(),
                    timeout=1800,
                )
            except requests.exceptions.RequestException as e:
                progress.empty()
                st.error(f"❌ Upload failed: {e}")
            else:
                progress.progress(20, text="Processing on server…")
                if res.status_code == 200 and res.headers.get("content-type", "").startswith("application/json"):
                    payload = res.json()
                    if payload.get("ok"):
                        st.session_state.indexed = True
                        steps = payload.get("steps", [])
                        pct_map = {"received_file": 30, "extracted": 55, "chunked": 75, "embedded_indexed": 100}
                        for s in steps:
                            pct = pct_map.get(s.get("step"), 50)
                            label = s.get("step", "").replace("_", " ").title()
                            extras = []
                            if s.get("pages") is not None:
                                extras.append(f"pages: {s['pages']}")
                            if s.get("chunks") is not None:
                                extras.append(f"chunks: {s['chunks']}")
                            extra_str = (" — " + " • ".join(extras)) if extras else ""
                            progress.progress(pct, text=f"{label}{extra_str} — {s.get('ms')} ms")
                            st.markdown(
                                f"<div class='step'><span class='ok'>✔</span> <b>{label}</b>{extra_str} — {s.get('ms')} ms</div>",
                                unsafe_allow_html=True,
                            )
                            time.sleep(0.05)
                        progress.empty()
                        st.success(
                            f"Indexed: {payload.get('filename')} • pages: {payload.get('pages')} • "
                            f"chunks: {payload.get('num_chunks')} • in {payload.get('total_ms')} ms"
                        )
                    else:
                        progress.empty()
                        st.error(f"❌ Ingestion failed: {payload}")
                else:
                    progress.empty()
                    st.error(f"❌ Ingestion failed (code {res.status_code}). {res.text[:200]}")

    st.markdown("---")
    if st.button("🔄 Check Status", use_container_width=True):
        ok, data, code, detail = safe_get_json(f"{API_URL}/status", headers_with_key())
        if ok:
            st.success(data)
        else:
            st.error(f"Status error (code {code}). {detail}")

    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ----------------- Chat Panel -----------------
left, right = st.columns([0.68, 0.32], gap="large")

with left:
    st.markdown("### 💬 Chat")

    # History
    for i, msg in enumerate(st.session_state.messages):
        alignment = "user-message" if msg["role"] == "user" else "bot-message"
        st.markdown(
            f"""
            <div class="chat-message {alignment}">
                {msg['content']}
                <div class="timestamp">{msg['time']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Edit & resend for user messages
        if msg["role"] == "user":
            with st.expander("✏️ Edit & resend"):
                edited = st.text_area("Edit your question", value=msg["content"], key=f"edit_{i}")
                if st.button("Resend", key=f"resend_{i}"):
                    st.session_state.messages.append(
                        {"role": "user", "content": edited, "time": datetime.now().strftime("%H:%M")}
                    )
                    with st.spinner("Bot is typing…"):
                        try:
                            res = requests.post(
                                f"{API_URL}/chat",
                                json={
                                    "question": edited,
                                    "session_id": st.session_state.session_id,
                                    "collection_id": st.session_state.collection_id,
                                    "use_web": bool(st.session_state.use_web),
                                },
                                headers=headers_with_key(),
                                timeout=120,
                            )
                        except requests.exceptions.RequestException:
                            st.session_state.messages.append(
                                {"role": "bot", "content": "❌ Backend unreachable.", "time": datetime.now().strftime("%H:%M")}
                            )
                        else:
                            if res.ok and res.headers.get("content-type", "").startswith("application/json"):
                                data = res.json()
                                st.session_state.messages.append(
                                    {"role": "bot", "content": data.get("answer", "(no answer)"), "time": datetime.now().strftime("%H:%M")}
                                )
                            else:
                                st.session_state.messages.append(
                                    {"role": "bot", "content": f"❌ Error fetching response (code {res.status_code}).", "time": datetime.now().strftime("%H:%M")}
                                )
                    st.rerun()

    # Input row — form clears field automatically on submit
    with st.form("chat_form", clear_on_submit=True):
        qcol, bcol = st.columns([0.85, 0.15])
        question = qcol.text_input("Type your message…", key="chat_input", placeholder="Ask a question")
        submitted = bcol.form_submit_button("Send", use_container_width=True, disabled=not (st.session_state.indexed or st.session_state.use_web))

    if not st.session_state.indexed and not st.session_state.use_web:
        st.markdown("<div class='hint'>⬆️ Upload a PDF or enable web search to chat.</div>", unsafe_allow_html=True)

    if submitted and question.strip():
        st.session_state.messages.append(
            {"role": "user", "content": question, "time": datetime.now().strftime("%H:%M")}
        )
        with st.spinner("Bot is typing…"):
            try:
                res = requests.post(
                    f"{API_URL}/chat",
                    json={
                        "question": question,
                        "session_id": st.session_state.session_id,
                        "collection_id": st.session_state.collection_id,
                        "use_web": bool(st.session_state.use_web),
                    },
                    headers=headers_with_key(),
                    timeout=120,
                )
            except requests.exceptions.RequestException:
                st.session_state.messages.append(
                    {"role": "bot", "content": "❌ Backend unreachable.", "time": datetime.now().strftime("%H:%M")}
                )
            else:
                if res.ok and res.headers.get("content-type", "").startswith("application/json"):
                    data = res.json()
                    st.session_state.messages.append(
                        {"role": "bot", "content": data.get("answer", "(no answer)"), "time": datetime.now().strftime("%H:%M")}
                    )
                else:
                    st.session_state.messages.append(
                        {"role": "bot", "content": f"❌ Error fetching response (code {res.status_code}).", "time": datetime.now().strftime("%H:%M")}
                    )
        st.rerun()

with right:
    st.markdown("### 📊 Status & Info")
    ok, data, code, detail = safe_get_json(f"{API_URL}/status", headers_with_key())
    if ok and isinstance(data, dict):
        st.metric("Any index loaded", data.get("has_index"))
        st.write(data.get("collections", {}))
        st.caption(f"Active: {data.get('active')}")
        st.caption(f"Web search enabled: {st.session_state.use_web}")
    else:
        st.info(f"Backend status unavailable. {detail}")

    st.markdown("---")
    st.markdown("**Tips**")
    st.write("• Ask specific questions, e.g., ‘What is the reimbursement limit?’")
    st.write("• Use follow-ups like ‘What about travel?’ to reference history.")
