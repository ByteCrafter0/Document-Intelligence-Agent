import hashlib
import os
import tempfile

import streamlit as st

st.set_page_config(page_title="Document Assistant", page_icon="📄", layout="centered")

# Soft, muted styling (no bright colors)
st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .block-container {padding-top: 2rem; max-width: 780px;}
    h1, h2, h3 {font-weight: 600; color: #2E2E2E;}
    section[data-testid="stSidebar"] {border-right: 1px solid #DAD8D2;}
    .stApp, .stApp p, .stApp li, .stApp span, .stApp label, .stApp h1, .stApp h2, .stApp h3 {
        color: #1F1F1F;
    }
    .stChatMessage {
        background: #FFFFFF !important; border: 1px solid #D5D3CC; border-radius: 10px;
        padding: 0.75rem 1rem;
    }
    .stChatMessage p, .stChatMessage li, .stChatMessage span, .stChatMessage div,
    .stChatMessage code {
        color: #1F1F1F !important; font-size: 1rem; line-height: 1.6;
    }
    [data-testid="stChatInput"] textarea {
        color: #1F1F1F !important; background: #FFFFFF !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {color: #6B6B66 !important;}
    section[data-testid="stSidebar"] * {color: #1F1F1F;}
    .muted {color: #5A5A55 !important; font-size: 0.9rem;}
    .pill {
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        background: #E3E1DB; color: #4A4A46; font-size: 0.8rem;
    }
    div.stButton > button {
        background: #FFFFFF; color: #3A3A37; border: 1px solid #C9C7C0; border-radius: 8px;
    }
    div.stButton > button:hover {border-color: #5B6770; color: #5B6770;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading models...")
def load_backend():
    import backend
    return backend


backend = load_backend()

# ---------- session state ----------
ss = st.session_state
ss.setdefault("history", [])      # list of LangChain-style messages from the graph
ss.setdefault("pdf_path", "")
ss.setdefault("pdf_name", "")
ss.setdefault("pdf_hash", "")
ss.setdefault("summary", "")

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### Document")
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"], label_visibility="collapsed")

    if uploaded is not None:
        data = uploaded.getvalue()
        digest = hashlib.md5(data).hexdigest()
        if digest != ss.pdf_hash:
            tmp_dir = tempfile.mkdtemp()
            path = os.path.join(tmp_dir, uploaded.name)
            with open(path, "wb") as f:
                f.write(data)
            with st.spinner("Reading and summarizing..."):
                try:
                    summary = backend.summarizer_node({"Document": path, "summary": ""})["summary"]
                except Exception as e:
                    st.error(f"Could not process the PDF: {e}")
                    st.stop()
            ss.update(pdf_path=path, pdf_name=uploaded.name, pdf_hash=digest,
                      summary=summary, history=[])
    elif ss.pdf_path:
        # file removed from uploader -> back to general chat
        ss.update(pdf_path="", pdf_name="", pdf_hash="", summary="", history=[])

    if ss.pdf_path:
        st.markdown(f'<span class="pill">{ss.pdf_name}</span>', unsafe_allow_html=True)
        with st.expander("Summary", expanded=True):
            st.write(ss.summary)
    else:
        st.markdown(
            '<p class="muted">No document loaded. You are in general chat mode.</p>',
            unsafe_allow_html=True,
        )

    st.divider()
    if st.button("Clear chat", use_container_width=True):
        ss.history = []
        st.rerun()

# ---------- main ----------
st.title("Document Assistant")
mode = f"Asking about **{ss.pdf_name}**" if ss.pdf_path else "General chat"
st.markdown(f'<p class="muted">{mode}</p>', unsafe_allow_html=True)

for m in ss.history:
    role = "user" if m.type == "human" else "assistant"
    with st.chat_message(role):
        st.markdown(m.content)

prompt = st.chat_input("Ask a question..." if ss.pdf_path else "Say something...")

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = backend.app.invoke({
                    "Document": ss.pdf_path,
                    "summary": ss.summary or "",
                    "messages": ss.history + [("human", prompt)],
                })
                ss.history = result["messages"]
                st.markdown(result["messages"][-1].content)
            except Exception as e:
                st.error(f"Something went wrong: {e}")