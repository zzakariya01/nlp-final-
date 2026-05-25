import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from transformers import T5ForConditionalGeneration, T5Tokenizer

# ─────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Space FAQ Chatbot",
    page_icon="🚀",
    layout="centered",
)

# ─────────────────────────────────────────────
#  Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0a0a1a 0%, #0d1b2a 50%, #0a0a1a 100%);
    }

    /* Header */
    .chat-header {
        text-align: center;
        padding: 1.5rem 0 0.5rem 0;
    }
    .chat-header h1 {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #4fc3f7, #ab47bc, #4fc3f7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: 1px;
    }
    .chat-header p {
        color: #7986cb;
        font-size: 0.95rem;
        margin-top: 0.2rem;
    }

    /* Status badges */
    .status-bar {
        display: flex;
        justify-content: center;
        gap: 12px;
        flex-wrap: wrap;
        margin: 0.8rem 0 1.2rem 0;
    }
    .badge {
        background: rgba(79, 195, 247, 0.12);
        border: 1px solid rgba(79, 195, 247, 0.3);
        color: #4fc3f7;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 500;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        border-radius: 12px;
        margin-bottom: 6px;
        background: rgba(255,255,255,0.03) !important;
        border: 1px solid rgba(255,255,255,0.06);
    }

    /* Input box */
    [data-testid="stChatInput"] > div {
        border-radius: 14px !important;
        border-color: rgba(79, 195, 247, 0.35) !important;
        background: rgba(13, 27, 42, 0.9) !important;
    }

    /* Divider */
    hr { border-color: rgba(79, 195, 247, 0.15); }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(10, 10, 30, 0.95) !important;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Load models (cached — runs only once)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_embed_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

@st.cache_resource(show_spinner=False)
def load_lm():
    name = 'google/flan-t5-small'   # lightweight; swap for flan-t5-base if you have RAM
    tok = T5Tokenizer.from_pretrained(name)
    mdl = T5ForConditionalGeneration.from_pretrained(name)
    return tok, mdl

# ─────────────────────────────────────────────
#  Build FAISS index from CSV (cached)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def build_index(_embed_model):
    df = pd.read_csv('space_faq.csv')
    chunks = [
        f"Question: {row['question']} Answer: {row['answer']}"
        for _, row in df.iterrows()
    ]
    embeddings = _embed_model.encode(chunks, show_progress_bar=False)
    dim = embeddings.shape[1]
    idx = faiss.IndexFlatL2(dim)
    idx.add(np.array(embeddings, dtype='float32'))
    return idx, chunks, len(df)

# ─────────────────────────────────────────────
#  RAG functions
# ─────────────────────────────────────────────
def retrieve(query, index, chunks, embed_model, k=3):
    q_emb = embed_model.encode([query])
    _, indices = index.search(np.array(q_emb, dtype='float32'), k)
    return [chunks[i] for i in indices[0]]

def rag_answer(question, index, chunks, embed_model, tokenizer, lm_model):
    relevant = retrieve(question, index, chunks, embed_model)
    context  = " ".join(relevant)
    prompt   = (
        "Answer the question based on the context. "
        "If the answer is not in the context, say 'I don't know'. "
        f"Context: {context} Question: {question} Answer:"
    )
    inputs  = tokenizer(prompt, return_tensors='pt', max_length=512, truncation=True)
    outputs = lm_model.generate(**inputs, max_new_tokens=150)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# ─────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛰️ About")
    st.markdown(
        "This chatbot uses **Retrieval-Augmented Generation (RAG)** "
        "to answer questions about space exploration.\n\n"
        "It retrieves relevant context from a curated FAQ dataset "
        "and generates answers with **Flan-T5**."
    )
    st.markdown("---")
    st.markdown("**⚙️ Stack**")
    st.markdown("- `sentence-transformers` — embeddings\n- `FAISS` — vector search\n- `flan-t5-small` — text generation")
    st.markdown("---")

    if st.button("🗑️ Clear chat history"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("**💡 Try asking:**")
    sample_qs = [
        "What is a black hole?",
        "Who walked on the Moon first?",
        "What are Saturn's rings made of?",
        "How old is the universe?",
        "What is dark matter?",
    ]
    for q in sample_qs:
        if st.button(q, key=q):
            st.session_state.pending_question = q

# ─────────────────────────────────────────────
#  Header
# ─────────────────────────────────────────────
st.markdown("""
<div class="chat-header">
    <h1>🚀 Space FAQ Chatbot</h1>
    <p>Powered by RAG · Retrieval-Augmented Generation</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Boot — load models & index
# ─────────────────────────────────────────────
with st.spinner("🔭 Loading models and building knowledge base…"):
    embed_model         = load_embed_model()
    tokenizer, lm_model = load_lm()
    faiss_index, chunks, n_docs = build_index(embed_model)

st.markdown(f"""
<div class="status-bar">
    <span class="badge">✅ Models ready</span>
    <span class="badge">📚 {n_docs} Q&amp;A pairs loaded</span>
    <span class="badge">⚡ FAISS index built</span>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Chat state
# ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# ─────────────────────────────────────────────
#  Render chat history
# ─────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🤖"):
        st.markdown(msg["content"])

# ─────────────────────────────────────────────
#  Handle sidebar quick-question button
# ─────────────────────────────────────────────
if "pending_question" in st.session_state and st.session_state.pending_question:
    pending = st.session_state.pending_question
    st.session_state.pending_question = None

    st.session_state.messages.append({"role": "user", "content": pending})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(pending)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking…"):
            reply = rag_answer(pending, faiss_index, chunks, embed_model, tokenizer, lm_model)
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()

# ─────────────────────────────────────────────
#  Chat input
# ─────────────────────────────────────────────
if user_input := st.chat_input("Ask me anything about space…"):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Searching knowledge base…"):
            answer = rag_answer(user_input, faiss_index, chunks, embed_model, tokenizer, lm_model)
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
