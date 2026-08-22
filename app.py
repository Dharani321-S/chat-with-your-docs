"""
Chat With Your Documents — a Retrieval-Augmented Generation (RAG) app.

Pipeline: Document -> Chunking -> Embeddings -> Vector DB -> Retrieval -> LLM -> Answer

Day 16-20: RAG, Embeddings & Vector Databases
"""

import os
import streamlit as st
import chromadb
from chromadb.utils import embedding_functions
import anthropic
from pypdf import PdfReader

st.set_page_config(page_title="Chat With Your Documents", page_icon="📄", layout="centered")
st.title("📄 Chat With Your Documents")
st.caption("A RAG app: upload a document, then ask questions about it.")

# ---------------------------------------------------------------------------
# Sidebar settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    default_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not default_key and "ANTHROPIC_API_KEY" in st.secrets:
        default_key = st.secrets["ANTHROPIC_API_KEY"]
    api_key = st.text_input("Anthropic API Key", value=default_key, type="password")

    chunk_size = st.slider("Chunk size (characters)", 200, 2000, 800, 100)
    chunk_overlap = st.slider("Chunk overlap (characters)", 0, 400, 100, 50)
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, 3)

    st.divider()
    if st.button("🗑️ Reset document + chat"):
        for key in ["collection", "messages", "doc_loaded"]:
            st.session_state.pop(key, None)
        st.rerun()

# ---------------------------------------------------------------------------
# Embedding function + in-memory vector DB (Chroma)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_chroma_client():
    return chromadb.Client()  # in-memory, resets each session/restart

@st.cache_resource
def get_embedding_fn():
    # Local sentence-transformers model — no extra API calls needed for embeddings
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

# ---------------------------------------------------------------------------
# Step 1: Document loading
# ---------------------------------------------------------------------------
def extract_text(uploaded_file):
    if uploaded_file.type == "application/pdf":
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    else:  # plain text / markdown
        return uploaded_file.read().decode("utf-8", errors="ignore")

# ---------------------------------------------------------------------------
# Step 2: Chunking
# ---------------------------------------------------------------------------
def chunk_text(text, size, overlap):
    """Simple sliding-window chunking with overlap to preserve context across chunk boundaries."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return [c.strip() for c in chunks if c.strip()]

# ---------------------------------------------------------------------------
# Step 3 & 4: Embeddings + Vector DB storage
# ---------------------------------------------------------------------------
def build_vector_store(chunks, doc_name):
    client = get_chroma_client()
    # Fresh collection per upload
    try:
        client.delete_collection("docs")
    except Exception:
        pass
    collection = client.create_collection(name="docs", embedding_function=get_embedding_fn())
    ids = [f"{doc_name}-{i}" for i in range(len(chunks))]
    collection.add(documents=chunks, ids=ids)
    return collection

# ---------------------------------------------------------------------------
# Step 5: Retrieval
# ---------------------------------------------------------------------------
def retrieve_context(collection, query, k):
    results = collection.query(query_texts=[query], n_results=k)
    return results["documents"][0] if results["documents"] else []

# ---------------------------------------------------------------------------
# Step 6 & 7: LLM answer generation using retrieved context
# ---------------------------------------------------------------------------
def answer_with_context(client, question, context_chunks):
    context = "\n\n---\n\n".join(context_chunks)
    prompt = f"""Answer the question using ONLY the context below. If the answer isn't in the context, say you don't know based on the document.

Context:
{context}

Question: {question}

Answer:"""
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text

# ---------------------------------------------------------------------------
# UI: Upload
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader("Upload a document (PDF or .txt/.md)", type=["pdf", "txt", "md"])

if uploaded_file and not st.session_state.get("doc_loaded"):
    with st.spinner("Processing document: extracting text, chunking, embedding..."):
        text = extract_text(uploaded_file)
        chunks = chunk_text(text, chunk_size, chunk_overlap)
        collection = build_vector_store(chunks, uploaded_file.name)
        st.session_state.collection = collection
        st.session_state.doc_loaded = True
        st.session_state.messages = []
    st.success(f"Processed '{uploaded_file.name}' into {len(chunks)} chunks. Ask a question below!")

# ---------------------------------------------------------------------------
# UI: Chat
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your document...")

if question:
    if not st.session_state.get("doc_loaded"):
        st.warning("Please upload a document first.")
        st.stop()
    if not api_key:
        st.error("Please enter your Anthropic API key in the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("Retrieving relevant context...")
        try:
            chunks = retrieve_context(st.session_state.collection, question, top_k)
            with st.expander("📎 Retrieved context (for transparency)"):
                for i, c in enumerate(chunks, 1):
                    st.markdown(f"**Chunk {i}:** {c[:300]}...")

            client = anthropic.Anthropic(api_key=api_key)
            answer = answer_with_context(client, question, chunks)
            placeholder.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        except Exception as e:
            placeholder.error(f"Error: {e}")
