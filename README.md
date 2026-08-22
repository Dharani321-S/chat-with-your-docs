# Chat With Your Documents (RAG App)

A Retrieval-Augmented Generation (RAG) application that lets you upload a document and ask questions about it.

Built as part of **Day 16–20: RAG, Embeddings & Vector Databases**.

## Pipeline

```
Document → Chunking → Embeddings → Vector DB → Retrieval → LLM → Answer
```

1. **Document**: user uploads a PDF or text file.
2. **Chunking**: the text is split into overlapping chunks (configurable size/overlap) so retrieval can be precise while preserving context across boundaries.
3. **Embeddings**: each chunk is converted into a vector using a local `sentence-transformers` model (`all-MiniLM-L6-v2`) — no extra API calls needed for this step.
4. **Vector DB**: chunks + embeddings are stored in an in-memory [ChromaDB](https://www.trychroma.com/) collection.
5. **Retrieval**: when the user asks a question, it's embedded too, and the top-k most similar chunks are retrieved by vector similarity.
6. **LLM**: the retrieved chunks are passed as context to Claude, which is instructed to answer using only that context.
7. **Answer**: displayed in the chat UI, with the retrieved chunks shown in an expandable section for transparency.

## Key Concepts Covered

- **LLM hallucinations** and how RAG reduces them by grounding answers in retrieved source text
- **Embeddings & semantic similarity** — representing text as vectors so meaning (not just keywords) can be compared
- **Document processing & text chunking** with overlap
- **Vector databases** for fast similarity search
- **Improving retrieval quality** via adjustable chunk size, overlap, and top-k retrieval count

## Run Locally

```bash
git clone <your-repo-url>
cd chat-with-your-docs
pip install -r requirements.txt

export ANTHROPIC_API_KEY="your-api-key-here"
streamlit run app.py
```

Then upload `sample_docs/sample.txt` (included) and try asking:
- "What is RAG?"
- "Why does chunking matter?"

## Deploy (Render)

1. Push this repo to GitHub.
2. On [render.com](https://render.com): New → Web Service → connect this repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
5. Add environment variable `ANTHROPIC_API_KEY`.
6. Deploy.

> Note: `sentence-transformers` downloads a small model (~80MB) on first run — the first query may take a little longer while it loads.

## Project Structure

```
chat-with-your-docs/
├── app.py                  # Main Streamlit RAG application
├── requirements.txt
├── .gitignore
├── sample_docs/
│   └── sample.txt          # Sample doc to test the app with
└── README.md
```

## License

MIT
