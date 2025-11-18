# app.py
"""
Simple semantic search demo 
- Dataset: sklearn 20newsgroups (sci.space, comp.graphics)
- Embedding: sentence-transformers/all-MiniLM-L6-v2
- Vector DB: Chroma 
- UI: Gradio

Run locally:
  python -m venv venv
  source venv/bin/activate   
  pip install -r requirements.txt
  python app.py

Semantic Search Demo was implemented using the sample notebook in the class repo
 (https://github.com/AIPI510/aipi510-fall25/blob/main/starters/semantic_search_starter_notebook.ipynb)
 as well as some guidance from ChatGPT on 11/17/2025
"""

import textwrap
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from sklearn.datasets import fetch_20newsgroups
import gradio as gr

# Configuarion globals
EMBED_MODEL = "all-MiniLM-L6-v2"   # model suggested by ChatGPT on 11/17/2025 
CATEGORIES = ["sci.space", "comp.graphics"]  # dataset size and focus search topics were suggested by ChatGPT on 11/17/2025
MAX_DOCS = 100          # cap source docs to process
CHUNK_SIZE = 400        # characters per chunk
# PERSIST_DIR = "./chroma_db"
TOP_K = 5  # number of results to show for a query 

# handling chunks: splits each doc into paragraphs and wraps long ones into Chunk Size
def chunk_text(text, max_len=CHUNK_SIZE):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    for p in paragraphs:
        if len(p) < 20:
            continue
        pieces = textwrap.wrap(p, width=max_len)
        chunks.extend([s for s in pieces if s.strip()])
    return chunks

# loading data 
# uses scikit-learn’s 20newsgroups built-in dataset
print("Data is loading.")
data = fetch_20newsgroups(subset="train", categories=CATEGORIES, remove=('headers','footers','quotes'))
docs = []
ids = []
# preparing documents: looping through them, chunking each and creating unique ID for each chunk
for i, doc in enumerate(data.data):
    if MAX_DOCS and i >= MAX_DOCS:
        break
    for j, chunk in enumerate(chunk_text(doc)):
        docs.append(chunk)
        ids.append(f"doc_{i}_chunk_{j}")
print(f"Prepared {len(docs)} chunks from {MAX_DOCS} docs.")

# ---------------- embeddings & chroma setup ----------------
print("Loading embedding model.")
model = SentenceTransformer(EMBED_MODEL)

print("Connecting to Chroma.")
# client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=PERSIST_DIR))
# using in-memory Chroma client (to avoid config and migrations issues) per ChatGPT suggestion on 11/17/2025
client = chromadb.Client(Settings(anonymized_telemetry=False))
COL_NAME = "semantic_search"

# creating collection if missing
if COL_NAME in [c.name for c in client.list_collections()]:
    collection = client.get_collection(COL_NAME)
    # if collection is empty, it computes embeddings and adds them
    if collection.count() == 0:
        batch_size = 64
        all_embs = []
        # compute embeddings in batches 
        for i in range(0, len(docs), batch_size):
            batch = docs[i:i+batch_size]
            emb = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
            all_embs.append(emb)
        embs = np.vstack(all_embs)

        collection.add(ids=ids, documents=docs, embeddings=embs.tolist())

        # this below robust check was suggested by ChatGPT on 11/17/2025
        # persist only if available (some Chroma client implementations don't expose .persist())
        if hasattr(client, "persist"):
            try:
                client.persist()
                print("Saved collection to disk.")
            except Exception:
                print("client.persist() exists but failed; continuing without disk persist.")
        else:
            print("In-memory Chroma client used — collection ready for this session (no disk persist).")
        # client.persist()
        # print("Saved embeddings to", PERSIST_DIR)
    else:
        print("Collection was not empty")
else:
    collection = client.create_collection(name=COL_NAME)

    

# encoding user query (help of ChatGPT was used on 11/17/2025)
def semantic_search(query_text, k=TOP_K):
    q_emb = model.encode([query_text], convert_to_numpy=True)[0].tolist()
    results = collection.query(query_embeddings=[q_emb], n_results=k, include=["documents", "distances"])
    docs_res = results["documents"][0]
    dists = results["distances"][0]
    lines = []
    for doc, dist in zip(docs_res, dists):
        lines.append(f"Score: {dist:.4f}\n{doc}\n---")
    return "\n\n".join(lines)

# Gradio Interface
demo = gr.Interface(
    fn=semantic_search,
    inputs=gr.Textbox(lines=2, placeholder="Type a question (e.g., 'satellite orbit')"),
    outputs=gr.Textbox(lines=15),
    title="Simple Semantic Search",
    description="Search over a small 20 Newsgroups subset. Uses sentence-transformers + Chroma."
)

# should automatically launch demo in a browser window 
if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, inbrowser=True)