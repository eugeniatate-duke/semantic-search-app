# Simple Semantic Search

- Dataset: 20 Newsgroups (sci.space, comp.graphics)
- Embedding model: sentence-transformers/all-MiniLM-L6-v2
- Vector DB: Chroma (duckdb+parquet)
- UI: Gradio

How to run locally:
1. python -m venv venv
2. source venv/bin/activate   # Windows: venv\Scripts\activate
3. pip install -r requirements.txt
4. python app.py
5. Open http://127.0.0.1:7860

Note: MAX_DOCS in app.py is set to 200 by default. Lower to 100 if Hugging Face build times out.