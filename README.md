# ERP Chatbot RAG Starter

This project is set up for a retrieval-augmented generation (RAG) chatbot using:

- Groq for LLM inference
- Pinecone for the vector database
- LangChain for orchestration
- Streamlit for a simple web UI

## Setup

1. Create and activate the virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install the dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Create a `.env` file with your API keys:

   ```env
   GROQ_API_KEY=your_groq_api_key
   PINECONE_API_KEY=your_pinecone_api_key
   PINECONE_INDEX_NAME=your_index_name
   GROQ_MODEL=llama-3.1-8b-instant
   ```

## Run the app

Use Streamlit to start the UI:

```powershell
streamlit run main.py
```

## Notes

- If `pip install -r requirements.txt` fails, make sure you are using the active `.venv` environment.
- The package name is `langchain-text-splitters` with an `s` at the end.
- If `GROQ_MODEL` points to an unsupported value, the app falls back to `llama-3.1-8b-instant`.

## Next Step

Create `main.py` for document loading, chunking, embedding, Pinecone indexing, and Groq answer generation.