# Self-Healing RAG Pipeline

This project implements a self-healing Retrieval-Augmented Generation (RAG) pipeline using LangGraph, LangChain, FAISS, Pinecone, OpenAI API, and FastAPI.

## Features
- **Self-Healing RAG**: Uses LangGraph to implement automated retrieval validation-retry loops. Reduces hallucinated responses.
- **Vector Database**: Integrated with FAISS and Pinecone for semantic retrieval over documents.
- **FastAPI Service**: A REST API with structured logging, prompt versioning, and automated fallback handling.
- **Data Ingestion Pipeline**: Script to parse and ingest large sets of text documents into the Vector DB.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set environment variables:
   Create a `.env` file from the example:
   ```bash
   cp .env.example .env
   ```
   Fill in your `OPENAI_API_KEY` and (optionally) `PINECONE_API_KEY`. To use Pinecone, change `VECTOR_DB=pinecone` in `.env`.

3. Ingest documents (optional):
   ```bash
   python -m scripts.ingest --dir /path/to/text/documents
   ```

4. Run the application:
   ```bash
   uvicorn main:app --reload
   ```

5. Query the API:
   ```bash
   curl -X POST "http://127.0.0.1:8000/query" -H "Content-Type: application/json" -d '{"query":"What is LangGraph?"}'
   ```

6. Run tests:
   ```bash
   pytest tests/
   ```