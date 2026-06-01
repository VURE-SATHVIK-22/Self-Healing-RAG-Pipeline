# Self-Healing RAG Pipeline

This project implements a self-healing Retrieval-Augmented Generation (RAG) pipeline using LangGraph, LangChain, FAISS, OpenAI API, and FastAPI.

## Features
- **Self-Healing RAG**: Uses LangGraph to implement automated retrieval validation-retry loops. Reduces hallucinated responses.
- **Vector Database**: Integrated with FAISS for semantic retrieval over documents.
- **FastAPI Service**: A REST API with structured logging, prompt versioning, and automated fallback handling.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set environment variables:
   Create a `.env` file in the root directory and add your OpenAI API key:
   ```
   OPENAI_API_KEY=your_openai_api_key
   ```

3. Run the application:
   ```bash
   uvicorn main:app --reload
   ```

4. Query the API:
   ```bash
   curl -X POST "http://127.0.0.1:8000/query" -H "Content-Type: application/json" -d '{"query":"What is LangGraph?"}'
   ```