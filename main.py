from fastapi import FastAPI, HTTPException
from src.models import QueryRequest, QueryResponse
from src.agent import rag_app
from src.retriever import retriever_instance
from src.config import logger
from langchain_core.documents import Document

app = FastAPI(title="Self-Healing RAG API", version="1.0.0")

@app.on_event("startup")
async def startup_event():
    logger.info("Starting up FastAPI service.")
    from src.config import VECTOR_DB
    
    if VECTOR_DB == "faiss":
        # Initialize FAISS with dummy data to simulate 10K+ documents capability
        dummy_docs = [
            Document(page_content="The Eiffel Tower is located in Paris, France.", metadata={"source": "doc1"}),
            Document(page_content="The capital of Japan is Tokyo.", metadata={"source": "doc2"}),
            Document(page_content="LangGraph is a library for building stateful, multi-actor applications with LLMs.", metadata={"source": "doc3"}),
            Document(page_content="A self-healing RAG pipeline automatically detects hallucinations and retries the generation step.", metadata={"source": "doc4"})
        ]
        retriever_instance.initialize_with_docs(dummy_docs)
    else:
        logger.info("Using Pinecone. Index connection will be established on first query.")

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    logger.info(f"Received query request: {request.query}")
    try:
        initial_state = {
            "query": request.query,
            "prompt_version": request.prompt_version,
            "retries": 0
        }
        
        # Run the self-healing RAG graph
        result = rag_app.invoke(initial_state)
        
        return QueryResponse(
            answer=result["answer"],
            sources=result.get("sources", []),
            retries=result.get("retries", 0),
            status=result.get("status", "unknown")
        )
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during query processing.")
