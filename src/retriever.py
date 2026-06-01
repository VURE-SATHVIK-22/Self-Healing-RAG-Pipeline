import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from src.config import logger

class VectorDBRetriever:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings()
        self.vector_store = None
        
    def initialize_with_docs(self, documents):
        logger.info(f"Initializing FAISS vector store with {len(documents)} documents.")
        self.vector_store = FAISS.from_documents(documents, self.embeddings)
        
    def retrieve(self, query: str, k: int = 4):
        if not self.vector_store:
            logger.warning("Vector store is not initialized.")
            return []
        
        logger.info(f"Retrieving top {k} documents for query: {query}")
        docs = self.vector_store.similarity_search(query, k=k)
        return docs

# Singleton instance
retriever_instance = VectorDBRetriever()
