import os
from langchain_community.vectorstores import FAISS
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from src.config import logger, VECTOR_DB, PINECONE_INDEX_NAME, PINECONE_API_KEY, OPENAI_API_KEY

class VectorDBRetriever:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)
        self.vector_store = None
        self.db_type = VECTOR_DB
        
    def initialize_with_docs(self, documents):
        if self.db_type == "pinecone":
            if not PINECONE_API_KEY:
                logger.error("PINECONE_API_KEY is not set.")
                return
            logger.info(f"Initializing Pinecone vector store '{PINECONE_INDEX_NAME}' with {len(documents)} documents.")
            self.vector_store = PineconeVectorStore.from_documents(
                documents, 
                self.embeddings, 
                index_name=PINECONE_INDEX_NAME,
                pinecone_api_key=PINECONE_API_KEY
            )
        else:
            logger.info(f"Initializing FAISS vector store with {len(documents)} documents.")
            self.vector_store = FAISS.from_documents(documents, self.embeddings)
        
    def retrieve(self, query: str, k: int = 4):
        if not self.vector_store:
            # For Pinecone, we might want to just connect to existing index
            if self.db_type == "pinecone" and PINECONE_API_KEY:
                logger.info(f"Connecting to existing Pinecone index '{PINECONE_INDEX_NAME}'.")
                self.vector_store = PineconeVectorStore(
                    index_name=PINECONE_INDEX_NAME,
                    embedding=self.embeddings,
                    pinecone_api_key=PINECONE_API_KEY
                )
            else:
                logger.warning("Vector store is not initialized.")
                return []
        
        logger.info(f"Retrieving top {k} documents from {self.db_type} for query: {query}")
        docs = self.vector_store.similarity_search(query, k=k)
        return docs

# Singleton instance
retriever_instance = VectorDBRetriever()
