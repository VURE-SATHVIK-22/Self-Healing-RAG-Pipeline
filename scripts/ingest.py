import os
import argparse
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.retriever import retriever_instance
from src.config import logger

def ingest_directory(directory_path: str):
    logger.info(f"Loading documents from {directory_path}...")
    loader = DirectoryLoader(directory_path, glob="**/*.txt", loader_cls=TextLoader)
    documents = loader.load()
    
    if not documents:
        logger.warning(f"No text documents found in {directory_path}.")
        return

    logger.info(f"Loaded {len(documents)} documents. Splitting text...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = text_splitter.split_documents(documents)
    
    logger.info(f"Split into {len(docs)} chunks. Ingesting to vector store...")
    retriever_instance.initialize_with_docs(docs)
    logger.info("Ingestion complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest text documents into Vector DB")
    parser.add_argument("--dir", type=str, required=True, help="Directory containing .txt files")
    args = parser.parse_args()
    
    if os.path.exists(args.dir):
        ingest_directory(args.dir)
    else:
        logger.error(f"Directory {args.dir} does not exist.")
