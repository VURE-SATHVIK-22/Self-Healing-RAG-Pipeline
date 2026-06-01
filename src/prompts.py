from langchain.prompts import PromptTemplate

# Version 1 of the RAG Prompt
RAG_PROMPT_V1 = """You are an AI assistant tasked with answering questions based on the provided context.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer or the context doesn't contain the answer, just say that you don't know.
Do not hallucinate.

Context:
{context}

Question:
{question}

Answer:"""

prompt_v1 = PromptTemplate.from_template(RAG_PROMPT_V1)

# Versioning mechanism
PROMPTS = {
    "v1": prompt_v1
}

def get_prompt(version: str = "v1") -> PromptTemplate:
    return PROMPTS.get(version, PROMPTS["v1"])
