from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import PromptTemplate
from src.retriever import retriever_instance
from src.prompts import get_prompt
from src.config import logger, OPENAI_API_KEY

class RAGState(TypedDict):
    query: str
    prompt_version: str
    context: List[str]
    answer: str
    retries: int
    status: str
    sources: List[str]

MAX_RETRIES = 2

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0, api_key=OPENAI_API_KEY)

def retrieve(state: RAGState):
    logger.info("Node: retrieve")
    docs = retriever_instance.retrieve(state["query"])
    context = [doc.page_content for doc in docs]
    sources = [doc.metadata.get("source", "unknown") for doc in docs]
    return {"context": context, "sources": sources}

def generate(state: RAGState):
    logger.info("Node: generate")
    prompt = get_prompt(state.get("prompt_version", "v1"))
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": "\n\n".join(state["context"]), "question": state["query"]})
    return {"answer": answer, "retries": state.get("retries", 0) + 1}

def validate(state: RAGState):
    logger.info("Node: validate")
    # Grader prompt for hallucination check
    grader_prompt = PromptTemplate.from_template(
        "You are a grader assessing whether an answer is grounded in / supported by a set of facts.\n"
        "Facts: {context}\n"
        "Answer: {answer}\n"
        "Does the answer mention information not provided in the facts? If it is completely supported, say 'yes'. Otherwise say 'no'. Return only 'yes' or 'no'."
    )
    chain = grader_prompt | llm | StrOutputParser()
    grade = chain.invoke({"context": "\n\n".join(state["context"]), "answer": state["answer"]})
    
    logger.info(f"Validation grade: {grade}")
    if "yes" in grade.lower():
        return {"status": "success"}
    else:
        return {"status": "hallucination"}

def fallback(state: RAGState):
    logger.info("Node: fallback")
    return {"answer": "I am sorry, but I could not find a highly confident answer in the provided documents.", "status": "fallback"}

def route_validation(state: RAGState):
    if state["status"] == "success":
        return "end"
    elif state["retries"] >= MAX_RETRIES:
        return "fallback"
    else:
        return "generate"

# Build Graph
workflow = StateGraph(RAGState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)
workflow.add_node("validate", validate)
workflow.add_node("fallback", fallback)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "validate")
workflow.add_conditional_edges(
    "validate",
    route_validation,
    {
        "end": END,
        "fallback": "fallback",
        "generate": "generate"
    }
)
workflow.add_edge("fallback", END)

rag_app = workflow.compile()
