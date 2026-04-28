"""Components for Adaptive RAG (routers, graders, etc.)."""

import warnings
from typing import Literal

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from adaptive_rag import config


# ==================
# Data Models
# ==================

class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""
    
    datasource: Literal["vectorstore", "web_search"] = Field(
        ...,
        description="Given a user question choose to route it to web search or a vectorstore.",
    )


class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    
    binary_score: str = Field(description="Documents are relevant to the question, 'yes' or 'no'")


class GradeHallucinations(BaseModel):
    """Binary score for hallucination present in generation answer."""
    
    binary_score: str = Field(description="Answer is grounded in the facts, 'yes' or 'no'")


class GradeAnswer(BaseModel):
    """Binary score to assess answer addresses question."""
    
    binary_score: str = Field(description="Answer addresses the question, 'yes' or 'no'")


# ==================
# LLM Factory
# ==================

def get_llm(model_name: str = None, temperature: float = None):
    """Get a configured Groq LLM instance."""
    return ChatGroq(
        model_name=model_name or config.DEFAULT_MODEL,
        temperature=temperature if temperature is not None else config.TEMPERATURE,
    )


# ==================
# Question Router
# ==================

def create_question_router() -> "question_router":
    """Create the question routing chain."""
    structured_llm_router = get_llm().with_structured_output(RouteQuery)
    
    system = """You are an expert at routing a user question to a vectorstore or web search.
The vectorstore contains documents related to agents, prompt engineering, and adversarial attacks.
Use the vectorstore for questions on these topics. Otherwise, use web-search."""
    
    route_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "{question}"),
        ]
    )
    
    return route_prompt | structured_llm_router


# ==================
# Retrieval Grader
# ==================

def create_retrieval_grader() -> "retrieval_grader":
    """Create the document relevance grading chain."""
    structured_llm_grader = get_llm().with_structured_output(GradeDocuments)
    
    system = """You are a grader assessing relevance of a retrieved document to a user question. 
    If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. 
    It does not need to be a stringent test. The goal is to filter out erroneous retrievals. 
    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
    
    grade_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
        ]
    )
    
    return grade_prompt | structured_llm_grader


# ==================
# RAG Generator
# ==================

def create_rag_chain() -> "rag_chain":
    """Create the RAG generation chain."""
    prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant. Answer the question using ONLY the provided context.

Context:
{context}

Question:
{question}

Answer:
""")
    
    llm = get_llm()
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    rag_chain = (
        {
            "context": lambda x: format_docs(x["documents"]),
            "question": lambda x: x["question"],
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain


# ==================
# Hallucination Grader
# ==================

def create_hallucination_grader() -> "hallucination_grader":
    """Create the hallucination grading chain."""
    structured_llm_grader = get_llm().with_structured_output(GradeHallucinations)
    
    system = """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. 
     Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts."""
    
    hallucination_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "Set of facts: \n\n {documents} \n\n LLM generation: {generation}"),
        ]
    )
    
    return hallucination_prompt | structured_llm_grader


# ==================
# Answer Grader
# ==================

def create_answer_grader() -> "answer_grader":
    """Create the answer quality grading chain."""
    structured_llm_grader = get_llm().with_structured_output(GradeAnswer)
    
    system = """You are a grader assessing whether an answer addresses / resolves a question 
     Give a binary score 'yes' or 'no'. Yes' means that the answer resolves the question."""
    
    answer_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
        ]
    )
    
    return answer_prompt | structured_llm_grader


# ==================
# Question Rewriter
# ==================

def create_question_rewriter() -> "question_rewriter":
    """Create the question re-writing chain."""
    llm = get_llm()
    
    system = """You a question re-writer that converts an input question to a better version that is optimized 
     for vectorstore retrieval. Look at the input and try to reason about the underlying sematic intent / meaning."""
    
    re_write_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "Here is the initial question: \n\n {question} \n Formulate an improved question."),
        ]
    )
    
    return re_write_prompt | llm | StrOutputParser()


# ==================
# Web Search Tool
# ==================

def create_web_search_tool():
    """Create the web search tool."""
    from langchain_tavily import TavilySearch
    return TavilySearch(max_results=config.MAX_SEARCH_RESULTS)


# ==================
# Utility Functions
# ==================

def format_docs(docs):
    """Format documents for context."""
    return "\n\n".join(doc.page_content for doc in docs)


# Suppress warnings
warnings.filterwarnings("ignore")