"""Graph state definitions for Adaptive RAG."""

from typing import List, TypedDict

from langchain_core.documents import Document


class GraphState(TypedDict):
    """State for the Adaptive RAG graph."""
    
    question: str
    generation: str
    documents: List[Document]