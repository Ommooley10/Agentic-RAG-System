"""Main graph for Adaptive RAG."""

from langgraph.graph import END, StateGraph

from adaptive_rag import components
from adaptive_rag import edges as graph_edges
from adaptive_rag import nodes as graph_nodes
from adaptive_rag.state import GraphState


def create_graph():
    """Create the Adaptive RAG graph."""
    # Create workflow
    workflow = StateGraph(GraphState)
    
    # Define the nodes
    workflow.add_node("web_search", graph_nodes.web_search)
    workflow.add_node("retrieve", graph_nodes.retrieve)
    workflow.add_node("grade_documents", graph_nodes.grade_documents)
    workflow.add_node("generate", graph_nodes.generate)
    workflow.add_node("transform_query", graph_nodes.transform_query)
    
    # Build graph
    workflow.set_conditional_entry_point(
        graph_edges.route_question,
        {
            "web_search": "web_search",
            "vectorstore": "retrieve",
        },
    )
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        graph_edges.decide_to_generate,
        {
            "transform_query": "transform_query",
            "generate": "generate",
        },
    )
    workflow.add_edge("transform_query", "retrieve")
    workflow.add_conditional_edges(
        "generate",
        graph_edges.grade_generation_v_documents_and_question,
        {
            "not supported": "generate",
            "useful": END,
            "not useful": "transform_query",
        },
    )
    
    return workflow.compile()


# Global app instance
_app = None


def get_app():
    """Get the compiled application."""
    global _app
    if _app is None:
        _app = create_graph()
    return _app


def run(query: str):
    """
    Run the Adaptive RAG system on a query.
    
    Args:
        query: The user question to answer
        
    Returns:
        dict: The final state containing the generation
    """
    app = get_app()
    inputs = {"question": query}
    
    for output in app.stream(inputs):
        for key, value in output.items():
            print(f"Node '{key}':")
    
    return value


def reset_app():
    """Reset the app (useful for testing)."""
    global _app
    _app = None