"""Graph nodes for Adaptive RAG."""

from langchain_core.documents import Document

from adaptive_rag import components


def retrieve(state):
    """
    Retrieve documents from vectorstore.
    
    Args:
        state: The current graph state
        
    Returns:
        dict: Updated state with documents and question
    """
    print("---RETRIEVE---")
    question = state["question"]
    
    from adaptive_rag import vectorstore
    retriever = vectorstore.get_retriever()
    documents = retriever.invoke(question)
    
    return {"documents": documents, "question": question}


def generate(state):
    """
    Generate answer from retrieved documents.
    
    Args:
        state: The current graph state
        
    Returns:
        dict: Updated state with generation
    """
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]
    
    rag_chain = components.create_rag_chain()
    generation = rag_chain.invoke({
        "documents": documents,
        "question": question
    })
    
    return {"documents": documents, "question": question, "generation": generation}


def grade_documents(state):
    """
    Determine whether retrieved documents are relevant to the question.
    
    Args:
        state: The current graph state
        
    Returns:
        dict: Updated state with filtered relevant documents
    """
    print("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
    question = state["question"]
    documents = state["documents"]
    
    retrieval_grader = components.create_retrieval_grader()
    
    filtered_docs = []
    for d in documents:
        score = retrieval_grader.invoke({"question": question, "document": d.page_content})
        grade = score.binary_score
        if grade == "yes":
            print("---GRADE: DOCUMENT RELEVANT---")
            filtered_docs.append(d)
        else:
            print("---GRADE: DOCUMENT NOT RELEVANT---")
            continue
    
    return {"documents": filtered_docs, "question": question}


def transform_query(state):
    """
    Transform the query to produce a better question.
    
    Args:
        state: The current graph state
        
    Returns:
        dict: Updated state with re-phrased question
    """
    print("---TRANSFORM QUERY---")
    question = state["question"]
    documents = state["documents"]
    
    question_rewriter = components.create_question_rewriter()
    better_question = question_rewriter.invoke({"question": question})
    
    return {"documents": documents, "question": better_question}


def web_search(state):
    """
    Perform web search based on the question.
    
    Args:
        state: The current graph state
        
    Returns:
        dict: Updated state with web search results
    """
    print("---WEB SEARCH---")
    question = state["question"]
    
    web_search_tool = components.create_web_search_tool()
    search_result = web_search_tool.invoke({"query": question})
    
    # Handle different response formats
    if isinstance(search_result, dict):
        docs = search_result.get("results", [])
    elif isinstance(search_result, list):
        docs = search_result
    else:
        docs = []
    
    web_results = "\n".join(
        d.get("content", "") if isinstance(d, dict) else str(d)
        for d in docs
    )
    
    web_results = Document(page_content=web_results)
    
    return {"documents": [web_results], "question": question}