"""Vectorstore and retriever for Adaptive RAG."""

from langchain_community.document_loaders import WebBaseLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from adaptive_rag import config


# Global vectorstore instance
_vectorstore = None
_retriever = None


def get_embedding_model():
    """Get the embedding model."""
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)


def load_documents():
    """Load documents from configured URLs."""
    docs = []
    for url in config.DOC_URLS:
        loader = WebBaseLoader(url)
        docs.extend(loader.load())
    return docs


def create_vectorstore():
    """Create and populate the vectorstore."""
    global _vectorstore
    
    if _vectorstore is not None:
        return _vectorstore
    
    # Load documents
    docs = load_documents()
    
    # Split documents
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP
    )
    doc_splits = text_splitter.split_documents(docs)
    
    # Create vectorstore
    embedding_model = get_embedding_model()
    _vectorstore = Chroma.from_documents(
        documents=doc_splits,
        collection_name=config.COLLECTION_NAME,
        embedding=embedding_model,
    )
    
    return _vectorstore


def get_vectorstore():
    """Get the vectorstore instance."""
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = create_vectorstore()
    return _vectorstore


def get_retriever():
    """Get the retriever from the vectorstore."""
    global _retriever
    if _retriever is None:
        vectorstore = get_vectorstore()
        _retriever = vectorstore.as_retriever()
    return _retriever


def reset_vectorstore():
    """Reset the vectorstore (useful for testing)."""
    global _vectorstore, _retriever
    _vectorstore = None
    _retriever = None