"""Example usage of Adaptive RAG."""

from adaptive_rag.graph import run
from adaptive_rag import config


def main():
    """Run example queries."""
    # Validate configuration
    try:
        config.validate_config()
    except ValueError as e:
        print(f"Configuration error: {e}")
        print("Please set your API keys in .env file or environment variables.")
        return
    
    # Example queries
    queries = [
        "What are the types of agent memory?",
        "Who will the Bears draft first in the NFL draft?",
        "What is prompt engineering?",
    ]
    
    for query in queries:
        print(f"\n{'=' * 60}")
        print(f"Query: {query}")
        print('=' * 60)
        
        try:
            result = run(query)
            print(f"\nAnswer: {result.get('generation', 'No answer generated')}")
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()