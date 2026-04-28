"""Main entry point for Adaptive RAG."""

import argparse
import sys

from adaptive_rag import config
from adaptive_rag.graph import get_app, run


def main():
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        description="Adaptive RAG - A self-corrective RAG system"
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="The question to answer",
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Run in interactive mode",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate configuration and exit",
    )
    
    args = parser.parse_args()
    
    # Validate config
    if args.validate:
        try:
            config.validate_config()
            print("✓ Configuration is valid")
            return 0
        except ValueError as e:
            print(f"✗ Configuration error: {e}", file=sys.stderr)
            return 1
    
    # Interactive mode
    if args.interactive:
        print("Adaptive RAG Interactive Mode")
        print("Type 'exit' or 'quit' to exit\n")
        
        while True:
            try:
                query = input("Question> ")
                if query.lower() in ("exit", "quit"):
                    break
                if not query.strip():
                    continue
                    
                result = run(query)
                print("\n" + "=" * 50)
                print("Answer:")
                print(result.get("generation", "No answer generated"))
                print("=" * 50 + "\n")
                
            except (KeyboardInterrupt, EOFError):
                break
        
        print("\nGoodbye!")
        return 0
    
    # Single query mode
    if args.query:
        try:
            result = run(args.query)
            print("\n" + "=" * 50)
            print("Answer:")
            print(result.get("generation", "No answer generated"))
            print("=" * 50)
            return 0
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
    
    # No query provided
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())