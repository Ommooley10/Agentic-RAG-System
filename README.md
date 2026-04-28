# Adaptive RAG
A self-corrective RAG system using LangGraph.

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Set the following environment variables:

```bash
export GROQ_API_KEY="your-groq-api-key"
export TAVILY_API_KEY="your-tavily-api-key"
# Optional:
export COHERE_API_KEY="your-cohere-api-key"
export LANGCHAIN_API_KEY="your-langchain-api-key"
export LANGCHAIN_TRACING_V2="true"
```

Or create a `.env` file in the project root:

```
GROQ_API_KEY=your-groq-api-key
TAVILY_API_KEY=your-tavily-api-key
COHERE_API_KEY=your-cohere-api-key
LANGCHAIN_API_KEY=your-langchain-api-key
LANGCHAIN_TRACING_V2=true
```

## Usage

### Command Line

```bash
# Run a single query
python -m adaptive_rag.main "What are the types of agent memory?"

# Interactive mode
python -m adaptive_rag.main --interactive

# Validate configuration
python -m adaptive_rag.main --validate
```

### Python API

```python
from adaptive_rag.graph import run

result = run("What are the types of agent memory?")
print(result["generation"])
```

## Project Structure

```
rag_proj/
├── src/
│   └── adaptive_rag/
│       ├── __init__.py
│       ├── config.py          # Configuration
│       ├── state.py           # Graph state definitions
│       ├── components.py      # Routers, graders, chains
│       ├── nodes.py           # Graph nodes
│       ├── edges.py           # Graph edges
│       ├── vectorstore.py     # Vectorstore and retriever
│       ├── graph.py           # Main graph
│       └── main.py            # CLI entry point
├── requirements.txt
├── setup.py
└── README.md
```

## License

MIT