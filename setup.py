"""Setup script for Adaptive RAG."""

from pathlib import Path
from setuptools import find_packages, setup

# Read the contents of README file
this_directory = Path(__file__).parent
long_description = ""
readme_file = this_directory / "README.md"
if readme_file.exists():
    long_description = readme_file.read_text(encoding="utf-8")

setup(
    name="adaptive-rag",
    version="0.1.0",
    author="Adaptive RAG Team",
    author_email="",
    description="A self-corrective RAG system using LangGraph",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/adaptive-rag",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.9",
    install_requires=[
        "langchain>=0.3.0",
        "langgraph>=0.2.0",
        "langchain-core>=0.3.0",
        "langchain-groq>=0.1.0",
        "langchain-community>=0.3.0",
        "chromadb>=0.5.0",
        "tavily-python>=0.3.0",
        "langchain-tavily>=0.1.0",
        "sentence-transformers>=2.0.0",
        "pydantic>=2.0.0",
        "python-dotenv>=1.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=23.0.0",
            "ruff>=0.1.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "adaptive-rag=adaptive_rag.main:main",
        ],
    },
)