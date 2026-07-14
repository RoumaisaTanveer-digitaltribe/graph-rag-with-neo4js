"""
Configuration loader for the Graph RAG system.
Reads settings from environment variables (populated via .env in local dev).
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # Neo4j connection (local Docker instance or AuraDB)
    NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
    NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

    # LLM (OpenRouter) settings for final answer generation
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    OPENROUTER_BASE_URL = os.getenv(
        "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1/chat/completions"
    )

    # Retrieval settings
    GRAPH_CONTEXT_DEPTH = int(os.getenv("GRAPH_CONTEXT_DEPTH", "2"))
    MAX_CONTEXT_EDGES = int(os.getenv("MAX_CONTEXT_EDGES", "15"))

    SAMPLE_DATA_PATH = os.getenv(
        "SAMPLE_DATA_PATH", "data/sample_inputs/knowledge_data.json"
    )
