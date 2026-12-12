import os
from pathlib import Path

DATA_DIR = Path(os.getenv("PDFPILOT_DATA", "data"))

# Models (override with environment variables)
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_PREFIX = os.getenv(
    "QUERY_PREFIX", "Represent this sentence for searching relevant passages: "
)  # BGE English models expect this on queries only; set to "" for other models
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
# Answer generation: "ollama" (free, local, default) | "openai" (any OpenAI-compatible API, e.g. Groq,
# Gemini free tier) | "anthropic" (Claude API, needs credits)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5", "ollama": "qwen2.5:3b", "openai": "llama-3.1-8b-instant"}
LLM_MODEL = os.getenv("LLM_MODEL", _DEFAULT_MODELS.get(LLM_PROVIDER, "qwen2.5:3b"))
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")  # Ollama's OpenAI-compatible endpoint
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")  # Ollama ignores it; Groq/Gemini need a real key
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", 300))  # local CPU models can be slow

# Chunking
MAX_WORDS = int(os.getenv("MAX_WORDS", 220))
OVERLAP_WORDS = int(os.getenv("OVERLAP_WORDS", 40))

# Retrieval
CANDIDATES_PER_RETRIEVER = int(os.getenv("CANDIDATES_PER_RETRIEVER", 50))
RERANK_POOL = int(os.getenv("RERANK_POOL", 40))  # fused chunks sent to the cross-encoder
RRF_K = int(os.getenv("RRF_K", 60))
