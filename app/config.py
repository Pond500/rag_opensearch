# app/config.py
"""
Configuration for RAG System with OpenSearch
"""
import os
from dotenv import load_dotenv

load_dotenv()

# Disable tokenizers parallelism warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ==================== OCR Service (Typhoon) ====================
OCR_API_ENDPOINT = os.getenv("OCR_API_ENDPOINT", "http://3.113.24.61/typhoon-ocr-service/v1/chat/completions")
OCR_API_MODEL = "typhoon-ocr-preview"
OCR_TIMEOUT = 120

# ==================== Embedding Model ====================
EMBED_MODEL_NAME = "BAAI/bge-m3"

# ==================== Reranker Model ====================
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"

# ==================== Retrieval Settings ====================
USE_HYBRID_SEARCH = True  # Hybrid (Vector + BM25) vs Pure Vector
USE_RERANKER = True       # Apply reranking after retrieval

# ==================== LLM Settings ====================
LLM_API_BASE = os.getenv("LLM_API_BASE", "https://tokenmind.abdul.in.th/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "sk-WIqY-Eg2u9q24jnZ9jbFHw")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "ptm-gpt-oss-120b")

# ==================== OpenSearch Settings ====================
OPENSEARCH_ENDPOINT = os.getenv("OPENSEARCH_ENDPOINT", "http://52.199.127.79/ptm-vectordb")
OPENSEARCH_INDEX = os.getenv("OPENSEARCH_INDEX", "rag_documents")
OPENSEARCH_EMBEDDING_DIM = 1024

# ==================== Chunking Settings ====================
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 200