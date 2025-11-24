# app/config.py
import os
from dotenv import load_dotenv

load_dotenv() # โหลดตัวแปรจากไฟล์ .env

# ปิด tokenizers parallelism เพื่อหลีกเลี่ยง warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# --- 1. OCR Service (Typhoon) ---
OCR_API_ENDPOINT = os.getenv("OCR_API_ENDPOINT", "http://3.113.24.61/typhoon-ocr-service/v1/chat/completions")
OCR_API_MODEL = "typhoon-ocr-preview"
OCR_RETRY_COUNT = 3  # จำนวนครั้งที่ลองใหม่
OCR_TIMEOUT = 120  # เพิ่ม timeout

# --- 2. Embedding & Reranker Models (BAAI) ---
EMBED_MODEL_NAME = "BAAI/bge-m3"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"

# --- 3. LLM (OpenAILike) ---
# คุณต้องไปตั้งค่านี้ในไฟล์ .env
LLM_API_BASE = os.getenv("LLM_API_BASE", "https://tokenmind.abdul.in.th/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "sk-WIqY-Eg2u9q24jnZ9jbFHw")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "ptm-gpt-oss-120b")

# --- 4. LlamaIndex & Framework Settings ---
# เราจะใช้ Settings กลางของ LlamaIndex
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 200

# --- 5. Qdrant Database (comment ไว้) ---
# QDRANT_HOST = "localhost"
# QDRANT_PORT = 6333
# QDRANT_COLLECTION_NAME = "my_rag_collection"

# --- 5. OpenSearch Database ---
OPENSEARCH_ENDPOINT = "http://52.199.127.79/ptm-vectordb"
OPENSEARCH_INDEX_NAME = "my_rag_index"
OPENSEARCH_USER = os.getenv("OPENSEARCH_USER", "")
OPENSEARCH_PASSWORD = os.getenv("OPENSEARCH_PASSWORD", "")
OPENSEARCH_EMBEDDING_DIMENSION = 1024
OPENSEARCH_TIMEOUT = 60
OPENSEARCH_USE_SSL = False