# app/rag_pipeline.py

import app.config as config
from app.ocr_service import get_text_from_pdf
from app.text_extractor import get_text_from_file
import os
import json

# --- LlamaIndex Core ---
from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    Settings,
    Document
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.response_synthesizers import SimpleSummarize
# --- Models (LLM, Embedding) ---
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike

# --- Vector DB (OpenSearch) ---
from llama_index.vector_stores.opensearch import OpensearchVectorStore, OpensearchVectorClient

# --- Python ---
from typing import List, Dict, Any, Tuple, Optional
from llama_index.core.vector_stores.types import VectorStoreQueryMode
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.query_engine import BaseQueryEngine, RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.chat_engine import CondenseQuestionChatEngine
from llama_index.core.llms import ChatMessage

from app.prompts import THAI_QA_TEMPLATE, METADATA_EXTRACTOR_TEMPLATE

# ---------------------------------------------------------------------
# 1. GLOBAL SETTINGS LOADER (with Lazy Loading)
# ---------------------------------------------------------------------

# Global flag to track if models are loaded
_models_initialized = False

def setup_global_settings():
    """
    ตั้งค่า LlamaIndex Settings (LLM, Embed Model, Chunking) แบบ Lazy Loading
    จะโหลดครั้งแรกที่ถูกเรียกใช้งาน
    """
    global _models_initialized
    
    if _models_initialized:
        print("[Info] Models already initialized, skipping...")
        return
    
    print("=" * 60)
    print("Setting up LlamaIndex Global Settings (Lazy Loading)...")
    print("=" * 60)
    
    print("\n[1/3] Loading LLM...")
    Settings.llm = OpenAILike(
        model=config.LLM_MODEL_NAME,
        api_base=config.LLM_API_BASE,
        api_key=config.LLM_API_KEY,
        is_chat_model=True,
        max_tokens=1500,
        temperature=0.5,
        timeout=120,
        context_window=8192,
        is_function_calling_model=False
    )
    print("✓ LLM loaded successfully")
    
    print("\n[2/3] Loading Embedding Model (this may take 30-60 seconds)...")
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=config.EMBED_MODEL_NAME,
        trust_remote_code=True,
        embed_batch_size=10
    )
    print("✓ Embedding Model loaded successfully")
    
    print("\n[3/3] Setting up Node Parser...")
    Settings.node_parser = SentenceSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP
    )
    print("✓ Node Parser configured")
    
    _models_initialized = True
    
    print("\n" + "=" * 60)
    print("Global Settings setup complete ✓")
    print("=" * 60 + "\n")

# ---------------------------------------------------------------------
# 2. VECTOR STORE LOADER
# ---------------------------------------------------------------------

def get_vector_store():
    """สร้าง OpenSearch Vector Store - Skip connection test เพื่อหลีก blocking"""
    try:
        print(f"[OpenSearch] Connecting to {config.OPENSEARCH_ENDPOINT}...")
        print(f"[OpenSearch] Creating vector store for index: {config.OPENSEARCH_INDEX_NAME}")
        
        from llama_index.vector_stores.opensearch import OpensearchVectorStore, OpensearchVectorClient
        from opensearchpy import OpenSearch
        
        # กำหนด field names
        text_field = "content_text"
        embedding_field = "embedding"
        
        # สร้าง OpenSearch client แบบไม่ test connection
        print(f"[OpenSearch] Creating OpenSearch client (skipping connection test)...")
        os_client = OpenSearch(
            hosts=[config.OPENSEARCH_ENDPOINT],
            timeout=30,  # ลด timeout
            max_retries=1,
            retry_on_timeout=False
        )
        
        # **ข้าม connection test เพราะมันค้าง - ปล่อยให้ fail ตอน index จริงๆ**
        print(f"[OpenSearch] Skipping connection test to avoid blocking...")
        
        # สร้าง OpensearchVectorClient โดยส่ง client และบังคับให้ไม่ check version
        print(f"[OpenSearch] Creating OpensearchVectorClient...")
        
        # Monkey patch เพื่อหลีกเลี่ยง version check
        original_init = OpensearchVectorClient.__init__
        
        def patched_init(self, *args, **kwargs):
            # เรียก __init__ เดิม
            kwargs['os_client'] = os_client
            try:
                original_init(self, *args, **kwargs)
            except Exception as e:
                print(f"[Warning] OpensearchVectorClient init error (may be ignorable): {e}")
                # Set attributes manually ถ้า init fail
                self._os_client = os_client
                self._index = config.OPENSEARCH_INDEX_NAME
                self._embedding_field = embedding_field
                self._text_field = text_field
                self._dim = config.OPENSEARCH_EMBEDDING_DIMENSION
        
        # Patch temporarily
        OpensearchVectorClient.__init__ = patched_init
        
        try:
            vector_client = OpensearchVectorClient(
                endpoint=config.OPENSEARCH_ENDPOINT,
                index=config.OPENSEARCH_INDEX_NAME,
                dim=config.OPENSEARCH_EMBEDDING_DIMENSION,
                embedding_field=embedding_field,
                text_field=text_field,
                timeout=30,
            )
        finally:
            # Restore original
            OpensearchVectorClient.__init__ = original_init
        
        print(f"[OpenSearch] Vector client created")
        
        # สร้าง OpensearchVectorStore
        vector_store = OpensearchVectorStore(vector_client)
        
        print(f"[OpenSearch] Successfully created vector store for index: {config.OPENSEARCH_INDEX_NAME}")
        return vector_store
        
    except Exception as e:
        print(f"[Error] Failed to connect to OpenSearch: {e}")
        import traceback
        traceback.print_exc()
        raise
    """สร้าง OpenSearch Vector Store (รองรับ reverse proxy path)"""
    try:
        print(f"[OpenSearch] Connecting to {config.OPENSEARCH_ENDPOINT}...")
        print(f"[OpenSearch] Creating vector store for index: {config.OPENSEARCH_INDEX_NAME}")
        
        from llama_index.vector_stores.opensearch import OpensearchVectorStore, OpensearchVectorClient
        from opensearchpy import OpenSearch
        
        # กำหนด field names ตามแนวทางจากไฟล์ตัวอย่าง
        text_field = "content_text"  # ชื่อ field ที่เก็บข้อความ
        embedding_field = "embedding"  # ชื่อ field ที่เก็บ embedding vector
        
        # เนื่องจาก endpoint มี reverse proxy path (/ptm-vectordb/)
        # เราต้องสร้าง opensearch client เองก่อน
        print(f"[OpenSearch] Creating OpenSearch client with proper URL handling...")
        
        # แยก host และ path จาก endpoint
        # endpoint = "http://52.199.127.79/ptm-vectordb"
        from urllib.parse import urlparse
        parsed = urlparse(config.OPENSEARCH_ENDPOINT)
        
        # สร้าง OpenSearch client ที่รองรับ path prefix
        os_client = OpenSearch(
            hosts=[{
                'host': parsed.hostname,
                'port': parsed.port or 80,
                'url_prefix': parsed.path.rstrip('/'),  # /ptm-vectordb
                'use_ssl': parsed.scheme == 'https'
            }],
            timeout=60,
            max_retries=3,
            retry_on_timeout=True,
            verify_certs=False
        )
        
        # ทดสอบ connection
        print(f"[OpenSearch] Testing connection...")
        info = os_client.info()
        print(f"[OpenSearch] Connected successfully! Cluster: {info['cluster_name']}")
        
        # สร้าง OpensearchVectorClient
        # เนื่องจาก OpensearchVectorClient จะสร้าง client ใหม่จาก endpoint
        # แต่ endpoint ของเรามี reverse proxy (/ptm-vectordb/) ซึ่งทำให้ connect ไม่ได้
        # เราจะใช้ workaround โดยส่ง "localhost" เป็น endpoint
        # แล้ว override _os_client ภายหลัง
        print(f"[OpenSearch] Creating OpensearchVectorClient...")
        
        vector_client = OpensearchVectorClient(
            endpoint="http://localhost:9200",  # dummy endpoint (จะไม่ถูกใช้จริง)
            index=config.OPENSEARCH_INDEX_NAME,
            dim=config.OPENSEARCH_EMBEDDING_DIMENSION,
            embedding_field=embedding_field,
            text_field=text_field,
        )
        
        # Override client ที่ OpensearchVectorClient สร้างด้วย client ของเราเอง
        vector_client._os_client = os_client
        print(f"[OpenSearch] Client overridden with custom OpenSearch client")
        
        print(f"[OpenSearch] Vector client created successfully")
        
        # สร้าง OpensearchVectorStore
        vector_store = OpensearchVectorStore(vector_client)
        
        print(f"[OpenSearch] Successfully connected to index: {config.OPENSEARCH_INDEX_NAME}")
        return vector_store
        
    except Exception as e:
        print(f"[Error] Failed to connect to OpenSearch: {e}")
        import traceback
        traceback.print_exc()
        raise

def _extract_metadata_from_text(text: str) -> Dict[str, Any]:
    """
    เรียก LLM เพื่อสกัด metadata (doc_type, category, etc.) จากข้อความ
    """
    print("  Extracting metadata using LLM...")
    
    # จำกัดข้อความที่ส่ง (เช่น 4000 ตัวอักษรแรก) เพื่อประหยัด token
    truncated_text = text[:4000]
    
    try:
        # สร้าง prompt
        prompt = METADATA_EXTRACTOR_TEMPLATE.format(context_str=truncated_text)
        
        # เรียก LLM (ใช้ .complete() เพราะเป็น text-in, text-out)
        response = Settings.llm.complete(prompt)
        raw_output = str(response)
        
        # พยายาม parse JSON จาก LLM output
        # (อาจต้องลบ backticks หรือ markdown ที่ LLM อาจจะแถมมา)
        json_str = raw_output.strip().strip("```json").strip("```")
        
        extracted_data = json.loads(json_str)
        
        # ตรวจสอบว่าได้ dictionary ที่ถูกต้อง
        if isinstance(extracted_data, dict):
            print(f"  Successfully extracted metadata: {extracted_data}")
            return extracted_data
        else:
            raise json.JSONDecodeError("LLM did not return a dictionary")

    except Exception as e:
        # ถ้า LLM ตอบมั่ว, parse JSON ไม่ได้, หรือ API error
        print(f"  [Error] Failed to extract metadata: {e}")
        print(f"  LLM Raw Output: {raw_output}")
        # คืนค่า default เพื่อให้ pipeline ทำงานต่อได้
        return {
            "doc_type": "Unknown",
            "category": "Unknown",
            "status": "Unknown",
            "title": "N/A"
        }
# ---------------------------------------------------------------------
# 3. INDEXING PIPELINE
# ---------------------------------------------------------------------

def index_file(file_bytes: bytes, file_name: str) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """
    Pipeline สำหรับ Indexing (รองรับ PDF, TXT, DOCX):
    1. Extract Text (OCR สำหรับ PDF, direct text extraction สำหรับ TXT/DOCX)
    2. Extract Metadata (LLM)
    3. Create LlamaIndex Documents (with merged metadata)
    4. Index to OpenSearch
    """
    # Lazy load models ถ้ายังไม่ได้โหลด
    setup_global_settings()
    
    print(f"Indexing started for: {file_name}")
    
    # 1. Extract text based on file extension
    file_extension = os.path.splitext(file_name)[1].lower()
    
    if file_extension == '.pdf':
        # PDF: ใช้ OCR (Typhoon)
        page_data_list = get_text_from_pdf(file_bytes)
    elif file_extension in ['.txt', '.docx']:
        # TXT/DOCX: ใช้ text extractor
        page_data_list = get_text_from_file(file_bytes, file_extension)
    else:
        print(f"[Error] Unsupported file type: {file_extension}")
        return False, None
    
    if not page_data_list:
        print(f"[Error] Text extraction failed or returned no text for {file_name}.")
        return False, None
    
    # 2. Extract Metadata (LLM)
    # เราจะใช้ข้อความจากหน้าแรกเป็นตัวแทนในการสกัด metadata
    first_page_text = page_data_list[0].get('text', '')
    if not first_page_text:
        print(f"[Warning] First page has no text. Skipping metadata extraction.")
        extracted_metadata = {
            "doc_type": "Unknown", "category": "Unknown", "status": "Unknown", "title": "N/A"
        }
    else:
        # เรียกฟังก์ชัน helper ใหม่ของเรา
        extracted_metadata = _extract_metadata_from_text(first_page_text)

    
    # 3. Create LlamaIndex Documents (with merged metadata)
    print(f"Creating LlamaIndex Documents from {len(page_data_list)} pages...")
    documents: List[Document] = []
    
    for page_data in page_data_list:
        
        # (NEW) ผสม Metadata
        # เริ่มด้วย metadata ที่สกัดได้จาก LLM
        doc_metadata = extracted_metadata.copy() 
        
        # เพิ่ม/อัปเดต metadata เฉพาะของหน้านั้นๆ (ห้ามซ้ำ)
        doc_metadata.update({
            "file_name": file_name,
            "page_number": page_data['page_number']
        })
        
        doc = Document(
            text=page_data['text'],
            metadata=doc_metadata  # <-- ใช้ metadata ที่ผสมแล้ว
        )
        documents.append(doc)
    
    # 4. Index to OpenSearch
    print("Connecting to OpenSearch Vector Store...")
    try:
        vector_store = get_vector_store()
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        print(f"Indexing {len(documents)} documents...")
        VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            show_progress=True
        )
        
        print(f"Successfully indexed: {file_name}")
        return True, extracted_metadata
    except Exception as e:
        print(f"[Error] Indexing failed for {file_name}: {e}")
        return False, None

# Backward compatibility: keep old function name for PDF
def index_pdf(pdf_bytes: bytes, file_name: str) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Legacy function for PDF indexing (calls index_file)"""
    return index_file(pdf_bytes, file_name)
    
# ---------------------------------------------------------------------
# 4. QUERYING PIPELINE
# ---------------------------------------------------------------------

def get_query_engine() -> BaseQueryEngine:
    """
    สร้าง RAG Query Engine:
    - OpenSearch Vector Store
    - Hybrid Search (Vector + BM25)
    - BAAI Reranker
    """
    # Lazy load models ถ้ายังไม่ได้โหลด
    setup_global_settings()
    
    print("\n" + "=" * 60)
    print("Building Query Engine...")
    print("=" * 60)
    
    try:
        print("\n[1/5] Connecting to OpenSearch...")
        vector_store = get_vector_store()
        print("✓ OpenSearch connected")
        
        print("\n[2/5] Loading index from vector store...")
        index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
        print("✓ Index loaded")
        
        print("\n[3/5] Loading Reranker model...")
        reranker = SentenceTransformerRerank(
            model=config.RERANKER_MODEL_NAME,
            top_n=3
        )
        print("✓ Reranker loaded")
        
        print("\n[4/5] Creating retriever...")
        retriever = index.as_retriever(
            vector_store_query_mode=VectorStoreQueryMode.HYBRID,
            similarity_top_k=10
        )
        print("✓ Retriever created")
        
        print("\n[5/5] Creating response synthesizer...")
        synthesizer = SimpleSummarize(
            llm=Settings.llm,
            text_qa_template=THAI_QA_TEMPLATE
        )
        print("✓ Synthesizer created")
        
        print("\n[Final] Assembling query engine...")
        query_engine = RetrieverQueryEngine(
            retriever=retriever,
            node_postprocessors=[reranker],
            response_synthesizer=synthesizer
        )
        
        print("\n" + "=" * 60)
        print("Query Engine built successfully ✓")
        print("=" * 60 + "\n")
        
        return query_engine
        
    except Exception as e:
        print(f"\n[ERROR] Failed to build Query Engine: {e}")
        import traceback
        traceback.print_exc()
        raise
