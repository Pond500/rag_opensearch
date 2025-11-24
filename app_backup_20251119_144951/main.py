# app/main.py (อัปเดต 3.0 - เพิ่ม /chat)

from fastapi import FastAPI, UploadFile, File, HTTPException
from contextlib import asynccontextmanager
import os

# --- LlamaIndex Imports ---
from llama_index.core.query_engine import BaseQueryEngine
from llama_index.core import Settings
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.chat_engine import CondenseQuestionChatEngine
from llama_index.core.llms import ChatMessage
from app.prompts import THAI_QA_TEMPLATE, THAI_CONDENSE_TEMPLATE
# --- Python Typing Imports ---
from typing import Optional, List, Dict 

# --- Our App Module Imports ---
import app.rag_pipeline as rag_pipeline
import app.config as config
from app.schemas import (
    UploadResponse,
    QueryRequest,
    QueryResponse,
    SourceNode,
    ChatRequest  # Import Schema ใหม่
)

# --- Global variable สำหรับ Query Engine ---
# (ใช้ Optional[...] เพื่อรองรับ Python 3.9)
query_engine: Optional[BaseQueryEngine] = None

# --- (NEW) Global variable สำหรับ Chat History ---
# นี่คือ In-Memory Store แบบง่ายๆ ครับ
# (ใน Production ควรใช้ Redis หรือ Database)
chat_histories: Dict[str, List[ChatMessage]] = {}


# --- Lifespan Manager (อัปเดต) ---
# ฟังก์ชันนี้จะรัน 1 ครั้งตอน FastAPI เริ่มทำงาน
@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- 1. โค้ดที่รันตอน Startup ---
    print("\n" + "🚀" * 30)
    print("Application is starting up...")
    print("🚀" * 30 + "\n")
    
    try:
        # ไม่โหลด embedding model ตอน startup เพื่อไม่ block event loop
        # จะทำ lazy loading ตอนใช้งานจริง
        print("✅ Application startup complete (lazy loading enabled)")
        print("Models will be loaded on first request")
        
    except Exception as e:
        print("\n" + "❌" * 30)
        print(f"FATAL ERROR during startup: {e}")
        print("❌" * 30 + "\n")
        import traceback
        traceback.print_exc()
        raise
    
    yield
    
    # --- 2. โค้ดที่รันตอน Shutdown ---
    print("\n" + "🛑" * 30)
    print("Application is shutting down...")
    print("🛑" * 30 + "\n")
    global query_engine
    query_engine = None
    chat_histories.clear() # (NEW) เคลียร์ memory เมื่อปิดแอป


# --- สร้างแอป FastAPI ---
app = FastAPI(
    title="RAG API Pipeline",
    description="API สำหรับ Indexing, Querying (Stateless), และ Chat (Stateful)",
    version="1.1.0",
    lifespan=lifespan
)


# --- Endpoint 1: Health Check (เหมือนเดิม) ---
@app.get("/health")
def health_check():
    """เช็กว่า API ทำงานอยู่หรือไม่"""
    return {"status": "ok"}


# --- Endpoint 2: Indexing (แก้เป็น sync เพื่อไม่ block event loop) ---
@app.post("/upload", response_model=UploadResponse)
def upload_file(file: UploadFile = File(...)):
    """
    Endpoint สำหรับอัปโหลดไฟล์ (PDF, TXT, DOCX)
    Note: ใช้ sync function เพราะ indexing เป็น CPU-bound operation
    """
    # ตรวจสอบ file extension
    allowed_extensions = ['.pdf', '.txt', '.docx']
    file_extension = os.path.splitext(file.filename)[1].lower()
    
    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid file type. Only {', '.join(allowed_extensions)} allowed."
        )

    try:
        # อ่านไฟล์เป็น bytes (sync version)
        file_bytes = file.file.read()
        
        print(f"Received file for indexing: {file.filename}")
        
        # เรียก index_file (รองรับหลาย format)
        success, metadata = rag_pipeline.index_file(file_bytes, file.filename)

        if success:
            return UploadResponse(
                success=True,
                filename=file.filename,
                message="File processed and indexed successfully.",
                extracted_metadata=metadata  # <-- (NEW) ส่ง metadata กลับไป
            )
        else:
            # ถ้า ocr_service หรือ indexing ล้มเหลว
            raise HTTPException(status_code=500, detail="Failed to process or index the file.")

    except Exception as e:
        print(f"[Error] Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")


# --- Endpoint 3: Querying (Stateless) (เหมือนเดิม) ---
@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """
    Endpoint สำหรับค้นหา (RAG) แบบ Stateless (ไม่มีความจำ)
    """
    global query_engine
    
    # สร้าง query_engine ครั้งแรกที่ใช้งาน (lazy loading)
    if query_engine is None:
        print("[Query] Creating Query Engine on first request...")
        query_engine = rag_pipeline.get_query_engine()

    try:
        print(f"Received query: {request.question}")
        
        # ใช้ .query (Sync)
        response = query_engine.query(request.question) 
        
        answer = str(response)
        source_nodes = []
        for node in response.source_nodes:
            source_nodes.append(SourceNode(
                file_name=node.metadata.get("file_name", "Unknown"),
                page_number=node.metadata.get("page_number", 0),
                score=node.get_score(),
                text_content=node.get_text()
            ))

        return QueryResponse(answer=answer, source_nodes=source_nodes)

    except Exception as e:
        print(f"[Error] Query failed: {e}")
        raise HTTPException(status_code=500, detail=f"An error occurred during query: {str(e)}")


@app.post("/chat", response_model=QueryResponse)
async def chat_endpoint(request: ChatRequest):
    """
    Endpoint สำหรับ Chat แบบ Stateful (มีหน่วยความจำ)
    """
    global query_engine, chat_histories
    
    # สร้าง query_engine ครั้งแรกที่ใช้งาน (lazy loading)
    if query_engine is None:
        print("[Chat] Creating Query Engine on first request...")
        query_engine = rag_pipeline.get_query_engine()
    
    try:
        print(f"Received chat for session: {request.session_id}")
        
        # 1. ดึงประวัติแชทเก่า (หรือสร้างใหม่ถ้าไม่มี)
        session_history = chat_histories.get(request.session_id, [])
        
        # 2. สร้าง Memory Buffer สำหรับ Session นี้
        memory = ChatMemoryBuffer.from_defaults(
            token_limit=8000,
            chat_history=session_history
        )
        
        # 3. สร้าง Chat Engine (CondenseQuestion)
        chat_engine = CondenseQuestionChatEngine.from_defaults(
            query_engine=query_engine,  # ส่ง query_engine แทน retriever
            memory=memory,
            llm=Settings.llm,
            condense_question_prompt=THAI_CONDENSE_TEMPLATE,
            verbose=True
        )

        
        # 4. ยิงคำถาม
        response = chat_engine.chat(request.question)
        
        # 5. บันทึกประวัติแชทล่าสุดกลับเข้า Store
        chat_histories[request.session_id] = memory.get_all()
        
        # 6. คืนค่า
        answer = str(response)
        source_nodes = []
        
        for node in response.source_nodes:
            source_nodes.append(SourceNode(
                file_name=node.metadata.get("file_name", "Unknown"),
                page_number=node.metadata.get("page_number", 0),
                score=node.get_score(),
                text_content=node.get_text()
            ))
        
        return QueryResponse(answer=answer, source_nodes=source_nodes)
        
    except Exception as e:
        print(f"[Error] Chat failed: {e}")
        raise HTTPException(status_code=500, detail=f"An error occurred during chat: {str(e)}")
