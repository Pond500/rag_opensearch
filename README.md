# RAG API with OpenSearch

Retrieval-Augmented Generation (RAG) API ที่รองรับการอัพโหลดและค้นหาเอกสารหลายรูปแบบ (PDF, TXT, DOCX) โดยใช้ OpenSearch เป็น Vector Database

## 🎯 Features

- ✅ อัพโหลดไฟล์: PDF, TXT, DOCX
- ✅ Text Extraction: OCR สำหรับ PDF, Direct text extraction สำหรับ TXT/DOCX
- ✅ Vector Embeddings: BAAI/bge-m3 (1024 dimensions)
- ✅ Vector Database: OpenSearch with KNN search
- ✅ **Chat with History**: Session-based conversations with memory
- ✅ **LLM Integration**: PTM GPT OSS 120B for answer generation
- ✅ Async/Non-blocking: ใช้ asyncio.to_thread() ป้องกัน blocking
- ✅ Lazy Loading: โหลด embedding model เมื่อใช้งานครั้งแรก

## 🏗️ Architecture

```
┌─────────────┐
│   Client    │
└──────┬──────┘
       │
       ├─── POST /upload (PDF/TXT/DOCX)
       │         │
       │         ├─> Text Extraction
       │         │   ├─ PDF → Typhoon OCR
       │         │   ├─ TXT → Direct read
       │         │   └─ DOCX → python-docx
       │         │
       │         ├─> Embedding (BAAI/bge-m3)
       │         │
       │         └─> OpenSearch (Vector + Text)
       │
       └─── POST /query (Question)
                 │
                 ├─> Embedding (Question → Vector)
                 │
                 ├─> OpenSearch KNN Search
                 │
                 └─> Return relevant chunks
```

## 📁 Project Structure

```
rag_api_project/
├── app/
│   ├── __init__.py
│   ├── config.py           # Configuration
│   ├── main.py             # FastAPI app (main service)
│   ├── ocr_service.py      # PDF text extraction via Typhoon OCR
│   └── text_extractor.py   # TXT/DOCX text extraction
├── uploads/                # Uploaded files storage
├── requirements.txt        # Python dependencies
├── docker-compose.yml      # Docker setup (if needed)
└── README.md              # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# สร้าง virtual environment
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows

# ติดตั้ง packages
pip install -r requirements.txt
```

### 2. Configuration

แก้ไข `app/config.py` หรือสร้างไฟล์ `.env`:

```env
# OpenSearch
OPENSEARCH_ENDPOINT=http://52.199.127.79/ptm-vectordb
OPENSEARCH_INDEX=rag_documents

# LLM (ถ้าจะใช้ LLM generation)
LLM_API_BASE=https://tokenmind.abdul.in.th/v1
LLM_API_KEY=your-api-key
LLM_MODEL_NAME=ptm-gpt-oss-120b

# OCR Service
OCR_API_ENDPOINT=http://3.113.24.61/typhoon-ocr-service/v1/chat/completions
```

### 3. Run Server

```bash
# วิธีที่ 1: ใช้ uvicorn โดยตรง
uvicorn app.main:app --host 0.0.0.0 --port 8000

# วิธีที่ 2: รัน Python module
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000

# วิธีที่ 3: รัน Python file
python -m app.main
```

Server จะรันที่: `http://localhost:8000`

## 📚 API Endpoints

### 1. Health Check

```bash
GET /health
```

**Response:**
```json
{
  "status": "ok",
  "database": "opensearch",
  "index": "rag_documents",
  "supported_formats": [".pdf", ".txt", ".docx"]
}
```

### 2. Upload Document

```bash
POST /upload
Content-Type: multipart/form-data
```

**Request:**
```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@document.pdf"
```

**Response:**
```json
{
  "success": true,
  "filename": "document.pdf",
  "message": "Indexed 5 chunks to OpenSearch"
}
```

### 3. Query Documents (Simple)

```bash
POST /query
Content-Type: application/json
```

**Request:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "เอกสารนี้เกี่ยวกับอะไร"}'
```

**Response:**
```json
{
  "answer": "Found 3 relevant chunks. First chunk: งานอาวุธปืน...",
  "source_count": 3
}
```

### 4. Chat with History (NEW!)

```bash
POST /chat
Content-Type: application/json
```

**Request:**
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "user-123",
    "message": "เอกสารนี้เกี่ยวกับอะไร"
  }'
```

**Response:**
```json
{
  "session_id": "user-123",
  "answer": "เอกสารนี้เป็นคู่มือการขอใบอนุญาตมีและใช้อาวุธปืน...",
  "source_count": 4,
  "timestamp": "2025-11-19T16:05:44.701384"
}
```

**Follow-up Question (with history):**
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "user-123",
    "message": "ค่าธรรมเนียมเท่าไหร่"
  }'
```

### 5. Get Chat History

```bash
GET /chat/{session_id}/history
```

**Example:**
```bash
curl http://localhost:8000/chat/user-123/history
```

**Response:**
```json
{
  "session_id": "user-123",
  "message_count": 2,
  "messages": [
    {
      "user": "เอกสารนี้เกี่ยวกับอะไร",
      "assistant": "เอกสารนี้เป็นคู่มือ...",
      "timestamp": "2025-11-19T16:05:44.701289",
      "source_count": 4
    }
  ]
}
```

### 6. Delete Chat Session

```bash
DELETE /chat/{session_id}
```

**Example:**
```bash
curl -X DELETE http://localhost:8000/chat/user-123
```

## 🔧 Technical Details

### Vector Database: OpenSearch

- **Index Name**: `rag_documents`
- **Vector Dimension**: 1024
- **Vector Method**: HNSW (Hierarchical Navigable Small World)
- **Distance Metric**: Cosine Similarity
- **Stored Fields**:
  - `embedding`: Vector (1024 dim)
  - `text`: Original text
  - `file_name`: Source filename
  - `page`: Page number

### Embedding Model

- **Model**: BAAI/bge-m3
- **Dimension**: 1024
- **Type**: Multilingual (supports Thai + English)
- **Loading**: Lazy loading (โหลดเมื่อใช้งานครั้งแรก)

### Text Extraction

1. **PDF Files**:
   - ใช้ Typhoon OCR API
   - แปลง PDF → Images → OCR → Text
   - รองรับภาษาไทย

2. **TXT Files**:
   - Direct text read
   - Auto-detect encoding (utf-8, cp874, iso-8859-11)

3. **DOCX Files**:
   - ใช้ python-docx library
   - Extract text from paragraphs

### Search Method

**Current**: Pure Vector Search (KNN)
```python
{
  "query": {
    "knn": {
      "embedding": {
        "vector": [0.1, 0.2, ...],
        "k": 3
      }
    }
  }
}
```

**Current Features**:
- ✅ **LLM-based Answer Generation** - PTM GPT OSS 120B
- ✅ **Chat History** - Session-based conversations

**Future Enhancements**:
- ❌ Hybrid Search (Vector + Keyword) - ยังไม่ได้ implement
- ❌ Reranker - ยังไม่ได้ implement

## 📦 Dependencies

Key packages:
```
fastapi                 # Web framework
uvicorn                 # ASGI server
opensearch-py          # OpenSearch client
llama-index-embeddings-huggingface  # Embedding model
python-docx            # DOCX extraction
pdf2image              # PDF to image conversion
requests               # HTTP client
python-multipart       # File upload support
```

## 🐛 Known Issues & Solutions

### Issue 1: OpensearchVectorClient Blocking
**Problem**: llama-index's OpensearchVectorClient causes blocking on initialization

**Solution**: ใช้ opensearchpy โดยตรง แทนการใช้ llama-index wrapper

### Issue 2: Endpoint with Path
**Problem**: OpenSearch endpoint `http://host/path` ไม่สามารถ connect ได้

**Solution**: Parse endpoint เป็น:
```python
{
    'host': '52.199.127.79',
    'port': 80,
    'url_prefix': '/ptm-vectordb',
    'use_ssl': False
}
```

### Issue 3: Event Loop Blocking
**Problem**: Embedding model loading blocks event loop

**Solution**: 
- Lazy loading (โหลดครั้งแรกที่ใช้งาน)
- ใช้ `asyncio.to_thread()` สำหรับ CPU-bound operations

## 📈 Performance

### Initial Load Times (First Request Only):
- **Embedding Model**: ~10s (BAAI/bge-m3)
- **Reranker Model**: ~10-30s (BAAI/bge-reranker-v2-m3) ⚠️ ใหญ่กว่า
- **LLM Client**: <1s

### Request Times:
- **Upload Time**: ~0.2s - 13s (ขึ้นกับขนาดไฟล์)
- **Query Time (without reranker)**: ~0.5s - 2s
- **Query Time (with reranker)**: ~2s - 5s
- **Chat Response**: ~3s - 8s (รวม retrieval + reranking + LLM generation)

**Note**: ⏳ Request แรกจะช้าเพราะต้องโหลด models ทั้งหมด (~20-40s) แต่ request ถัดไปจะเร็วมาก!

## 🔐 Security Notes

⚠️ **Production Considerations**:
- ไม่มี authentication/authorization
- ไม่มี rate limiting
- ไม่มี file size validation
- API keys อยู่ใน config.py (ควรใช้ environment variables)
- ควรเพิ่ม HTTPS
- ควรเพิ่ม CORS settings

## 🚧 Future Enhancements

### High Priority
- [ ] Hybrid Search (Vector + BM25 keyword search)
- [ ] Reranker (BGE reranker v2-m3)
- [x] ~~LLM Integration for answer generation~~ ✅ Done
- [x] ~~Chat history/memory~~ ✅ Done
- [ ] Chunking strategy (ตอนนี้เก็บทั้งหน้า ไม่ได้ chunk)
- [ ] Persistent chat storage (ตอนนี้เก็บใน memory)

### Medium Priority
- [ ] Authentication & Authorization
- [ ] File validation & sanitization
- [ ] Rate limiting
- [ ] Logging & Monitoring
- [ ] Unit tests
- [ ] Streaming responses for chat

### Low Priority
- [ ] Document metadata extraction
- [ ] Batch upload
- [ ] Delete documents API
- [ ] Export chat history
- [ ] Chat analytics

## 📝 Development Notes

### การ Debug

```bash
# ดู logs
tail -f /tmp/uvicorn_v3.log

# ทดสอบ OpenSearch connection
python tests/smoke_opensearch.py
```

### การทดสอบ API

```bash
# Health check
curl http://localhost:8000/health

# Upload test
curl -X POST http://localhost:8000/upload \
  -F "file=@test.txt"

# Query test
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "test question"}'
```

## 📧 Contact & Support

- **Repository**: https://github.com/Pond500/mcp_rag
- **Issues**: Report bugs on GitHub Issues

---

**Last Updated**: November 19, 2025
**Version**: 1.0.0
