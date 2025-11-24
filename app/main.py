# app/main.py
"""
RAG API with OpenSearch - Production Version
Uses opensearchpy directly (not llama-index wrapper) to avoid blocking issues
"""
import asyncio
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict
import os
import uuid
from datetime import datetime

from opensearchpy import OpenSearch
from opensearchpy.helpers import bulk

# Use existing extractors
from app.text_extractor import get_text_from_file
from app.ocr_service import get_text_from_pdf
import app.config as config

# Global variables for lazy loading
_embed_model = None
_opensearch_client = None
_llm_client = None
_reranker_model = None
INDEX_NAME = config.OPENSEARCH_INDEX

# Chat history storage (in-memory, session_id -> list of messages)
chat_sessions: Dict[str, List[Dict]] = {}

def get_embed_model():
    global _embed_model
    if _embed_model is None:
        print("[Embed] Loading embedding model...")
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        _embed_model = HuggingFaceEmbedding(model_name=config.EMBED_MODEL_NAME)
        print("[Embed] ✅ Embedding model loaded!")
    return _embed_model

def get_llm_client():
    """Get or create LLM client (OpenAI-compatible)"""
    global _llm_client
    if _llm_client is None:
        print("[LLM] Creating client...")
        from openai import OpenAI
        _llm_client = OpenAI(
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_API_BASE
        )
        print("[LLM] Client ready")
    return _llm_client

def get_reranker_model():
    """Get or create reranker model (lazy loading)"""
    global _reranker_model
    if _reranker_model is None:
        print("[Reranker] Loading model (this may take 10-30 seconds)...")
        from sentence_transformers import CrossEncoder
        _reranker_model = CrossEncoder(config.RERANKER_MODEL_NAME)
        print("[Reranker] ✅ Model loaded successfully!")
    return _reranker_model

def get_opensearch():
    """Get or create OpenSearch client (singleton with lazy loading)"""
    global _opensearch_client
    if _opensearch_client is None:
        print("[OpenSearch] Connecting...")
        
        # Parse endpoint properly - opensearchpy expects host without path
        # http://52.199.127.79/ptm-vectordb/ -> host:52.199.127.79, url_prefix:/ptm-vectordb
        
        _opensearch_client = OpenSearch(
            hosts=[{
                'host': '52.199.127.79',
                'port': 80,
                'url_prefix': '/ptm-vectordb',
                'use_ssl': False
            }],
            timeout=30,
            max_retries=2,
            retry_on_timeout=False
        )
        
        # Create index if not exists
        try:
            if not _opensearch_client.indices.exists(index=INDEX_NAME):
                index_body = {
                    "settings": {
                        "index": {
                            "knn": True,
                            "number_of_shards": 1,
                            "number_of_replicas": 0
                        }
                    },
                    "mappings": {
                        "properties": {
                            "embedding": {
                                "type": "knn_vector",
                                "dimension": config.OPENSEARCH_EMBEDDING_DIM,
                                "method": {
                                    "name": "hnsw",
                                    "space_type": "cosinesimil",
                                    "engine": "lucene"
                                }
                            },
                            "text": {"type": "text"},
                            "file_name": {"type": "keyword"},
                            "page": {"type": "integer"}
                        }
                    }
                }
                _opensearch_client.indices.create(index=INDEX_NAME, body=index_body)
                print(f"[OpenSearch] Index '{INDEX_NAME}' created")
            else:
                print(f"[OpenSearch] Index '{INDEX_NAME}' exists")
        except Exception as e:
            print(f"[OpenSearch] Index check/create: {e}")
    
    return _opensearch_client

def hybrid_search_with_rrf(opensearch, query_vec, query_text, top_k=10, rrf_k=60):
    """
    Hybrid search using Reciprocal Rank Fusion (RRF) to combine Vector + BM25 results
    
    Args:
        opensearch: OpenSearch client
        query_vec: Query embedding vector
        query_text: Query text for BM25
        top_k: Number of final results to return
        rrf_k: RRF constant (default 60, standard value)
    
    Returns:
        List of documents with RRF scores
    """
    if not config.USE_HYBRID_SEARCH or not query_text.strip():
        # Pure vector search
        search_body = {
            "size": top_k,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": query_vec,
                        "k": top_k
                    }
                }
            }
        }
        print(f"[Search] Vector-only search")
        response = opensearch.search(index=INDEX_NAME, body=search_body)
        hits = response.get("hits", {}).get("hits", [])
        return [{"_id": hit["_id"], "_source": hit["_source"], "score": hit["_score"]} for hit in hits]
    
    # --- 1. Vector Search ---
    print(f"[Search] Hybrid RRF search (k={rrf_k})")
    print("  [1/3] Running vector search...")
    vector_search = {
        "size": top_k * 2,  # Get more candidates for fusion
        "query": {
            "knn": {
                "embedding": {
                    "vector": query_vec,
                    "k": top_k * 2
                }
            }
        }
    }
    vector_response = opensearch.search(index=INDEX_NAME, body=vector_search)
    vector_hits = vector_response.get("hits", {}).get("hits", [])
    print(f"  -> Vector search found {len(vector_hits)} results")
    
    # --- 2. Keyword (BM25) Search ---
    print("  [2/3] Running keyword search...")
    keyword_search = {
        "size": top_k * 2,  # Get more candidates for fusion
        "query": {
            "match": {
                "text": {
                    "query": query_text
                }
            }
        }
    }
    keyword_response = opensearch.search(index=INDEX_NAME, body=keyword_search)
    keyword_hits = keyword_response.get("hits", {}).get("hits", [])
    print(f"  -> Keyword search found {len(keyword_hits)} results")
    
    # --- 3. Reciprocal Rank Fusion (RRF) ---
    print("  [3/3] Applying RRF fusion...")
    rrf_scores = {}
    
    # Calculate RRF scores from vector search (based on rank)
    for rank, hit in enumerate(vector_hits):
        doc_id = hit["_id"]
        if doc_id not in rrf_scores:
            rrf_scores[doc_id] = {"score": 0, "source": hit["_source"]}
        rrf_scores[doc_id]["score"] += 1 / (rrf_k + rank + 1)
    
    # Calculate RRF scores from keyword search (based on rank)
    for rank, hit in enumerate(keyword_hits):
        doc_id = hit["_id"]
        if doc_id not in rrf_scores:
            rrf_scores[doc_id] = {"score": 0, "source": hit["_source"]}
        rrf_scores[doc_id]["score"] += 1 / (rrf_k + rank + 1)
    
    # Sort by RRF score and get top_k
    sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1]["score"], reverse=True)[:top_k]
    
    # Format results
    final_results = [
        {
            "_id": doc_id,
            "_source": data["source"],
            "score": data["score"]
        }
        for doc_id, data in sorted_results
    ]
    
    print(f"  -> RRF fused {len(vector_hits)} + {len(keyword_hits)} -> {len(final_results)} results")
    if final_results:
        print(f"  -> Top 3 RRF scores: {[round(r['score'], 4) for r in final_results[:3]]}")
    
    return final_results

def rerank_results(reranker, query_text, results, top_k=5):
    """
    Rerank search results using cross-encoder
    
    Args:
        reranker: CrossEncoder model
        query_text: Query text
        results: List of search results with 'text' field
        top_k: Number of top results to return after reranking
    """
    if not config.USE_RERANKER or not results:
        return results[:top_k]
    
    # Prepare query-document pairs
    pairs = [[query_text, r["text"]] for r in results]
    
    # Get reranking scores
    scores = reranker.predict(pairs)
    
    # Sort by scores (descending)
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    
    # Return top_k results
    reranked = [results[i] for i in ranked_indices[:top_k]]
    
    print(f"[Rerank] Reranked {len(results)} -> {len(reranked)} results")
    return reranked

# Models
class UploadResponse(BaseModel):
    success: bool
    filename: str
    message: str

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
    source_count: int

class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    session_id: str
    answer: str
    source_count: int
    timestamp: str

# FastAPI app
app = FastAPI(
    title="RAG API with OpenSearch",
    version="1.0.0",
    description="RAG API supporting PDF, TXT, DOCX with OpenSearch vector database"
)

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "ok",
        "database": "opensearch",
        "index": INDEX_NAME,
        "supported_formats": [".pdf", ".txt", ".docx"]
    }

@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)):
    """Upload file and index to OpenSearch"""
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ['.pdf', '.txt', '.docx']:
        raise HTTPException(400, "Invalid file type")
    
    try:
        file_bytes = await file.read()
        print(f"[Upload] Got {len(file_bytes)} bytes")
        
        # Extract text (in thread)
        if ext == '.pdf':
            pages = await asyncio.to_thread(get_text_from_pdf, file_bytes)
        else:
            pages = await asyncio.to_thread(get_text_from_file, file_bytes, ext)
        
        if not pages:
            raise HTTPException(500, "No text extracted")
        
        print(f"[Upload] Extracted {len(pages)} pages")
        
        # Get models (in thread)
        embed_model = await asyncio.to_thread(get_embed_model)
        opensearch = await asyncio.to_thread(get_opensearch)
        
        # Create documents
        actions = []
        for page in pages:
            text = page.get('text', '').strip()
            if not text:
                continue
            
            embedding = await asyncio.to_thread(embed_model.get_text_embedding, text)
            
            doc = {
                "_index": INDEX_NAME,
                "_id": str(uuid.uuid4()),
                "_source": {
                    "embedding": embedding,
                    "text": text,
                    "file_name": file.filename,
                    "page": page.get('page_number', 1)
                }
            }
            actions.append(doc)
        
        # Bulk index (in thread)
        def do_bulk():
            success, failed = bulk(opensearch, actions, raise_on_error=False)
            opensearch.indices.refresh(index=INDEX_NAME)
            return success, failed
        
        success, failed = await asyncio.to_thread(do_bulk)
        
        print(f"[Upload] Indexed {success} documents, {len(failed)} failed")
        
        return UploadResponse(
            success=True,
            filename=file.filename,
            message=f"Indexed {success} chunks to OpenSearch"
        )
        
    except Exception as e:
        print(f"[Error] {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(500, str(e))

@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """Query from OpenSearch with hybrid search + reranking"""
    try:
        embed_model = await asyncio.to_thread(get_embed_model)
        opensearch = await asyncio.to_thread(get_opensearch)
        
        # Get query embedding
        query_vec = await asyncio.to_thread(embed_model.get_query_embedding, req.question)
        
        # Hybrid search with RRF (get more results for reranking)
        def do_search():
            return hybrid_search_with_rrf(opensearch, query_vec, req.question, top_k=10, rrf_k=60)
        
        results_with_scores = await asyncio.to_thread(do_search)
        
        if not results_with_scores:
            return QueryResponse(answer="No results found", source_count=0)
        
        # Extract results (already have _source from RRF function)
        results = [item["_source"] for item in results_with_scores]
        
        # Rerank results if enabled
        if config.USE_RERANKER:
            reranker = await asyncio.to_thread(get_reranker_model)
            results = await asyncio.to_thread(rerank_results, reranker, req.question, results, top_k=3)
        else:
            results = results[:3]
        
        # Simple answer
        context = "\n\n".join([r["text"] for r in results])
        answer = f"Found {len(results)} relevant chunks. First chunk: {results[0]['text'][:200]}..."
        
        print(f"[Query] ✅ Returning {len(results)} results")
        return QueryResponse(answer=answer, source_count=len(results))
        
    except Exception as e:
        print(f"[Error] {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(500, str(e))

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Chat with document context and conversation history"""
    try:
        # Initialize session if not exists
        if req.session_id not in chat_sessions:
            chat_sessions[req.session_id] = []
            print(f"[Chat] New session: {req.session_id}")
        
        # Get models
        embed_model = await asyncio.to_thread(get_embed_model)
        opensearch = await asyncio.to_thread(get_opensearch)
        llm_client = await asyncio.to_thread(get_llm_client)
        
        # Get query embedding
        query_vec = await asyncio.to_thread(embed_model.get_query_embedding, req.message)
        
        # Hybrid search with RRF (get more results for reranking)
        def do_search():
            return hybrid_search_with_rrf(opensearch, query_vec, req.message, top_k=10, rrf_k=60)
        
        results_with_scores = await asyncio.to_thread(do_search)
        
        # Extract results and rerank if enabled
        if results_with_scores:
            results = [item["_source"] for item in results_with_scores]
            
            # Rerank results if enabled
            if config.USE_RERANKER:
                reranker = await asyncio.to_thread(get_reranker_model)
                results = await asyncio.to_thread(rerank_results, reranker, req.message, results, top_k=5)
            else:
                results = results[:5]
            
            # Build context from reranked results
            context_parts = []
            for i, result in enumerate(results, 1):
                context_parts.append(f"[ส่วนที่ {i}]:\n{result['text']}")
            context = "\n\n".join(context_parts)
        else:
            results = []
            context = "ไม่พบข้อมูลที่เกี่ยวข้อง"
        
        # Build conversation history
        history = chat_sessions[req.session_id]
        
        # Create prompt with context and history
        system_prompt = """คุณเป็น AI ผู้ช่วยที่ตอบคำถามจากเอกสาร โดยใช้ข้อมูลจากบริบทที่ให้มา
กรุณา:
1. ตอบคำถามอย่างชัดเจนและตรงประเด็น
2. อ้างอิงข้อมูลจากบริบทที่ให้มา
3. ถ้าไม่มีข้อมูลในบริบท ให้บอกว่าไม่พบข้อมูล
4. ตอบเป็นภาษาไทยหรือภาษาอังกฤษตามภาษาของคำถาม
5. คำนึงถึงประวัติการสนทนาก่อนหน้า"""

        messages = [{"role": "system", "content": system_prompt}]
        
        # Add conversation history
        for msg in history[-5:]:  # Last 5 messages
            messages.append({"role": "user", "content": msg["user"]})
            messages.append({"role": "assistant", "content": msg["assistant"]})
        
        # Add current query with context
        user_message = f"""บริบทจากเอกสาร:
{context}

คำถาม: {req.message}"""
        
        messages.append({"role": "user", "content": user_message})
        
        # Call LLM
        def call_llm():
            completion = llm_client.chat.completions.create(
                model=config.LLM_MODEL_NAME,
                messages=messages,
                temperature=0.7,
                max_tokens=1000
            )
            return completion.choices[0].message.content
        
        answer = await asyncio.to_thread(call_llm)
        
        # Save to history
        chat_sessions[req.session_id].append({
            "user": req.message,
            "assistant": answer,
            "timestamp": datetime.now().isoformat(),
            "source_count": len(results)
        })
        
        print(f"[Chat] Session {req.session_id}: {len(chat_sessions[req.session_id])} messages")
        print(f"[Chat] ✅ Returning answer with {len(results)} sources")
        
        return ChatResponse(
            session_id=req.session_id,
            answer=answer,
            source_count=len(results),
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        print(f"[Error] {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(500, str(e))

@app.get("/chat/{session_id}/history")
async def get_chat_history(session_id: str):
    """Get chat history for a session"""
    if session_id not in chat_sessions:
        raise HTTPException(404, "Session not found")
    
    return {
        "session_id": session_id,
        "message_count": len(chat_sessions[session_id]),
        "messages": chat_sessions[session_id]
    }

@app.delete("/chat/{session_id}")
async def delete_chat_session(session_id: str):
    """Delete a chat session"""
    if session_id in chat_sessions:
        del chat_sessions[session_id]
        return {"success": True, "message": f"Session {session_id} deleted"}
    raise HTTPException(404, "Session not found")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
