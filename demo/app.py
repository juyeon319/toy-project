import os
import time
import asyncio
import json
from fastapi import FastAPI, UploadFile, File, Request, BackgroundTasks
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import shutil
import chromadb

# 기존 app_cli.py 로직을 가져와서 재사용합니다.
from app_cli import (
    get_file_hash, load_pdf, split_text, embed_chunks,
    build_vectorstore, load_vectorstore, retrieve_docs,
    SentenceTransformer, EMBED_MODEL, DB_DIR, CACHE_DIR,
    MessageManager
)
import ollama

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# static 경로 연결
app.mount("/static", StaticFiles(directory="static"), name="static")

# 상태 관리를 위한 전역 클래스
class AppState:
    def __init__(self):
        self.collection = None
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.pdf_name = ""
        self.chunk_count = 0
        self.msg_manager = MessageManager()
        self.msg_manager.system_msg(
            "가장 마지막 'user'의 'content'에 대해 답변한다."
            "질문에 답할 때는 'system' 메시지 중 '문서 내용'에 명시된 부분을 우선 참고하여 정확히 답한다."
            "개행은 문장이 끝날때와 서로 다른 주제나 항목을 구분할 때 사용하며, 불필요한 개행은 넣지 않는다."
        )
        self.stop_requested = False

state = AppState()

# 서버 시작 시 기존 벡터 DB가 있으면 로드
if os.path.exists(DB_DIR):
    try:
        state.collection = load_vectorstore()
        state.chunk_count = state.collection.count()
        state.pdf_name = "DB에서 로드됨"
        print("기존 DB 로드 완료!")
    except Exception as e:
        print("DB 로드 실패:", e)

@app.get("/")
def read_root():
    from fastapi.responses import FileResponse
    return FileResponse("static/index.html")

@app.get("/api/status")
def get_status():
    return {
        "ready": state.collection is not None,
        "pdf_name": state.pdf_name,
        "chunk_count": state.chunk_count,
        "messages": list(state.msg_manager.queue)
    }

@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    async def event_stream():
        try:
            filename = file.filename
            file_path = f"./{filename}"
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            yield f"data: {json.dumps({'step': 'hash', 'msg': '파일 해시 생성 중...'})}\n\n"
            await asyncio.sleep(0.05)
            file_hash = get_file_hash(file_path)
            
            yield f"data: {json.dumps({'step': 'parse', 'msg': 'PDF 마크다운 변환 중 (pymupdf4llm)...'})}\n\n"
            await asyncio.sleep(0.05)
            raw_text = load_pdf(file_path)
            
            yield f"data: {json.dumps({'step': 'chunk', 'msg': '텍스트 청킹 중...'})}\n\n"
            await asyncio.sleep(0.05)
            chunks = split_text(raw_text)
            state.chunk_count = len(chunks)
            state.pdf_name = filename
            
            yield f"data: {json.dumps({'step': 'embed', 'msg': '임베딩 생성 중...'})}\n\n"
            await asyncio.sleep(0.05)
            embeddings = embed_chunks(chunks, state.embedder, file_hash)
            
            yield f"data: {json.dumps({'step': 'db', 'msg': '벡터 DB 저장 중...'})}\n\n"
            await asyncio.sleep(0.05)
            state.collection = build_vectorstore(chunks, embeddings)
            
            yield f"data: {json.dumps({'step': 'done', 'filename': filename, 'chunks': len(chunks), 'msg': '처리 완료!'})}\n\n"
            os.remove(file_path)
        except Exception as e:
            yield f"data: {json.dumps({'step': 'error', 'msg': str(e)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


class ChatRequest(BaseModel):
    query: str
    top_k: int = 3

@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    state.stop_requested = False
    
    async def chat_stream():
        try:
            if not state.collection:
                yield f"data: {json.dumps({'error': '문서가 업로드되지 않았습니다.'})}\n\n"
                return

            # 문서 검색
            retrieved_docs = retrieve_docs(req.query, state.collection, state.embedder, top_k=req.top_k)
            
            state.msg_manager.append_msg(req.query)
            msg = state.msg_manager.generate_prompt(retrieved_docs)
            
            full_answer = ""
            # Ollama 스트리밍
            for response in ollama.chat(model="exaone3.5:7.8b", messages=msg, stream=True):
                if state.stop_requested:
                    break
                chunk = response["message"]["content"]
                full_answer += chunk
                # JSON 이스케이프 지원 (app.js에서 \\n을 개행으로 복원함)
                chunk_escaped = chunk.replace('\n', '\\n')
                yield f"data: {json.dumps({'chunk': chunk_escaped})}\n\n"
                await asyncio.sleep(0.01)
            
            if not state.stop_requested:
                state.msg_manager.append_msg_by_assistant(full_answer)
                
            yield f"data: {json.dumps({'done': True})}\n\n"
                
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(chat_stream(), media_type="text/event-stream")

@app.post("/api/reset")
def reset_chat():
    state.msg_manager = MessageManager()
    state.msg_manager.system_msg(
        "가장 마지막 'user'의 'content'에 대해 답변한다."
        "질문에 답할 때는 'system' 메시지 중 '문서 내용'에 명시된 부분을 우선 참고하여 정확히 답한다."
        "개행은 문장이 끝날때와 서로 다른 주제나 항목을 구분할 때 사용하며, 불필요한 개행은 넣지 않는다."
    )
    return {"status": "ok"}

@app.post("/api/reset-db")
def reset_db():
    state.collection = None
    state.pdf_name = ""
    state.chunk_count = 0
    try:
        client = chromadb.PersistentClient(path=DB_DIR)
        client.delete_collection("rag_collection")
    except Exception:
        pass
    reset_chat()
    if os.path.exists(CACHE_DIR):
        try:
            shutil.rmtree(CACHE_DIR)
        except Exception:
            pass
    return {"status": "ok"}

@app.post("/api/stop")
def stop_generation():
    state.stop_requested = True
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    print("\n\n=============================================")
    print("웹 서버가 시작되었습니다! 브라우저에서 아래 주소로 접속하세요:")
    print("👉 http://127.0.0.1:8000")
    print("=============================================\n")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
