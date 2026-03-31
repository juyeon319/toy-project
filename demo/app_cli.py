import os
import time
import pickle
import hashlib
import pymupdf4llm

from kiwipiepy import Kiwi
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
import ollama
from collections import deque

model = "exaone3.5:7.8b"
EMBED_MODEL = "intfloat/multilingual-e5-small"
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 150
DB_DIR = "./chroma_db"
CACHE_DIR = "./cache"
EMBED_BATCH = 64

# Kiwi 초기화 (전역)
kiwi = Kiwi()


def get_file_hash(file_path):
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


# ─────────────────────────────────────────
# [추가] 형태소 분석 유틸
# ─────────────────────────────────────────

# 문장 경계 기반 분리 (청킹용)
def split_sentences(text: str) -> list[str]:
    """Kiwi로 문장 단위 분리."""
    sentences = kiwi.split_into_sents(text)
    return [s.text for s in sentences]


# 명사 추출 (쿼리 보강용)
NOUN_TAGS = {"NNG", "NNP", "NNB", "SL"}  # 일반명사, 고유명사, 의존명사, 외래어

def extract_nouns(text: str) -> list[str]:
    """Kiwi로 명사 추출."""
    tokens = kiwi.analyze(text)[0][0]  # 최적 분석 결과
    return [tok.form for tok in tokens if tok.tag in NOUN_TAGS]


# ─────────────────────────────────────────
# 1. PDF 로드 및 청킹
# ─────────────────────────────────────────
def load_pdf(file_path):
    print(f"PDF 마크다운 변환 중: {file_path}")
    pdf_data = pymupdf4llm.to_markdown(file_path)
    text = "".join(pdf_data)
    print(f"변환 완료, 텍스트 길이: {len(text):,}자")
    return text


def split_text(text: str) -> list[str]:
    """
    1단계: Kiwi로 문장 경계 분리
    2단계: RecursiveCharacterTextSplitter로 최대 길이 보정
    3단계: 빈 청크 제거
    → 문장을 자르지 않으면서 CHUNK_SIZE를 초과하지 않음
    """
    print("문장 경계 분석 중 (Kiwi)...")
    sentences = split_sentences(text)
    sentence_text = "\n".join(sentences)  # 문장 경계를 개행으로 표시

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n", "。", ".", " ", ""],  # 개행(문장경계) 우선 분리
    )
    chunks = text_splitter.split_text(sentence_text)

    # 빈 청크 및 공백만 있는 청크 제거
    chunks = [c for c in chunks if c.strip()]
    print(f"청킹 완료: {len(chunks):,}개 청크")
    return chunks


# ─────────────────────────────────────────
# 2. 임베딩 (배치 처리 + 캐시)
# ─────────────────────────────────────────
def embed_chunks(chunks, embedder, file_hash):
    os.makedirs(CACHE_DIR, exist_ok=True)
    # 캐시 키에 청크 수를 포함 → 청킹 결과가 바뀌면 자동으로 재생성
    cache_key = f"{file_hash}_{len(chunks)}"
    cache_path = os.path.join(CACHE_DIR, f"{cache_key}.pkl")

    if os.path.exists(cache_path):
        print("캐시에서 임베딩 로드 중...")
        with open(cache_path, "rb") as f:
            embeddings = pickle.load(f)
        if len(embeddings) == len(chunks):
            print(f"완료 ({len(embeddings):,}개)")
            return embeddings
        else:
            print(f"캐시 불일치 (캐시:{len(embeddings)} / 청크:{len(chunks)}) → 재생성")

    print(f"임베딩 생성 중... (배치 크기: {EMBED_BATCH})")
    start = time.time()
    embeddings = []
    total = len(chunks)

    for i in range(0, total, EMBED_BATCH):
        batch = chunks[i:i + EMBED_BATCH]
        batch_emb = embedder.encode(batch, convert_to_tensor=False, show_progress_bar=False)
        embeddings.extend(batch_emb)
        done = min(i + EMBED_BATCH, total)
        print(f"\r진행: {done:,}/{total:,} ({done / total * 100:.0f}%)", end="", flush=True)

    print(f"\n임베딩 완료 ({time.time() - start:.1f}초)")

    with open(cache_path, "wb") as f:
        pickle.dump(embeddings, f)
    print(f"캐시 저장 완료: {cache_path}")

    return embeddings


# ─────────────────────────────────────────
# 3. 벡터 DB 저장
# ─────────────────────────────────────────
def build_vectorstore(chunks, embeddings):
    # 길이 불일치 사전 차단
    if len(chunks) != len(embeddings):
        raise ValueError(f"chunks({len(chunks)})와 embeddings({len(embeddings)}) 개수가 다릅니다.")

    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection("rag_collection")
    except Exception:
        pass
    collection = client.get_or_create_collection(name="rag_collection", metadata={"hnsw:space": "cosine"})

    print("벡터 DB 저장 중...")
    start = time.time()
    BATCH = 500

    for i in range(0, len(chunks), BATCH):
        batch_chunks = chunks[i:i + BATCH]
        batch_embs = embeddings[i:i + BATCH]
        collection.add(
            ids=[f"chunk_{j}" for j in range(i, i + len(batch_chunks))],
            embeddings=[e.tolist() for e in batch_embs],
            metadatas=[{"text": c} for c in batch_chunks],
        )
        print(f"\r저장: {min(i + BATCH, len(chunks)):,}/{len(chunks):,}", end="", flush=True)

    print(f"\nDB 저장 완료 ({time.time() - start:.1f}초) -> {DB_DIR}")
    return collection


def load_vectorstore():
    print("기존 DB 불러오는 중...")
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_collection(name="rag_collection")


# ─────────────────────────────────────────
# 4. 검색 함수 (쿼리 명사 보강)
# ─────────────────────────────────────────
def retrieve_docs(query: str, collection, embedder, top_k=3) -> list[str]:
    # 원본 쿼리 + 명사 추출 보강
    nouns = extract_nouns(query)
    if nouns:
        enriched_query = query + " " + " ".join(nouns)
        print(f"쿼리 보강: {enriched_query}")
    else:
        enriched_query = query

    start = time.time()
    query_embedding = embedder.encode(enriched_query, convert_to_tensor=False)
    print(f"임베딩 생성: {time.time() - start:.2f}초", end="  ")

    start = time.time()
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    print(f"벡터 검색: {time.time() - start:.2f}초")

    if not results["metadatas"]:
        return ["관련 문서를 찾을 수 없습니다."]

    return [doc["text"] for doc in results["metadatas"][0]]


# ─────────────────────────────────────────
# 5. 메시지 매니저
# ─────────────────────────────────────────
class MessageManager:
    def __init__(self):
        self._system_msg = {"role": "system", "content": ""}
        self.queue = deque(maxlen=10)

    def create_msg(self, role, content):
        return {"role": role, "content": content}

    def system_msg(self, content):
        self._system_msg = self.create_msg("system", content)

    def append_msg(self, content):
        self.queue.append(self.create_msg("user", content))

    def append_msg_by_assistant(self, content):
        self.queue.append(self.create_msg("assistant", content))

    def generate_prompt(self, retrieved_docs):
        docs = "\n".join(retrieved_docs)
        return [
            self._system_msg,
            {
                "role": "system",
                "content": f"문서 내용: {docs}\n질문에 대한 답변은 문서 내용을 기반으로 정확히 제공하시오.",
            },
        ] + list(self.queue)


msgManager = MessageManager()

msgManager.system_msg(
    "가장 마지막 'user'의 'content'에 대해 답변한다."
    "질문에 답할 때는 'system' 메시지 중 '문서 내용'에 명시된 부분을 우선 참고하여 정확히 답한다."
    "개행은 문장이 끝날때와 서로 다른 주제나 항목을 구분할 때 사용하며, 불필요한 개행은 넣지 않는다."
)


# ─────────────────────────────────────────
# 6. 답변 생성 함수
# ─────────────────────────────────────────
def generate_answer(query, retrieved_docs):
    start = time.time()
    msgManager.append_msg(query)

    print("답변: ", end="", flush=True)
    full_answer = ""

    msg = msgManager.generate_prompt(retrieved_docs)

    for response in ollama.chat(model=model, messages=msg, stream=True):
        chunk = response["message"]["content"]
        print(chunk, end="", flush=True)
        full_answer += chunk

    print()
    print(f"LLM 추론: {time.time() - start:.2f}초")
    return full_answer


# ─────────────────────────────────────────
# 7. 대화형 루프
# ─────────────────────────────────────────
def chat_loop(collection, embedder):
    print("RAG 챗봇 시작! 질문 입력 (종료하려면 'exit' 입력):")

    while True:
        query = input("> ")
        if query.lower() == "exit":
            print("챗봇 종료!")
            break

        start_time = time.time()
        retrieved_docs = retrieve_docs(query, collection, embedder, top_k=3)
        answer = generate_answer(query, retrieved_docs)
        msgManager.append_msg_by_assistant(answer)
        print(f"[총 소요 시간: {time.time() - start_time:.2f}초]\n")


# ─────────────────────────────────────────
# 실행
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("환경 구성 중.")
    embedder = SentenceTransformer(EMBED_MODEL)

    collection = None

    if os.path.exists(DB_DIR):
        choice = input("기존 DB 재사용할까요? (y/n): ").strip().lower()
        if choice == "y":
            try:
                collection = load_vectorstore()
                print("기존 DB 로드 완료")
            except Exception as e:
                print(f"DB 로드 실패: {e}")

    if collection is None:
        file_path = input("PDF 경로: ").strip().strip('"')
        if not os.path.exists(file_path):
            print("파일을 찾을 수 없습니다.")
            exit()

        file_hash = get_file_hash(file_path)
        start_time = time.time()

        raw_text = load_pdf(file_path)
        chunks = split_text(raw_text)
        embeddings = embed_chunks(chunks, embedder, file_hash)
        collection = build_vectorstore(chunks, embeddings)

        print(f"문서 준비 완료! 소요 시간: {time.time() - start_time:.2f}초")

    chat_loop(collection, embedder)