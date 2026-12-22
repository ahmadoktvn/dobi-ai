import json
import os
import re
from typing import Optional, List, Dict, Any, Literal
from fastapi import FastAPI, Request, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import httpx
import requests

from app.agent import build_dobi_agent
from app.embeddings import embed_text
from app.ingest import ingest_single_file
from app.observability import get_langfuse
from app.vector_store import VectorStore
from app.system_prompt import (
    SYSTEM_PROMPT_DOBI,
    SYSTEM_PROMPT_DOBI_NO_RAG,
    RECIPES_DATABASE,
    OFF_TOPIC_REFUSAL,
    is_greeting_or_chitchat,
    has_culinary_intent,
    is_followup_question,
    is_query_allowed,
    build_recipe_context,
    generate_local_fallback_response,
    normalize_text
)

# Inisialisasi FastAPI App
app = FastAPI(
    title="Dobi AI - RAG Smart Recipe Assistant",
    description="Asisten resep masakan pintar berbasis RAG, OpenSearch Vector DB, dan Llama 3.2 3B",
    version="1.0.0"
)

# Konfigurasi Template Jinja2
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# Konfigurasi Koneksi Ollama & OpenSearch
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_GENERATE_URL = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
KNOWLEDGE_BASE_PATH = os.environ.get("KNOWLEDGE_BASE_PATH", "/app/knowledge-base")
OPENSEARCH_BASE_URL = os.getenv("OPENSEARCH_BASE_URL", "http://opensearch:9200")
OPENSEARCH_INDEX = os.environ.get("OPENSEARCH_INDEX", "recipes-index")
KB_DOCS_INDEX = os.environ.get("KB_DOCS_INDEX", "kb-documents")
RAG_TOP_K = int(os.environ.get("RAG_TOP_K", "5"))
MAX_HISTORY_MESSAGES = int(os.environ.get("MAX_HISTORY_MESSAGES", "10"))
ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".txt", ".md"}

# Inisialisasi Vector Store OpenSearch
vector_store = VectorStore(base_url=OPENSEARCH_BASE_URL, index_name=OPENSEARCH_INDEX)
kb_vector_store = VectorStore(base_url=OPENSEARCH_BASE_URL, index_name=KB_DOCS_INDEX)

# ==============================================================================
# RETRIEVER (RAG: OpenSearch Vector Search + Knowledge Base Fallback)
# ==============================================================================
def retrieve_recipe_rag(user_query: str) -> Optional[Dict[str, Any]]:
    """
    Logika Pengambilan Dokumen Resep (RAG):
    1. Sapaan murni ("halo", "hai", dll) -> Jangan ambil resep apa pun!
    2. Cek apakah ada niat kuliner / bahan masakan.
    3. Cari di OpenSearch k-NN Vector DB (999 Resep Cookpad).
    4. Fallback ke basis data resep lokal jika OpenSearch tidak menemukan hasil relevan.
    """
    # Filter 1: Sapaan atau basa-basi santai
    if is_greeting_or_chitchat(user_query):
        return None

    # Tentukan ambang batas skor kemiripan:
    # Jika pengguna menyebutkan bahan/kuliner: ambang batas 0.65
    # Jika pertanyaan umum di luar makanan: ambang batas tinggi 0.82 agar tidak salah mencocokkan resep acak
    has_intent = has_culinary_intent(user_query)
    min_score_threshold = 0.65 if has_intent else 0.82

    # 1. k-NN Semantic Vector Search di OpenSearch
    try:
        query_vector = embed_text(user_query, base_url=OLLAMA_BASE_URL, model=OLLAMA_EMBED_MODEL)
        hits = vector_store.search(query_vector, k=1, min_score=min_score_threshold)
        if hits:
            top_hit = hits[0]
            meta = top_hit.get("metadata", {})
            raw_bahan = meta.get("bahan", "")
            raw_langkah = meta.get("langkah", "")

            # Parsing bahan dan langkah
            if ";" in raw_bahan:
                ingredients = [b.strip() for b in raw_bahan.split(";") if b.strip()]
            else:
                ingredients = [b.strip() for b in raw_bahan.split("\n") if b.strip()]

            steps = [s.strip() for s in raw_langkah.split("\n") if s.strip()]

            return {
                "id": top_hit.get("id"),
                "title": meta.get("judul", "Resep Pilihan"),
                "category": "Koleksi Resep Cookpad",
                "prep_time": "Praktis & Lezat",
                "portion": "Sesuai Porsi",
                "ingredients": ingredients or [raw_bahan],
                "steps": steps or [raw_langkah],
                "tips": f"Resep resmi Cookpad: {meta.get('url', '-')}",
                "url": meta.get("url", ""),
                "score": top_hit.get("score"),
                "source_type": "opensearch_vector_db"
            }
    except Exception:
        pass

    # 2. Fallback pencocokan kata kunci pada resep lokal (hanya jika ada niat kuliner)
    if not has_intent:
        return None

    normalized_query = normalize_text(user_query)
    query_tokens = set(normalized_query.split())
    best_match: Optional[Dict[str, Any]] = None
    highest_score = 0

    for recipe in RECIPES_DATABASE:
        score = 0
        norm_title = normalize_text(recipe["title"])
        if norm_title in normalized_query:
            score += 15
        title_tokens = set(norm_title.split())
        score += len(query_tokens.intersection(title_tokens)) * 4
        for kw in recipe.get("keywords", []):
            norm_kw = normalize_text(kw)
            if norm_kw in normalized_query:
                score += 6
            elif query_tokens.intersection(set(norm_kw.split())):
                score += 2

        if score > highest_score:
            highest_score = score
            best_match = recipe

    if highest_score >= 6 and best_match is not None:
        return best_match

    return None

# ==============================================================================
# PYDANTIC SCHEMAS
# ==============================================================================
class ChatRequest(BaseModel):
    message: str
    search_method: Literal["vector", "bm25", "hybrid"] = "hybrid"
    use_rag: bool = True

class ChatStreamRequest(BaseModel):
    messages: List[Dict[str, Any]] = []
    search_method: Literal["vector", "bm25", "hybrid"] = "hybrid"
    use_rag: bool = True

class ChatResponse(BaseModel):
    reply: str
    retrieved_recipe: Optional[str] = None
    source: str
    context_used: bool
    url: Optional[str] = None
    score: Optional[float] = None
    search_method: str = "hybrid"
    use_rag: bool = True

# ==============================================================================
# ROUTES & ENDPOINTS
# ==============================================================================
@app.get("/", response_class=HTMLResponse)
async def get_index(request: Request):
    """Merender antarmuka web modern Dobi AI."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "recipes": RECIPES_DATABASE,
            "ollama_url": OLLAMA_BASE_URL,
            "model_name": OLLAMA_MODEL
        }
    )

@app.get("/api/recipes")
async def get_recipes():
    """Mengembalikan daftar resep statis dari knowledge base."""
    return {
        "status": "success",
        "total": len(RECIPES_DATABASE),
        "data": [
            {
                "id": r["id"],
                "title": r["title"],
                "category": r["category"],
                "prep_time": r["prep_time"],
                "portion": r["portion"],
                "keywords": r.get("keywords", [])
            }
            for r in RECIPES_DATABASE
        ]
    }

@app.get("/api/vector-store/stats")
async def vector_store_stats():
    """Mengembalikan statistik dokumen di OpenSearch recipes-index."""
    return {
        "status": "success",
        "index_name": vector_store.index_name,
        "total_documents": vector_store.count(),
        "kb_index_name": kb_vector_store.index_name,
        "total_kb_chunks": kb_vector_store.count(),
        "vector_dimension": vector_store.dimension
    }

@app.get("/api/documents")
async def list_documents():
    """Mengembalikan daftar dokumen knowledge base yang tersedia (termasuk hasil upload)."""
    protected_files = {"system_prompt.txt", "recipes.json"}
    files = []
    if os.path.exists(KNOWLEDGE_BASE_PATH):
        for fname in sorted(os.listdir(KNOWLEDGE_BASE_PATH)):
            fpath = os.path.join(KNOWLEDGE_BASE_PATH, fname)
            if os.path.isfile(fpath) and fname != "system_prompt.txt":
                files.append({
                    "filename": fname,
                    "size_bytes": os.path.getsize(fpath),
                    "deletable": fname not in protected_files
                })
    return {
        "status": "success",
        "total_files": len(files),
        "total_kb_chunks": kb_vector_store.count(),
        "files": files
    }

def _delete_kb_chunks_by_source(filename: str) -> None:
    try:
        requests.post(
            f"{OPENSEARCH_BASE_URL}/{KB_DOCS_INDEX}/_delete_by_query?refresh=true",
            json={"query": {"term": {"metadata.source.keyword": filename}}},
            timeout=15
        )
    except Exception:
        pass

@app.put("/api/documents/{filename}")
async def update_document(filename: str, file: UploadFile = File(...)):
    """Memperbarui isi dokumen di folder knowledge-base dan meng-index ulang chunk-nya di OpenSearch."""
    safe_name = os.path.basename(filename)
    if safe_name in {"system_prompt.txt", "recipes.json"}:
        raise HTTPException(status_code=400, detail="File sistem inti tidak dapat diubah.")

    target_path = os.path.join(KNOWLEDGE_BASE_PATH, safe_name)
    if not os.path.isfile(target_path):
        raise HTTPException(status_code=404, detail="Dokumen tidak ditemukan.")

    if not file.filename:
        raise HTTPException(status_code=400, detail="Nama file pengganti tidak boleh kosong.")

    upload_ext = os.path.splitext(os.path.basename(file.filename))[1].lower()
    if upload_ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Format '{upload_ext}' tidak didukung. Gunakan .pdf, .txt, atau .md."
        )

    new_content = await file.read()
    if not new_content:
        raise HTTPException(status_code=400, detail="File pengganti kosong.")

    # Simpan cadangan sementara agar file asli tidak hilang jika proses re-indexing gagal.
    with open(target_path, "rb") as f:
        backup_content = f.read()

    # Jika ekstensi file pengganti berbeda, tetap pakai ekstensi asli agar extract_text() sesuai.
    target_ext = os.path.splitext(safe_name)[1].lower()
    if upload_ext != target_ext:
        raise HTTPException(
            status_code=400,
            detail=f"Ekstensi file pengganti ({upload_ext}) harus sama dengan dokumen asal ({target_ext})."
        )

    with open(target_path, "wb") as f:
        f.write(new_content)

    try:
        _delete_kb_chunks_by_source(safe_name)
        chunks_indexed = ingest_single_file(
            file_path=target_path,
            vector_store=kb_vector_store,
            index_name=KB_DOCS_INDEX,
            ollama_base_url=OLLAMA_BASE_URL,
            chunk_size=1500,
            overlap=250,
            embed_model=OLLAMA_EMBED_MODEL,
        )
        if chunks_indexed == 0:
            raise HTTPException(status_code=400, detail="Dokumen pengganti tidak memiliki teks yang dapat diekstrak.")
    except HTTPException:
        with open(target_path, "wb") as f:
            f.write(backup_content)
        ingest_single_file(
            file_path=target_path,
            vector_store=kb_vector_store,
            index_name=KB_DOCS_INDEX,
            ollama_base_url=OLLAMA_BASE_URL,
            chunk_size=1500,
            overlap=250,
            embed_model=OLLAMA_EMBED_MODEL,
        )
        raise
    except Exception as exc:
        with open(target_path, "wb") as f:
            f.write(backup_content)
        raise HTTPException(status_code=500, detail=f"Gagal memperbarui dokumen: {exc}")

    return {
        "status": "success",
        "updated": safe_name,
        "chunks_indexed": chunks_indexed,
        "total_kb_chunks": kb_vector_store.count()
    }

@app.delete("/api/documents/{filename}")
async def delete_document(filename: str):
    """Menghapus dokumen hasil upload dari folder knowledge-base dan OpenSearch."""
    safe_name = os.path.basename(filename)
    if safe_name in {"system_prompt.txt", "recipes.json"}:
        raise HTTPException(status_code=400, detail="File sistem inti tidak dapat dihapus.")

    target_path = os.path.join(KNOWLEDGE_BASE_PATH, safe_name)
    if not os.path.isfile(target_path):
        raise HTTPException(status_code=404, detail="Dokumen tidak ditemukan.")

    os.remove(target_path)
    _delete_kb_chunks_by_source(safe_name)

    return {
        "status": "success",
        "deleted": safe_name,
        "total_kb_chunks": kb_vector_store.count()
    }

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Endpoint Upload Dokumen (Module 16):
    Menerima file (.pdf, .txt, .md), menyimpan ke KNOWLEDGE_BASE_PATH,
    lalu langsung memecahnya (chunking) dan meng-index ke OpenSearch.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Nama file tidak boleh kosong.")

    raw_name = os.path.basename(file.filename)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_name)
    ext = os.path.splitext(safe_name)[1].lower()

    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Format '{ext}' tidak didukung. Gunakan .pdf, .txt, atau .md."
        )

    os.makedirs(KNOWLEDGE_BASE_PATH, exist_ok=True)
    dest_path = os.path.join(KNOWLEDGE_BASE_PATH, safe_name)
    already_exists = os.path.isfile(dest_path)

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="File yang diunggah kosong.")

    with open(dest_path, "wb") as f:
        f.write(content)

    # Hapus chunk lama terlebih dahulu agar re-upload file yang lebih pendek tidak menyisakan chunk usang.
    if already_exists:
        _delete_kb_chunks_by_source(safe_name)

    try:
        chunks_indexed = ingest_single_file(
            file_path=dest_path,
            vector_store=kb_vector_store,
            index_name=KB_DOCS_INDEX,
            ollama_base_url=OLLAMA_BASE_URL,
            chunk_size=1500,
            overlap=250,
            embed_model=OLLAMA_EMBED_MODEL,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal memproses dokumen: {exc}")

    if chunks_indexed == 0:
        raise HTTPException(status_code=400, detail="Dokumen tidak memiliki teks yang dapat diekstrak.")

    return {
        "status": "success",
        "filename": safe_name,
        "chunks_indexed": chunks_indexed,
        "total_kb_chunks": kb_vector_store.count()
    }

def _active_kb_sources() -> set:
    if not os.path.exists(KNOWLEDGE_BASE_PATH):
        return set()
    return {
        fname for fname in os.listdir(KNOWLEDGE_BASE_PATH)
        if fname != "system_prompt.txt" and os.path.isfile(os.path.join(KNOWLEDGE_BASE_PATH, fname))
    }

def retrieve_kb_chunks(
    user_query: str,
    k: int = 6,
    min_score: float = 0.58,
    search_method: str = "hybrid",
) -> List[Dict[str, Any]]:
    """Mencari chunk dokumen relevan di kb-documents dengan mode vector, bm25, atau hybrid (RRF)."""
    if is_greeting_or_chitchat(user_query) or not has_culinary_intent(user_query):
        return []
    active_sources = _active_kb_sources()
    if not active_sources:
        return []

    raw_hits: List[Dict[str, Any]] = []
    if search_method == "bm25":
        try:
            raw_hits = kb_vector_store.search_bm25(user_query, k=max(k * 3, 20))
        except Exception:
            raw_hits = []
    elif search_method == "vector":
        try:
            query_vector = embed_text(user_query, base_url=OLLAMA_BASE_URL, model=OLLAMA_EMBED_MODEL)
            raw_hits = kb_vector_store.search(query_vector, k=max(k * 3, 20), min_score=min_score)
        except Exception:
            raw_hits = []
    else:
        try:
            query_vector = embed_text(user_query, base_url=OLLAMA_BASE_URL, model=OLLAMA_EMBED_MODEL)
            raw_hits = kb_vector_store.search_hybrid(
                query_text=user_query,
                query_vector=query_vector,
                k=max(k * 3, 20),
                candidate_pool=20,
                rrf_k=60,
                min_vector_score=min_score,
            )
        except Exception:
            try:
                raw_hits = kb_vector_store.search_bm25(user_query, k=max(k * 3, 20))
            except Exception:
                raw_hits = []

    results: List[Dict[str, Any]] = []
    for h in raw_hits:
        meta = h.get("metadata", {})
        src = meta.get("source", "")
        if src not in active_sources:
            continue
        # Hindari recipes.json mendominasi hasil BM25 murni di atas dokumen PDF/MD/TXT.
        is_lexical_only = search_method == "bm25" or (
            search_method == "hybrid" and h.get("vector_score") is None
        )
        if is_lexical_only and src == "recipes.json":
            continue
        results.append(h)
        if len(results) >= k:
            break

    return results

def _build_chat_context(user_query: str, search_method: str = "hybrid") -> Dict[str, Any]:
    """Menjalankan RAG retrieval dan menyusun blok konteks prompt untuk /chat dan /chat/stream."""
    matched_recipe = retrieve_recipe_rag(user_query)
    kb_chunks = retrieve_kb_chunks(user_query, k=6, min_score=0.58, search_method=search_method)

    top_kb = kb_chunks[0] if kb_chunks else None
    if top_kb:
        if search_method == "vector":
            kb_score = float(top_kb.get("score") or 0.0)
        elif search_method == "hybrid":
            # Gunakan skor cosine jika ada agar perbandingan threshold dengan recipes-index tetap satu skala.
            vec_s = top_kb.get("vector_score")
            kb_score = float(vec_s) if vec_s is not None else 0.72
        else:
            kb_score = float(top_kb.get("score") or 0.0)
    else:
        kb_score = 0.0

    recipe_score_val = float(matched_recipe.get("score") or 0.0) if matched_recipe else 0.0
    explicit_doc_ref = any(
        w in user_query.lower()
        for w in ("dokumen", "buku", "pdf", "file", "upload", "catatan")
    )
    prioritize_kb = bool(kb_chunks) and (
        not matched_recipe
        or explicit_doc_ref
        or search_method == "bm25"
        or kb_score >= (recipe_score_val - 0.03)
    )

    context_used = (matched_recipe is not None) or bool(kb_chunks)
    if prioritize_kb and top_kb:
        src = top_kb.get("metadata", {}).get("source", "Dokumen Knowledge Base")
        recipe_title = f"Dokumen: {src}"
        recipe_url = None
        recipe_score = kb_score if search_method != "bm25" else None
    else:
        recipe_title = matched_recipe["title"] if matched_recipe else None
        recipe_url = matched_recipe.get("url") if matched_recipe else None
        recipe_score = matched_recipe.get("score") if matched_recipe else None

    context_blocks = []
    if prioritize_kb and kb_chunks:
        context_blocks.append(_format_kb_context(kb_chunks, "KONTEKS UTAMA DARI DOKUMEN UPLOAD"))
        if matched_recipe and not explicit_doc_ref and kb_score < 0.70:
            context_blocks.append(build_recipe_context(matched_recipe))
    else:
        if matched_recipe:
            context_blocks.append(build_recipe_context(matched_recipe))
        if kb_chunks:
            context_blocks.append(_format_kb_context(kb_chunks, "KONTEKS DOKUMEN KNOWLEDGE BASE"))

    if context_blocks:
        combined_context = "\n\n".join(context_blocks)
        user_content = f"{combined_context}\n\nPertanyaan pengguna: {user_query}"
    else:
        user_content = user_query

    return {
        "matched_recipe": matched_recipe,
        "kb_chunks": kb_chunks,
        "prioritize_kb": prioritize_kb,
        "context_used": context_used,
        "retrieved_recipe": recipe_title,
        "url": recipe_url,
        "score": recipe_score,
        "user_content": user_content,
        "search_method": search_method,
    }

def _format_kb_context(chunks: List[Dict[str, Any]], header: str) -> str:
    # Urutkan berdasarkan file dan nomor chunk agar resep multi-bagian terbaca berurutan.
    ordered = sorted(
        chunks,
        key=lambda c: (
            c.get("metadata", {}).get("source", ""),
            c.get("metadata", {}).get("chunk_index", 0),
        ),
    )
    kb_text = "\n\n".join(
        f"[{c.get('metadata', {}).get('source', 'dokumen')} | chunk {c.get('metadata', {}).get('chunk_index', 0)}]\n{c.get('text', '')}"
        for c in ordered
    )
    return f"[{header}]\nGunakan takaran dan langkah persis sesuai isi dokumen di bawah ini.\n{kb_text}\n[AKHIR KONTEKS DOKUMEN]"

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest):
    """
    Endpoint pemrosesan chat Dobi AI (non-streaming):
    1. Mengidentifikasi niat pengguna & RAG retrieval (resep Cookpad + dokumen upload)
    2. Menghubungkan ke Ollama Chat API (/api/chat) dengan role system & user
    3. Otomatis fallback jika Ollama sedang offline
    """
    user_query = payload.message.strip()
    if not user_query:
        raise HTTPException(status_code=400, detail="Pesan tidak boleh kosong.")

    if not is_query_allowed(user_query):
        return ChatResponse(
            reply=OFF_TOPIC_REFUSAL,
            retrieved_recipe=None,
            source="guardrail",
            context_used=False,
            url=None,
            score=None,
            search_method=payload.search_method,
            use_rag=payload.use_rag,
        )

    if payload.use_rag:
        ctx = _build_chat_context(user_query, search_method=payload.search_method)
        active_prompt = SYSTEM_PROMPT_DOBI
    else:
        ctx = {
            "matched_recipe": None,
            "kb_chunks": [],
            "prioritize_kb": False,
            "context_used": False,
            "retrieved_recipe": None,
            "url": None,
            "score": None,
            "user_content": user_query,
            "search_method": payload.search_method,
        }
        active_prompt = SYSTEM_PROMPT_DOBI_NO_RAG

    messages = [
        {"role": "system", "content": active_prompt},
        {"role": "user", "content": ctx["user_content"]},
    ]

    ollama_payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "num_ctx": 4096,
            "num_predict": 1400,
            "temperature": 0.7
        }
    }

    try:
        response = requests.post(
            OLLAMA_CHAT_URL,
            json=ollama_payload,
            timeout=180
        )

        if response.status_code == 200:
            result_json = response.json()
            reply_text = result_json.get("message", {}).get("content", "").strip()
            if not reply_text:
                reply_text = result_json.get("response", "").strip()

            return ChatResponse(
                reply=reply_text,
                retrieved_recipe=ctx["retrieved_recipe"],
                source="ollama_chat",
                context_used=ctx["context_used"],
                url=ctx["url"],
                score=ctx["score"],
                search_method=ctx["search_method"],
                use_rag=payload.use_rag,
            )
        else:
            fallback_text = generate_local_fallback_response(
                user_query,
                None if ctx["prioritize_kb"] else ctx["matched_recipe"],
                ctx["kb_chunks"],
            )
            return ChatResponse(
                reply=fallback_text,
                retrieved_recipe=ctx["retrieved_recipe"],
                source="local_fallback_on_ollama_error",
                context_used=ctx["context_used"],
                url=ctx["url"],
                score=ctx["score"],
                search_method=ctx["search_method"],
                use_rag=payload.use_rag,
            )

    except requests.exceptions.RequestException:
        fallback_text = generate_local_fallback_response(
            user_query,
            None if ctx["prioritize_kb"] else ctx["matched_recipe"],
            ctx["kb_chunks"],
        )
        return ChatResponse(
            reply=fallback_text,
            retrieved_recipe=ctx["retrieved_recipe"],
            source="local_knowledge_base",
            context_used=ctx["context_used"],
            url=ctx["url"],
            score=ctx["score"],
            search_method=ctx["search_method"],
            use_rag=payload.use_rag,
        )

@app.post("/chat/stream")
async def chat_stream_endpoint(payload: ChatStreamRequest):
    """
    Endpoint chat streaming & multi-turn (Module 8, 18, 19):
    Mengirim respons NDJSON token demi token dari Ollama /api/chat dengan windowing 10 pesan
    dan pilihan search_method ('vector' | 'bm25' | 'hybrid').
    """
    if not payload.messages:
        raise HTTPException(status_code=400, detail="messages harus non-kosong")

    last_msg = payload.messages[-1]
    last_role = last_msg.get("role") if isinstance(last_msg, dict) else getattr(last_msg, "role", None)
    if last_role != "user":
        raise HTTPException(status_code=400, detail="elemen terakhir harus role 'user'")

    user_query = str(last_msg.get("content", "")).strip()
    if not user_query:
        raise HTTPException(status_code=400, detail="Pesan terakhir tidak boleh kosong.")

    if not is_query_allowed(user_query):
        lf = get_langfuse()
        if lf:
            t = lf.trace(
                name="chat_stream",
                input=user_query,
                metadata={"search_method": payload.search_method, "use_rag": payload.use_rag},
            )
            t.update(output=OFF_TOPIC_REFUSAL, metadata={"source": "guardrail", "use_rag": payload.use_rag})
            lf.flush()
        async def guardrail_stream():
            yield json.dumps({
                "type": "meta",
                "retrieved_recipe": None,
                "context_used": False,
                "url": None,
                "score": None,
                "search_method": payload.search_method,
                "use_rag": payload.use_rag,
                "source": "guardrail",
            }) + "\n"
            yield json.dumps({"type": "token", "content": OFF_TOPIC_REFUSAL}) + "\n"
            yield json.dumps({"type": "done"}) + "\n"
        return StreamingResponse(guardrail_stream(), media_type="application/x-ndjson")

    lf = get_langfuse()
    trace = lf.trace(
        name="chat_stream",
        input=user_query,
        metadata={"search_method": payload.search_method, "use_rag": payload.use_rag},
    ) if lf else None

    # Windowing riwayat multi-turn (maksimal 10 pesan terakhir, sesuai Module 8).
    window = payload.messages[-MAX_HISTORY_MESSAGES:]
    history_messages: List[Dict[str, str]] = []
    for msg in window[:-1]:
        role = msg.get("role")
        content = str(msg.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            history_messages.append({"role": role, "content": content})

    # Lewati RAG jika mode Chatbot Biasa (use_rag=False) atau pertanyaan lanjutan/modifikasi resep.
    rag_span = trace.span(
        name="rag_retrieval",
        input={"query": user_query, "search_method": payload.search_method, "use_rag": payload.use_rag},
    ) if trace else None
    if not payload.use_rag:
        ctx = {
            "matched_recipe": None,
            "kb_chunks": [],
            "prioritize_kb": False,
            "context_used": False,
            "retrieved_recipe": None,
            "url": None,
            "score": None,
            "user_content": user_query,
            "search_method": payload.search_method,
        }
        active_prompt = SYSTEM_PROMPT_DOBI_NO_RAG
        if rag_span:
            rag_span.end(output={"skipped": True, "reason": "use_rag_false"})
    elif is_followup_question(user_query, history_messages):
        ctx = {
            "matched_recipe": None,
            "kb_chunks": [],
            "prioritize_kb": False,
            "context_used": False,
            "retrieved_recipe": None,
            "url": None,
            "score": None,
            "user_content": user_query,
            "search_method": payload.search_method,
        }
        active_prompt = SYSTEM_PROMPT_DOBI
        if rag_span:
            rag_span.end(output={"skipped": True, "reason": "followup_question"})
    else:
        ctx = _build_chat_context(user_query, search_method=payload.search_method)
        active_prompt = SYSTEM_PROMPT_DOBI
        if rag_span:
            rag_span.end(output={
                "context_used": ctx["context_used"],
                "retrieved_recipe": ctx["retrieved_recipe"],
                "score": ctx["score"],
                "kb_chunks_count": len(ctx["kb_chunks"]),
            })
    ollama_messages = (
        [{"role": "system", "content": active_prompt}]
        + history_messages
        + [{"role": "user", "content": ctx["user_content"]}]
    )

    ollama_payload = {
        "model": OLLAMA_MODEL,
        "messages": ollama_messages,
        "stream": True,
        "options": {
            "num_ctx": 4096,
            "num_predict": 1400,
            "temperature": 0.7,
        },
    }

    async def event_stream():
        meta_base = {
            "type": "meta",
            "retrieved_recipe": ctx["retrieved_recipe"],
            "context_used": ctx["context_used"],
            "url": ctx["url"],
            "score": ctx["score"],
            "search_method": ctx["search_method"],
            "use_rag": payload.use_rag,
        }
        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                async with client.stream("POST", OLLAMA_CHAT_URL, json=ollama_payload) as resp:
                    if resp.status_code != 200:
                        fallback_text = generate_local_fallback_response(
                            user_query,
                            None if ctx["prioritize_kb"] else ctx["matched_recipe"],
                            ctx["kb_chunks"],
                        )
                        yield json.dumps({**meta_base, "source": "local_fallback_on_ollama_error"}) + "\n"
                        yield json.dumps({"type": "token", "content": fallback_text}) + "\n"
                        yield json.dumps({"type": "done"}) + "\n"
                        return

                    yield json.dumps({**meta_base, "source": "ollama_chat"}) + "\n"
                    generation = trace.generation(
                        name="ollama_chat_stream",
                        model=OLLAMA_MODEL,
                        input=ollama_messages,
                    ) if trace else None
                    collected_tokens: List[str] = []
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        token = chunk.get("message", {}).get("content", "")
                        if token:
                            collected_tokens.append(token)
                            yield json.dumps({"type": "token", "content": token}) + "\n"
                        if chunk.get("done"):
                            break
                    full_text = "".join(collected_tokens)
                    if generation:
                        generation.end(output=full_text)
                    if trace:
                        trace.update(output=full_text, metadata={"source": "ollama_chat"})
                    if lf:
                        lf.flush()
                    yield json.dumps({"type": "done"}) + "\n"
        except httpx.HTTPError:
            fallback_text = generate_local_fallback_response(
                user_query,
                None if ctx["prioritize_kb"] else ctx["matched_recipe"],
                ctx["kb_chunks"],
            )
            yield json.dumps({**meta_base, "source": "local_knowledge_base"}) + "\n"
            yield json.dumps({"type": "token", "content": fallback_text}) + "\n"
            yield json.dumps({"type": "done"}) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")

@app.post("/chat/agent")
async def chat_agent_endpoint(payload: ChatRequest):
    """
    Endpoint agentic berbasis LangGraph (Module 24) + tracing Langfuse (Module 21).
    Menggunakan tool-calling 'cari_resep_rag' (Hybrid Search RRF + resep Cookpad).
    """
    user_query = payload.message.strip()
    if not user_query:
        raise HTTPException(status_code=400, detail="Pesan tidak boleh kosong.")

    if not is_query_allowed(user_query):
        return {
            "reply": OFF_TOPIC_REFUSAL,
            "tools_used": [],
            "source": "guardrail",
            "search_method": payload.search_method,
            "trace_id": None,
        }

    lf = get_langfuse()
    trace = lf.trace(
        name="chat_agent",
        input=user_query,
        metadata={"search_method": payload.search_method},
    ) if lf else None

    def _rag_tool_runner(query: str) -> str:
        ctx = _build_chat_context(query, search_method=payload.search_method)
        blocks = []
        if ctx["matched_recipe"]:
            blocks.append(build_recipe_context(ctx["matched_recipe"]))
        if ctx["kb_chunks"]:
            blocks.append(_format_kb_context(ctx["kb_chunks"], "KONTEKS DOKUMEN KNOWLEDGE BASE"))
        if not blocks:
            return "Tidak ditemukan resep atau dokumen relevan di knowledge base Dobi AI."
        return "\n\n".join(blocks)

    agent = build_dobi_agent(
        rag_search_fn=_rag_tool_runner,
        ollama_base_url=OLLAMA_BASE_URL,
        model_name=OLLAMA_MODEL,
        trace=trace,
    )

    try:
        result = agent.invoke(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_DOBI},
                    {"role": "user", "content": user_query},
                ],
                "tools_used": [],
            }
        )
        reply = result["messages"][-1].get("content", "").strip()
        tools_used = result.get("tools_used", [])
        if trace:
            trace.update(output=reply, metadata={"tools_used": tools_used, "source": "langgraph_agent"})
        if lf:
            lf.flush()
        return {
            "reply": reply,
            "tools_used": tools_used,
            "source": "langgraph_agent",
            "search_method": payload.search_method,
            "trace_id": trace.id if trace else None,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal menjalankan LangGraph agent: {exc}")

@app.get("/health")
async def health_check():
    """Health check endpoint untuk Docker dan monitoring."""
    return {
        "status": "healthy",
        "service": "Dobi AI Recipe Assistant",
        "ollama_chat_target": OLLAMA_CHAT_URL,
        "opensearch_target": OPENSEARCH_BASE_URL,
        "opensearch_recipes_count": vector_store.count(),
        "knowledge_base_recipes": len(RECIPES_DATABASE)
    }
