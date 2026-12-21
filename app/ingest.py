import os
from typing import List
from pypdf import PdfReader
from app.embeddings import embed_batch, embed_text
from app.vector_store import VectorStore


def extract_text(file_path: str) -> str:
    """Mengekstrak teks dari file .pdf atau membaca langsung file teks/.md/.json (Module 10)."""
    if file_path.lower().endswith(".pdf"):
        reader = PdfReader(file_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    """
    Memecah teks panjang menjadi potongan-potongan kecil (chunks) dengan overlap
    agar embedding lebih fokus dan konteks antar potongan tetap terjaga.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size harus lebih besar dari 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap harus bernilai >= 0 dan lebih kecil dari chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    text_len = len(cleaned)
    min_boundary = int(chunk_size * 0.6)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Cari batas baris/spasi terdekat agar kata tidak terpotong di tengah
        if end < text_len:
            newline_pos = cleaned.rfind("\n", start + min_boundary, end)
            space_pos = cleaned.rfind(" ", start + min_boundary, end)
            best_break = max(newline_pos, space_pos)
            if best_break > start:
                end = best_break

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        next_start = end - overlap
        start = next_start if next_start > start else end

    return chunks


def ingest_single_file(
    file_path: str,
    vector_store: VectorStore,
    index_name: str = "kb-documents",
    ollama_base_url: str = "http://ollama:11434",
    chunk_size: int = 1500,
    overlap: int = 250,
    doc_prefix: str = "",
    embed_model: str = "nomic-embed-text",
) -> int:
    """
    Mengekstrak, memecah (chunking), meng-embed (batch), dan menyimpan satu file ke OpenSearch.
    Menggunakan doc_id='{doc_prefix}{filename}__chunk_{idx}' agar idempotent.
    """
    vector_store.ensure_index(index_name)
    text = extract_text(file_path)
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return 0

    filename = os.path.basename(file_path)
    total_chunks = len(chunks)
    count = 0
    batch_size = 20

    for start_idx in range(0, total_chunks, batch_size):
        batch_chunks = chunks[start_idx:start_idx + batch_size]
        try:
            embeddings = embed_batch(batch_chunks, base_url=ollama_base_url, model=embed_model)
        except Exception:
            embeddings = [embed_text(c, base_url=ollama_base_url, model=embed_model) for c in batch_chunks]

        docs = [
            {
                "id": f"{doc_prefix}{filename}__chunk_{start_idx + offset}",
                "text": chunk,
                "embedding": emb,
                "metadata": {
                    "source": filename,
                    "chunk_index": start_idx + offset,
                    "total_chunks": total_chunks,
                },
            }
            for offset, (chunk, emb) in enumerate(zip(batch_chunks, embeddings))
        ]
        count += vector_store.bulk_index_documents(docs, index_name=index_name)

    return count


def ingest_documents(
    knowledge_base_path: str,
    vector_store: VectorStore,
    index_name: str = "kb-documents",
    ollama_base_url: str = "http://ollama:11434",
    chunk_size: int = 1500,
    overlap: int = 250,
    embed_model: str = "nomic-embed-text",
) -> int:
    """
    Menyimpan seluruh dokumen dalam folder knowledge base ke OpenSearch dengan chunking.
    Mengabaikan system_prompt.txt agar instruksi sistem tidak ikut terambil sebagai konteks RAG.
    """
    vector_store.ensure_index(index_name)
    count = 0
    if not os.path.exists(knowledge_base_path):
        return 0

    for filename in sorted(os.listdir(knowledge_base_path)):
        if filename == "system_prompt.txt":
            continue
        file_path = os.path.join(knowledge_base_path, filename)
        if not os.path.isfile(file_path):
            continue
        try:
            count += ingest_single_file(
                file_path=file_path,
                vector_store=vector_store,
                index_name=index_name,
                ollama_base_url=ollama_base_url,
                chunk_size=chunk_size,
                overlap=overlap,
                embed_model=embed_model,
            )
        except Exception as e:
            print(f"Gagal meng-ingest {filename}: {e}")
            continue

    return count
