from pathlib import Path
import chromadb
import ollama
from pypdf import PdfReader

from config import (
    CHROMA_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBED_MODEL,
    NOTES_DIR,
)


def read_file(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return file_path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    return ""


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(cleaned), step):
        part = cleaned[start : start + chunk_size].strip()
        if part:
            chunks.append(part)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def build_index() -> None:
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    files = [
        p for p in sorted(NOTES_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in {".txt", ".md", ".pdf"}
    ]

    if not files:
        print(f"Brak plików (.txt, .md, .pdf) w folderze: {NOTES_DIR}")
        return

    all_ids: list[str] = []
    all_docs: list[str] = []
    all_meta: list[dict] = []

    for file_path in files:
        raw_text = read_file(file_path)
        chunks = chunk_text(raw_text)
        print(f"Plik '{file_path.name}': {len(chunks)} fragmentów")

        for idx, chunk in enumerate(chunks):
            all_ids.append(f"{file_path.name}::chunk_{idx}")
            all_docs.append(chunk)
            all_meta.append({"source": file_path.name, "chunk": idx})

    if not all_docs:
        print("Nie udało się wyciągnąć żadnego tekstu z plików.")
        return

    print(f"Generowanie embeddingów modelem '{EMBED_MODEL}'...")
    embed_response = ollama.embed(model=EMBED_MODEL, input=all_docs)
    embeddings = embed_response["embeddings"]

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    existing_names = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing_names:
        client.delete_collection(name=COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=all_ids,
        embeddings=embeddings,
        documents=all_docs,
        metadatas=all_meta,
    )
    print(f"Gotowe! Zapisano {len(all_docs)} fragmentów w '{CHROMA_PATH}'.")


if __name__ == "__main__":
    build_index()