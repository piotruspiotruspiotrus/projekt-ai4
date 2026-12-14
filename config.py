from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
NOTES_DIR = BASE_DIR / "notatki"
CHROMA_PATH = str(BASE_DIR / "chroma_db")
COLLECTION_NAME = "notatki_szkolne"

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:latest"  # lub "qwen3:14b"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
TOP_K = 4