import sys
import chromadb
import ollama

from config import CHAT_MODEL, CHROMA_PATH, COLLECTION_NAME, EMBED_MODEL, TOP_K

SYSTEM_PROMPT = """Jesteś pomocnym asystentem AI.
Korzystaj przede wszystkim z podanych fragmentów KONTEKSTU, jeśli dotyczą pytania, ale możesz też uzupełniać odpowiedź własną wiedzą ogólną, gdy kontekst jest niepełny lub nie dotyczy tematu.
Odpowiadaj po polsku, konkretnie i naturalnie — nie pisz o braku informacji w notatkach, jeśli jesteś w stanie odpowiedzieć."""


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(name=COLLECTION_NAME)


def answer_question(question: str, top_k: int = TOP_K) -> dict:
    collection = get_collection()

    q_embed = ollama.embed(model=EMBED_MODEL, input=question)["embeddings"][0]
    results = collection.query(
        query_embeddings=[q_embed],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []
    distances = results["distances"][0] if results["distances"] else []

    sources = []
    context_parts = []
    for i, (doc, meta, dist) in enumerate(zip(docs, metas, distances), start=1):
        src_name = meta.get("source", "nieznane")
        chunk_num = meta.get("chunk", 0)
        similarity = round(1.0 - float(dist), 3)
        context_parts.append(f"[Fragment {i} | źródło: {src_name}, chunk #{chunk_num}]\n{doc}")
        sources.append({
            "index": i,
            "source": src_name,
            "chunk": chunk_num,
            "similarity": similarity,
            "text": doc,
        })

    context_block = "\n\n".join(context_parts) if context_parts else "Brak dopasowanych fragmentów."

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"KONTEKST:\n{context_block}\n\nPYTANIE:\n{question}",
            },
        ],
        options={"temperature": 0.2},
    )

    answer_text = response["message"]["content"]
    return {"answer": answer_text, "sources": sources}


def cli_loop() -> None:
    print("Chatbot do notatek (wpisz 'exit' lub 'quit', aby zakończyć)\n")
    while True:
        try:
            question = input("Ty: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nKoniec.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        try:
            result = answer_question(question)
        except Exception as exc:
            print(f"Błąd: {exc}\n")
            continue

        print(f"\nAsystent:\n{result['answer']}\n")
        print("Źródła:")
        for s in result["sources"]:
            print(f"  - {s['source']} (chunk #{s['chunk']}, podobieństwo: {s['similarity']})")
        print("-" * 50)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        res = answer_question(q)
        print(res["answer"])
    else:
        cli_loop()