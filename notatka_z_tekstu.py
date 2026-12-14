import argparse
from pathlib import Path
import ollama
from pypdf import PdfReader

from config import CHAT_MODEL

BLOCK_WORDS = 1500  # ile słów na jeden blok przetwarzania

EXTRACT_PROMPT = """Jesteś asystentem, który wyciąga z długiego tekstu TYLKO najważniejsze informacje.
Nie streszczaj ogólnikami typu "tekst omawia...". Wyciągnij konkret:
- główne tezy i fakty,
- ważne definicje i pojęcia,
- kluczowe liczby, daty, nazwy, zależności,
- wnioski lub zasady (jeśli występują).

Odrzuć powtórzenia, dygresje i lanie wody. Pisz po polsku, w formie zwięzłych punktów."""

SYNTHESIS_PROMPT = """Na podstawie poniższych wypunktowań z fragmentów długiego tekstu stwórz JEDNĄ, przejrzystą notatkę do nauki.
Struktura notatki:
1. **Esencja (3-4 zdania)** — o czym jest całość i jaki jest główny wniosek.
2. **Najważniejsze informacje** — uporządkowane punkty z podziałem na wątki (jeśli jest ich kilka).
3. **Kluczowe pojęcia / liczby / fakty** — krótka lista rzeczy, które warto zapamiętać.

Zasady:
- Trzymaj się wyłącznie faktów z dostarczonych wyciągów.
- Zero lania wody i pustych wstępów.
- Pisz po polsku."""


def count_words(text: str) -> int:
    return len(text.split())


def read_input_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    raise ValueError(f"Nieobsługiwany format pliku: {suffix}")


def split_by_words(text: str, max_words: int = BLOCK_WORDS, overlap_words: int = 80) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]

    blocks: list[str] = []
    step = max(1, max_words - overlap_words)
    for start in range(0, len(words), step):
        chunk = words[start : start + max_words]
        if chunk:
            blocks.append(" ".join(chunk))
        if start + max_words >= len(words):
            break
    return blocks


def extract_key_points(block: str, idx: int, total: int, model: str = CHAT_MODEL) -> str:
    res = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": EXTRACT_PROMPT},
            {
                "role": "user",
                "content": f"Fragment {idx}/{total}:\n\n{block}",
            },
        ],
        options={"temperature": 0.2},
    )
    return res["message"]["content"].strip()


def make_note_from_text(raw_text: str, model: str = CHAT_MODEL) -> dict:
    total_words = count_words(raw_text)
    blocks = split_by_words(raw_text, max_words=BLOCK_WORDS)

    extractions: list[str] = []
    for i, block in enumerate(blocks, start=1):
        points = extract_key_points(block, i, len(blocks), model=model)
        extractions.append(f"### Część {i}\n{points}")

    combined_points = "\n\n".join(extractions)

    final_res = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYNTHESIS_PROMPT},
            {
                "role": "user",
                "content": f"Wyciągi z tekstu ({total_words} słów łącznie):\n\n{combined_points}",
            },
        ],
        options={"temperature": 0.25},
    )

    return {
        "words_in": total_words,
        "blocks_count": len(blocks),
        "extractions": extractions,
        "note": final_res["message"]["content"].strip(),
    }


def read_multiline_stdin() -> str:
    print("Wklej tekst (np. 5000 słów). Gdy skończysz, wciśnij Ctrl+Z i Enter (Windows) lub Ctrl+D:\n")
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Robi notatkę z długiego tekstu w oparciu o lokalny model Ollama.")
    parser.add_argument("file", nargs="?", help="Ścieżka do pliku .txt, .md lub .pdf")
    parser.add_argument("-o", "--output", help="Opcjonalny plik wyjściowy, np. notatka.md")
    parser.add_argument("--model", default=CHAT_MODEL, help=f"Model w Ollama (domyślnie: {CHAT_MODEL})")
    args = parser.parse_args()

    if args.file:
        text = read_input_file(Path(args.file))
    else:
        print("Wklej tekst i zakończ wpisując w nowej linii: KONIEC")
        lines: list[str] = []
        while True:
            try:
                line = input()
            except EOFError:
                break
            if line.strip() == "KONIEC":
                break
            lines.append(line)
        text = "\n".join(lines)

    if not text.strip():
        print("Brak tekstu wejściowego.")
        return

    print(f"Przetwarzam {count_words(text)} słów modelem '{args.model}'...")
    result = make_note_from_text(text, model=args.model)
    print(f"Podzielono na {result['blocks_count']} bloków.\n")
    print("=" * 60)
    print(result["note"])
    print("=" * 60)

    if args.output:
        Path(args.output).write_text(result["note"], encoding="utf-8")
        print(f"\nZapisano notatkę do: {args.output}")


if __name__ == "__main__":
    main()