"""Compare page windows with windows bounded by the NIST report's sections."""

import csv
import json
from pathlib import Path
import re

from pypdf import PdfReader


def compact(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def outline_headings(reader):
    headings = {}

    def visit(nodes):
        for node in nodes:
            if isinstance(node, list):
                visit(node)
                continue
            parts = node.title.split(maxsplit=1)
            if len(parts) != 2 or not re.fullmatch(r"\d+(?:\.\d+)*", parts[0]):
                continue
            page = reader.get_destination_page_number(node)
            if page is not None and page >= 0:
                headings.setdefault(page + 1, {})[parts[0]] = parts[1]

    visit(reader.outline)
    return headings


def load_section_chunks(path, chunk_size=140, overlap=30):
    reader = PdfReader(path)
    headings = outline_headings(reader)
    if not headings:
        raise ValueError("The PDF has no numbered section bookmarks.")

    chunks = []
    section = ""
    matched_headings = 0
    for page_number, page in enumerate(reader.pages, start=1):
        blocks = [(section, [])]
        for line in (page.extract_text() or "").splitlines():
            number, _, rest = line.strip().partition(" ")
            title = headings.get(page_number, {}).get(number)
            if title:
                candidate = compact(re.sub(r"\s+\d+\s*$", "", rest))
                expected = compact(title)
                if candidate == expected or (
                    len(candidate) >= 10 and expected.startswith(candidate)
                ):
                    section = f"{number} {title}"
                    blocks.append((section, []))
                    matched_headings += 1
            blocks[-1][1].extend(line.split())

        for block_section, words in blocks:
            for start in range(0, len(words), chunk_size - overlap):
                stop = start + chunk_size
                chunks.append({
                    "text": " ".join(words[start:stop]),
                    "document": path.name,
                    "page": page_number,
                    "section": block_section,
                })
                if stop >= len(words):
                    break

    if not matched_headings:
        raise ValueError("The section bookmarks could not be matched to extracted page text.")
    return chunks, matched_headings


def main():
    import rag

    folder = Path(__file__).resolve().parent
    with (folder / "gold_questions_50.csv").open(encoding="utf-8-sig", newline="") as file:
        cases = list(csv.DictReader(file))
    if [case["id"] for case in cases] != [str(i) for i in range(1, 51)]:
        raise SystemExit("Expected question IDs 1 through 50.")

    model = rag.SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    reranker = rag.CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
    baseline = rag.load_chunks(rag.PDF_PATH)
    section_chunks, boundaries = load_section_chunks(rag.PDF_PATH)
    print(f"Sliding-window chunks: {len(baseline)}")
    print(f"Section-aware chunks: {len(section_chunks)} across {boundaries} detected headings")

    corpora = {}
    for name, chunks in (("sliding_window", baseline), ("section_aware", section_chunks)):
        corpora[name] = (
            chunks,
            rag.build_index(chunks, model),
            rag.BM25Okapi([rag.tokenize(chunk["text"]) for chunk in chunks]),
        )

    output = folder / "chunking_comparison.jsonl"
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for case in cases:
            question = case["question"]
            record = {**case, "results": {}}
            for name, (chunks, index, keyword_index) in corpora.items():
                dense = rag.retrieve(question, chunks, model, index, top_k=20)
                keyword = rag.retrieve_bm25(question, chunks, keyword_index, top_k=20)
                ranked = rag.rerank_passages(question, [dense, keyword], reranker)
                record["results"][name] = [
                    {**chunk, "rank": rank, "score": float(score)}
                    for rank, (chunk, score) in enumerate(ranked[:10], start=1)
                ]
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"Completed {case['id']}/50", flush=True)

    temporary.replace(output)
    print(f"Saved all 50 comparisons to {output.name}.")


if __name__ == "__main__":
    main()
