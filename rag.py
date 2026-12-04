from pathlib import Path

import faiss
import re
import json
import sys
from pypdf import PdfReader
from sentence_transformers import CrossEncoder, SentenceTransformer
from rank_bm25 import BM25Okapi
from urllib.error import URLError
from urllib.request import Request, urlopen


PDF_PATH = Path(__file__).resolve().parent / "data" / "NIST.SP.1500-1r2.pdf"


def load_chunks(pdf_path, chunk_size=140, overlap=30):
    reader = PdfReader(pdf_path)
    chunks = []
    step = chunk_size - overlap

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        words = text.split()

        for start in range(0, len(words), step):
            end = start + chunk_size
            chunks.append({
                "text": " ".join(words[start:end]),
                "document": pdf_path.name,
                "page": page_number,
            })

            if end >= len(words):
                break

    return chunks
def build_index(chunks, model):
    passages = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        passages,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def retrieve(question, chunks, model, index, top_k=10):
    question_embedding = model.encode(
        [question],
        normalize_embeddings=True,
    ).astype("float32")

    scores, positions = index.search(
        question_embedding,
        min(top_k, index.ntotal),
    )

    return [
        (chunks[position], float(score))
        for position, score in zip(positions[0], scores[0])
    ]
def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


def retrieve_bm25(question, chunks, keyword_index, top_k=10):
    tokens = tokenize(question)
    if not tokens:
        return []

    scores = keyword_index.get_scores(tokens)
    ranked_positions = sorted(
        range(len(chunks)),
        key=lambda position: scores[position],
        reverse=True,
    )

    return [
        (chunks[position], float(scores[position]))
        for position in ranked_positions[:top_k]
    ]
def rerank_passages(question, retrieved_lists, reranker):
    unique_chunks = {}

    for results in retrieved_lists:
        for chunk, _ in results:
            key = (chunk["document"], chunk["page"], chunk["text"])
            unique_chunks[key] = chunk

    candidates = list(unique_chunks.values())
    if not candidates:
        return []

    pairs = [(question, chunk["text"]) for chunk in candidates]
    scores = reranker.predict(pairs, show_progress_bar=False)

    return sorted(
        zip(candidates, scores),
        key=lambda result: result[1],
        reverse=True,
    )
def retrieve_hybrid(retrieved_lists, rank_constant=60):
    chunks_by_key = {}
    scores_by_key = {}

    for results in retrieved_lists:
        for rank, (chunk, _) in enumerate(results, start=1):
            key = (chunk["document"], chunk["page"], chunk["text"])
            chunks_by_key[key] = chunk
            scores_by_key[key] = (
                scores_by_key.get(key, 0.0) + 1 / (rank_constant + rank)
            )

    ranked_keys = sorted(scores_by_key, key=scores_by_key.get, reverse=True)
    return [(chunks_by_key[key], scores_by_key[key]) for key in ranked_keys]

def select_answer_results(question, chunks, ranked_results, reranker):
    asks_nist = re.search(
        r"\b(?:according to |defined by |how does )(?:the )?"
        r"(?:nist|national institute of standards and technology)\b", question, re.I
    )
    asks_definition = re.search(
        r"^\s*(?:what (?:is|are|does)|define\b|how does .*?defin\w*\b)", question, re.I
    )

    if asks_nist and asks_definition:
        glossary = [
            (chunk, 0.0) for chunk in chunks
            if chunk["document"] == "NIST.SP.1500-1r2.pdf" and 16 <= chunk["page"] <= 18
        ]
        return rerank_passages(question, [glossary], reranker)

    return ranked_results


def generate_answer(question, ranked_results):
    fallback = {
        "status": "insufficient_evidence",
        "answer": "I couldn't find enough evidence in the retrieved passages.",
        "citations": [],
    }

    evidence_by_id = {}

    for chunk, _ in ranked_results[:3]:
        text = chunk["text"]
        matches = list(re.finditer(r"\b[0-9]{1,4}\b", text))
        line_number_spans = set()

        # Printed line numbers in the NIST PDF appear in consecutive runs.
        for first, second, third in zip(matches, matches[1:], matches[2:]):
            start_number = int(first.group())
            if int(second.group()) == start_number + 1 and int(third.group()) == start_number + 2:
                line_number_spans.update(match.span() for match in (first, second, third))

        for start, end in sorted(line_number_spans, reverse=True):
            text = text[:start] + text[end:]

        cleaned_text = " ".join(text.split())
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", cleaned_text):
            if sentence:
                evidence_by_id[len(evidence_by_id) + 1] = (chunk, sentence)

    if not evidence_by_id:
        return fallback

    context = "\n".join(
        f"Sentence {number}: {sentence}"
        for number, (_, sentence) in evidence_by_id.items()
    )

    payload = {
        "model": "qwen2.5:3b",
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
        "messages": [
            {
                "role": "system",
                "content": (
                    "Use the supplied sentences as evidence only. "
                    "Return JSON with keys status, answer, and evidence_ids. "
                    "If the sentences cannot support the complete answer, return "
                    "status insufficient_evidence with an empty evidence_ids list. "
                    "Otherwise return status answered, a concise answer addressing "
                    "only the question, and a list of integer evidence_ids. "
                    "Every claim must be directly supported by the selected sentences. "
                    "Use the numbers shown after Sentence. For questions asking for "
                    "a definition, give the definition without adding related details."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nEvidence:\n{context}",
            },
        ],
    }

    request = Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urlopen(request, timeout=120) as response:
            response_body = json.load(response)
            result = json.loads(response_body["message"]["content"])
    except (URLError, TimeoutError, ValueError, KeyError, TypeError) as error:
        return {
            "status": "generation_error",
            "answer": f"Could not get a response from Ollama: {error}",
            "citations": [],
        }

    if not isinstance(result, dict) or result.get("status") != "answered":
        return fallback
    answer = result.get("answer")
    evidence_ids = result.get("evidence_ids")
    if not isinstance(answer, str) or not answer.strip():
        return fallback
    if not isinstance(evidence_ids, list) or not evidence_ids:
        return fallback
    if any(type(number) is not int or number not in evidence_by_id for number in evidence_ids):
        return fallback

    verified_citations = []
    for number in dict.fromkeys(evidence_ids):
        chunk, sentence = evidence_by_id[number]
        verified_citations.append({
            "document": chunk["document"],
            "pdf_page": chunk["page"],
            "quote": sentence,
        })

    return {
        "status": "answered",
        "answer": answer.strip(),
        "citations": verified_citations,
    }
def main():
    if not PDF_PATH.is_file():
        raise SystemExit(f"PDF file missing: {PDF_PATH}")

    chunks = load_chunks(PDF_PATH)
    if not chunks:
        raise SystemExit("No text could be extracted from the PDF.")

    print(f"Extracted {len(chunks)} chunks from {PDF_PATH.name}.")

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    index = build_index(chunks, model)
    keyword_index = BM25Okapi([tokenize(chunk["text"]) for chunk in chunks])
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

    print("\nReady. Type a question or enter 'exit' to quit.")

    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() == "exit":
            break
        if not question:
            continue

        check_definition = (
            question.lower().rstrip("?") == "what is big data according to nist"
        )
        candidate_count = 20
        top_k = len(chunks) if check_definition else candidate_count

        results_by_method = {
            "FAISS": retrieve(question, chunks, model, index, top_k=top_k),
            "BM25": retrieve_bm25(question, chunks, keyword_index, top_k=top_k),
        }
        candidate_lists = [
            results_by_method["FAISS"][:candidate_count],
            results_by_method["BM25"][:candidate_count],
        ]
        results_by_method["Hybrid"] = retrieve_hybrid(candidate_lists)

        results_by_method["Reranked"] = rerank_passages(
            question,
            candidate_lists,
            reranker,
        )
        if "--answer" in sys.argv:
            answer_results = select_answer_results(
                question, chunks, results_by_method["Reranked"], reranker
            )
            result = generate_answer(question, answer_results)
            print("\n--- Generated answer ---")
            print(json.dumps(result, indent=2))
            continue
        for method, results in results_by_method.items():
            print(f"\n--- {method} ---")

            for rank, (chunk, score) in enumerate(results[:10], start=1):
                print(
                    f"\n{rank}. {chunk['document']} | "
                    f"PDF page {chunk['page']} | Score {score:.3f}"
                )
                print(chunk["text"])

        if check_definition:
            print("\n--- Definition ranking check ---")

            for method, results in results_by_method.items():
                for rank, (chunk, _) in enumerate(results, start=1):
                    text = chunk["text"].lower()

                    if (
                        chunk["page"] in (16, 20)
                        and "big data consists of extensive datasets" in text
                        and "scalable architecture" in text
                        and "and analysis." in text
                    ):
                        print(
                            f"{method}: first complete definition at rank "
                            f"{rank} (PDF page {chunk['page']})"
                        )
                        break
                else:
                    print(f"{method}: no chunk matched the definition check")


if __name__ == "__main__":
    main()