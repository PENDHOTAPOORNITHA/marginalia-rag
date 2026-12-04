"""Run the NIST answer evaluation and save one JSON record per question."""

import csv
import json
from pathlib import Path
import subprocess
import sys


FALLBACK_QUESTIONS = (
    "What is the cafeteria menu at NIST today?",
    "What is the current ticket price to visit NIST headquarters?",
    "What maximum file upload size does this report prescribe for all Big Data systems?",
    "What exact number of nodes does NIST require for every Big Data cluster?",
    "Which single database vendor does the report require for all Big Data projects?",
)
ANSWER_MARKER = "--- Generated answer ---"


def main():
    folder = Path(__file__).resolve().parent
    with (folder / "gold_questions_50.csv").open(encoding="utf-8-sig", newline="") as source:
        cases = [
            {**row, "expected_status": "answered"} for row in csv.DictReader(source)
        ]

    if [case["id"] for case in cases] != [str(i) for i in range(1, 51)]:
        raise SystemExit("Expected question IDs 1 through 50 in gold_questions_50.csv.")

    cases.extend(
        {
            "id": str(number),
            "question": question,
            "expected_status": "insufficient_evidence",
            "expected_pdf_pages": "",
            "expected_answer": "",
        }
        for number, question in enumerate(FALLBACK_QUESTIONS, start=51)
    )

    if any(not case["question"].strip() or len(case["question"].splitlines()) != 1
           or case["question"].strip().lower() == "exit" for case in cases):
        raise SystemExit("Every question must be a single line of text.")

    print(f"Running {len(cases)} questions. Keep Ollama open.", flush=True)
    questions = "\n".join([*(case["question"] for case in cases), "exit", ""])
    process = subprocess.run(
        [sys.executable, "-X", "utf8", "-u", str(folder / "rag.py"), "--answer"],
        cwd=folder,
        input=questions,
        encoding="utf-8",
        stdout=subprocess.PIPE,
    )
    if process.returncode:
        raise SystemExit(f"rag.py stopped with exit code {process.returncode}.")

    blocks = process.stdout.split(ANSWER_MARKER)[1:]
    if len(blocks) != len(cases):
        raise SystemExit(
            f"Expected {len(cases)} generated answers, found {len(blocks)}. "
            "Check that rag.py supports --answer."
        )

    decoder = json.JSONDecoder()
    records = []
    for case, block in zip(cases, blocks, strict=True):
        try:
            result, _ = decoder.raw_decode(block.lstrip())
        except ValueError as error:
            raise SystemExit(f"Malformed JSON for question {case['id']}: {error}") from error
        if not isinstance(result, dict) or "status" not in result:
            raise SystemExit(f"Missing response status for question {case['id']}.")
        records.append({**case, "result": result})

    output = folder / "answer_evaluation.jsonl"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )
    temporary.replace(output)

    errors = sum(row["result"]["status"] == "generation_error" for row in records)
    print(f"Saved {len(records)} results to {output.name}.")
    print(f"Generation errors: {errors}.")


if __name__ == "__main__":
    main()
