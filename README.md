# Marginalia — PDF Research Workspace

Ask questions about a PDF and verify the answer on the cited page. Marginalia puts the document library, answers, and a source-page preview in one workspace.

## Demo

[![Marginalia displaying an answer beside the cited PDF page](demo/workspace.jpg)](demo/marginalia-demo.mp4)

[Watch or download the demo](demo/marginalia-demo.mp4).

## Live Demo

[Try Marginalia](https://marginalia.marginalia-demo.workers.dev/) — try the sample document or upload your own PDF, ask a question, and click a citation to open the source page.

## What you can do

- Search the NIST and DOE sample documents or add a text-based PDF up to 20 MB.
- Watch retrieval and generation progress as the app prepares a cited answer.
- Click a citation to preview its page, or open the full PDF at that page.
- Vote on a response or remove an uploaded PDF. Documents and feedback are stored locally.

## Run locally

Use Python 3.11 or newer in an environment that supports the packages in `requirements.txt`. Install [Ollama](https://ollama.com/download), keep it running, and download the generation model.

```powershell
ollama pull qwen2.5:3b
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create a `data` folder in the repo root and save both sample PDFs under these exact filenames.

| Source | Filename |
|---|---|
| [NIST Big Data Interoperability Framework, Volume 1](https://doi.org/10.6028/NIST.SP.1500-1r2) | `NIST.SP.1500-1r2.pdf` |
| [DOE Best Practices Guide for Energy-Efficient Data Center Design](https://www.energy.gov/sites/default/files/2024-07/best-practice-guide-data-center-design_0.pdf) | `best-practice-guide-data-center-design_0.pdf` |

```powershell
.\.venv\Scripts\python.exe -m uvicorn api_workspace_library:app --host 127.0.0.1 --port 8003
```

Open [Marginalia](http://127.0.0.1:8003/). The first launch downloads the embedding and reranking models. The API docs are available at [`/docs`](http://127.0.0.1:8003/docs).

## How it works

PDF text is split into overlapping, page-bounded chunks. Each document has separate FAISS and BM25 indexes. A cross-encoder reranks the pooled results, then Ollama answers from the strongest passages. The model returns evidence sentence IDs, which the app resolves to source sentences and PDF pages. Text-only scans require OCR before upload.

The API supports JSON and streamed progress events followed by the final structured answer. The workspace is designed for local use on a loopback address. It has no sign-in or user-level isolation.

## Architecture

```mermaid
flowchart TD
    PDF["Sample or uploaded PDF"]
    Chunks["Page-bounded text chunks"]
    FAISS["FAISS semantic index"]
    BM25["BM25 keyword index"]
    Question["User question"]
    Rerank["Merge results and rerank passages"]
    Ollama["Ollama generates a cited answer"]
    Citations["Resolve evidence IDs to PDF pages"]
    Workspace["Workspace shows the answer and source preview"]

    PDF --> Chunks
    Chunks --> FAISS
    Chunks --> BM25
    Question --> FAISS
    Question --> BM25
    FAISS --> Rerank
    BM25 --> Rerank
    Rerank --> Ollama
    Ollama --> Citations
    Citations --> Workspace
```

## Measured results

| NIST evaluation | Result |
|---|---:|
| Reranked retrieval, complete evidence in top 3 | 48/50 (96%) |
| Section-aware chunking, complete evidence in top 10 | 49/50 (98%) |
| Generated answers that were correct and fully supported | 23/50 (46%) |
| Unsupported questions correctly declined | 5/5 |

The live workspace uses the sliding-window pipeline. The section-aware result is from a retrieval-only experiment. DOE and uploaded PDFs were checked in the live workspace, while the scored benchmark covers the NIST report. The main observed limitation was false abstention on 17 of 50 answerable questions.

See the [full metrics](evaluation/final_metrics.md), [answer evaluation](evaluation/exercise_3_evaluation.md), and per-question scores in [evaluation/](evaluation/).

To rerun the answer evaluation or the retrieval comparison, run the scripts from the repo root.

```powershell
.\.venv\Scripts\python.exe -X utf8 -u evaluate_answers.py
.\.venv\Scripts\python.exe -X utf8 -u compare_chunking.py
```

The Windows helper `setup_nightly_evaluation.ps1` registers the optional nightly evaluation. It stores dated results in `nightly_evaluations/`.
