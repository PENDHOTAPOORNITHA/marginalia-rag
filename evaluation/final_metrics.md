# NIST RAG demo metrics

## Retrieval on 50 NIST questions

| Method | Hit@1 | Hit@3 | Hit@10 |
|---|---:|---:|---:|
| FAISS | 28/50 (56%) | 42/50 (84%) | 46/50 (92%) |
| BM25 | 26/50 (52%) | 39/50 (78%) | 45/50 (90%) |
| Hybrid | 39/50 (78%) | 45/50 (90%) | 48/50 (96%) |
| Reranked | 39/50 (78%) | 48/50 (96%) | 48/50 (96%) |

A hit means at least one passage in the first k results fully supports the expected answer. These are retrieval metrics for the NIST report.

## Chunking comparison on the same 50 NIST questions

| Chunking method | Chunks | Hit@1 | Hit@3 | Hit@10 |
|---|---:|---:|---:|---:|
| Page sliding windows | 229 | 39/50 (78%) | 48/50 (96%) | 48/50 (96%) |
| Section-bounded windows | 260 | 41/50 (82%) | 48/50 (96%) | 49/50 (98%) |

Both runs used the same FAISS and BM25 candidate counts and cross-encoder reranker. Both capped windows at 140 words with 30 words of overlap within each eligible block. Section-bounded windows reset at 68 detected numbered headings and remained page-bounded. A hit required a single passage that supported the complete expected answer.

The analytics definition (Q16) moved from outside the top 10 to rank 3. The evidence for dataset variety (Q26) slipped from rank 1 to rank 10. Both runs missed the working group's Big Data definition (Q1) in the top 10 of this general retrieval benchmark. The live app separately routes explicit NIST definition questions to the glossary.

The new chunking method was evaluated for retrieval only. The live demo and answer-quality scores use the original chunking pipeline.

## Generated answers on 55 NIST cases

| Measure | Result |
|---|---:|
| Correct and fully supported | 23/50 (46%) |
| Correct regardless of citation support | 26/50 (52%) |
| Partially correct | 7/50 (14%) |
| False fallbacks | 17/50 (34%) |
| Correct fallbacks on unsupported questions | 5/5 (100%) |

The first two rows overlap. Full support means the citations cover all substantive claims. Correctness and citation support were reviewed at the case level.

## Live demo checks

- The local API returned a cited answer and streamed retrieval and generation progress followed by the full answer.
- The demo displayed insufficient evidence for the cafeteria question.
- Both feedback buttons worked in the browser. SQLite update behavior was also checked with a simulated request.
- NIST and DOE citation links opened their respective PDFs in the browser. DOE was checked for document routing. The quantitative scores above cover NIST.

Windows Task Scheduler registration was confirmed and the first manual scheduled run returned exit code 0 with zero generation errors. The nightly runner records status counts and raw responses. Semantic answer and citation scores require review. End-to-end latency was not benchmarked.
