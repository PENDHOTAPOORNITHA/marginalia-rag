# NIST RAG answer evaluation

The evaluation used 50 questions answerable from NIST SP 1500-1r2 and five unsupported questions. The tested app used reranked PDF passages, glossary routing for explicitly attributed NIST definitions, and Ollama with Qwen2.5 3B. It returned structured JSON and resolved citation IDs to text and PDF pages.

| Measure | Result |
|---|---:|
| Correct answers | 26/50 (52%) |
| Correct answers with full citation support | 23/50 (46%) |
| Partially correct answers | 7/50 (14%) |
| Answerable questions declined | 17/50 (34%) |
| Unsupported questions correctly declined | 5/5 |
| Generation errors | 0/55 |

An answer earned full citation support when its cited text supported all material claims. Equivalent evidence on another PDF page was accepted. This measures answer quality after retrieval. The earlier retrieval-only run reached 48/50 at Hit@3 with reranking.

## Observed failures and fixes

- **Incorrect attribution.** The original answer attributed Annette Greiner's definition of Big Data to NIST. Glossary routing for explicitly attributed definition questions produced the working group's definition from PDF page 16 in the retest. The wording still changed “and/or” to “and.”
- **Rejected paraphrased citations.** The original quote check rejected a rewritten data governance citation. Sentence IDs let Python copy source text and page metadata. The retest returned the supported definition.
- **False abstention.** For Q8, the live debug run showed Ollama the complete answer, “by passing messages,” and it still declined. Moving the supporting sentence to the first position and revising the prompt did not resolve that example.
- **Irrelevant source selection.** The extractive experiment selected unrelated sentences for Q8 and cited a publication portal as the answer to the cafeteria question. Both spot checks failed. The evaluated answer mode remains the basis for the API.

## Remaining work

- Citation-ID validation confirms provenance. Claim-level support and relevance still need evaluation.
- The batch runner captures all 55 model responses. A scheduled nightly run remains pending.
- Case-level scores are in `answer_evaluation_scored.csv`.
