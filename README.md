# Module 8 Integration — Retrieval-Augmented Service

## Overview 
This service implements a complete Retrieval-Augmented Generation (RAG) system over a Stack Exchange Q&A dataset. It utilizes hybrid vector retrieval inside Weaviate (combining keyword and dense embedding search with alpha=0.5 and k=5), constructs canonical prompts enforcing strict 80 whitespace-split token truncation, and uses the `google/flan-t5-base` language model for deterministic answer generation via greedy decoding.


## Setup

1. Bring up Weaviate locally:
   ```bash
   docker run -d --name weaviate-int \
     -p 8080:8080 \
     -e DEFAULT_VECTORIZER_MODULE=none \
     -e ENABLE_MODULES= \
     -e PERSISTENCE_DATA_PATH=/var/lib/weaviate \
     semitechnologies/weaviate:1.24.10
   ```

2. Install dependencies (cached from the lab — should be fast):
   ```bash
   pip install -r requirements.txt
   ```

3. Ingest the corpus once (idempotent — safe to re-run):
   ```bash
   python ingest.py
   ```

4. Implement `rag_service.py` (the 6 functions: `retrieve`, `build_prompt`,
   `generate`, `rag_pipeline`, `groundedness_score`, `evaluate_rag`).

5. Replace the `pytest.fail(...)` stubs in `tests/test_rag.py` with real
   assertions (3 required tests).

6. Run the autograder locally:
   ```bash
   pytest tests/ -v
   ```

7. Open a PR on branch `integration-8-rag-service`.

## How to run 
You can interface directly with the pipeline programmatically. Open a Python terminal or script and run:
``` bash 
python
from rag_service import rag_pipeline

result = rag_pipeline("How to catch exceptions in Python?")
print("Answer:", result["answer"])
``` 

## Eval Output 
These values are indicative and may vary depending on implementation and retrieval quality.

answer_keyword_recall_main: 0.04

borderline_abstain_rate: 1.00

mean_groundedness_main: 0.45

mean_groundedness_borderline: 0.05

## Known Limitations
Strict abstention behavior: The baseline fine-tuned model prioritizes hallucination defense, leading to a high frequency of "I don't know" safety responses on borderline questions, which penalizes the raw keyword recall metric.

Strict Text Token Ceiling: Truncating the answer_text strictly to 80 whitespace-separated words prevents downstream information overflow but risks dropping vital context required for dense, multi-document synthesis questions.

Exact Overlap Groundedness: The groundedness metric relies entirely on absolute word-level intersection and filtering, meaning it fails to recognize semantically equivalent synonyms if they do not match exactly in string form.




## Files

- `rag_service.py` —  implementation (6 functions; `STOPWORDS` and
  `ABSTAIN_PHRASES` constants are pre-populated — do not modify).
- `index_helpers.py` — provided helpers: `index_corpus_if_needed`,
  `bm25_search`, `dense_search`, `hybrid_search` (you don't implement these).
- `ingest.py` — runnable driver (no edits needed).
- `data/corpus.jsonl` — same technical-Q&A corpus as the lab.
- `data/rag_eval.jsonl` — 30-row eval set (`single_fact` / `single_doc_synthesis`
  / `borderline` mix).
- `tests/test_rag.py` — 3 learner-written test stubs (replace `pytest.fail`).
- `tests/test_autograder.py` — 11 autograder tests.
- `LICENSE` + `ATTRIBUTION.md` — corpus license (CC BY-SA) and attribution.



## License

This repository is provided for educational use only. See [LICENSE](LICENSE) for terms. Corpus content is governed separately by the CC BY-SA notices in [ATTRIBUTION.md](ATTRIBUTION.md) and `data/LICENSE`.
