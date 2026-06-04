"""Learner-written tests for the RAG pipeline.

Replace each `pytest.fail("Not implemented...")` body with a real test that
uses `assert` statements. The autograder includes an AST meta-check
(test_learner_tests_complete) that verifies (a) at least 3 test functions
exist, (b) each has at least 1 ast.Assert node, and (c) no `pass` body and
no `pytest.fail("Not implemented")` placeholder remain.

Hint: import the functions you want to test from rag_service. The Weaviate
service must be running locally (the autograder workflow brings it up; for
local runs, `docker run` Weaviate first and `python ingest.py`).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from rag_service import retrieve, build_prompt, groundedness_score

def test_retrieve_returns_k_or_fewer():
    """retrieve(query, k=N) should return at most N items, each a dict."""
    query = "python error handling"
    k = 3
    results = retrieve(query, k=k)
    
    # Verify result type and size
    assert isinstance(results, list)
    assert len(results) <= k
    # Verify required fields exist
    for doc in results:
        assert "doc_id" in doc
        assert "title" in doc
        assert "answer_text" in doc


def test_build_prompt_includes_context():
    """build_prompt(query, contexts) should include all context titles in the
    rendered prompt and the literal string 'Question:' before the query."""
    query = "How to sort a list?"
    mock_contexts = [
        {"doc_id": "10", "title": "Sorting Guide", "answer_text": "Use the sorted function."}
    ]
    prompt = build_prompt(query, mock_contexts)
    
    # Enforce exact string inclusion checks for structural boundaries and literal markers
    assert 'Answer the question using only the context.' in prompt
    assert '[1] Sorting Guide:' in prompt
    assert f'Question: {query}' in prompt
    assert prompt.endswith('Answer:')

def test_groundedness_zero_for_unrelated_answer():
    """groundedness_score(unrelated_answer, contexts) should be ~ 0.0."""
   
    answer = "completely irrelevant text here"
    mock_contexts = [
        {"doc_id": "1", "title": "Data Science", "answer_text": "machine learning and deep neural networks"}
    ]
    score = groundedness_score(answer, mock_contexts)
    
    # No content words overlap
    assert score <= 0.1     
