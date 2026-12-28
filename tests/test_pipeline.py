from types import SimpleNamespace

import pytest

from paperpilot.prompts import REFUSAL
from paperpilot.embeddings import HashEmbedder
from paperpilot.evaluate import evaluate_retrieval
from paperpilot.rag import RAGPipeline, extract_citations
from paperpilot.store import Hit, VectorStore


def test_ingest_creates_chunks(indexed):
    assert VectorStore(indexed).count() > 0


def test_retrieves_the_right_page(indexed):
    pipeline = RAGPipeline.from_settings(indexed)
    hits = pipeline.retriever.retrieve("What spectral radius keeps the echo state property?", 3)
    assert (hits[0].paper_id, hits[0].page) == ("paperA", 2)


def test_answer_has_valid_citation(indexed):
    ans = RAGPipeline.from_settings(indexed).ask("What does LoRA learn during fine-tuning?")
    assert not ans.refused
    assert ans.citations and ans.citations[0].paper_id == "paperB"


def test_refuses_when_nothing_relevant(indexed):
    pipeline = RAGPipeline.from_settings(indexed.with_(min_score=0.9))
    assert pipeline.ask("Who won the FIFA World Cup in 2014?").refused


def test_invented_citation_tags_are_ignored():
    sources = [Hit("c1", "paperA", "T", 1, "text", 0.9)]
    citations = extract_citations("Claim [S1]. Another claim [S7].", sources)
    assert [c.tag for c in citations] == ["S1"]


def test_retrieval_evaluation_runs(indexed):
    questions = [
        {"question": "Which matrix property controls reservoir memory?", "paper_id": "paperA", "page": 2},
        {"question": "How do vision transformers process image patches?", "paper_id": "paperB", "page": 1},
    ]
    results = evaluate_retrieval(indexed, [(40, 10)], [False], k=3, questions=questions, embedder=HashEmbedder())
    assert results[0].recall_at_k == 1.0
    assert (indexed.eval_dir / "results_retrieval.md").exists()


@pytest.mark.parametrize("generated", [
    "An unsupported answer with no references.",
    "An answer with invented references [S0] and [S99].",
    "",
])
def test_answer_without_valid_source_refuses(settings, generated):
    source = Hit("c1", "paperA", "Echo states", 2, "Evidence text", 0.9)
    retriever = SimpleNamespace(retrieve=lambda *args, **kwargs: [source])
    llm = SimpleNamespace(generate=lambda *args: generated)

    answer = RAGPipeline(settings, retriever, llm).ask("How does the reservoir work?")

    assert answer.refused
    assert answer.answer == REFUSAL
    assert answer.citations == []
    assert answer.sources == [source]


def test_valid_source_tag_preserves_page_and_url(settings):
    source = Hit("c1", "paperA", "Echo states", 2, "Evidence text", 0.9,
                 url="https://example.org/paperA")
    retriever = SimpleNamespace(retrieve=lambda *args, **kwargs: [source])
    llm = SimpleNamespace(generate=lambda *args: "A cited claim [S1], repeated [S1].")

    answer = RAGPipeline(settings, retriever, llm).ask("How does the reservoir work?")

    assert not answer.refused
    assert [(c.paper_id, c.page, c.url) for c in answer.citations] == [
        ("paperA", 2, "https://example.org/paperA")
    ]
