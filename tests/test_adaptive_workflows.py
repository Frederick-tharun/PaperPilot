"""Simulated researcher workflows, not testimonials or live-provider tests."""
import json
from pathlib import Path

from paperpilot import research as module
from paperpilot.embeddings import HashEmbedder
from paperpilot.llm import ExtractiveLLM
from paperpilot.rag import RAGPipeline
from paperpilot.sources import PaperCandidate
from tests.conftest import make_pdf


TOPIC = "reservoir computing memory"
PASSAGE = "Reservoir computing uses a fixed recurrent network. Spectral radius controls memory. The reservoir transforms input signals into a sequence of hidden states, and a trained linear readout predicts the output. Input scaling and leak rate influence the time scale of memory and the stability of the recurrent state."


class Source:
    def __init__(self, name, handler):
        self.name, self.handler, self.calls = name, handler, []

    def search(self, query, limit):
        self.calls.append(query)
        return self.handler(query)


class Planner:
    def generate(self, system, prompt):
        return json.dumps({"queries": ["echo state networks", "recurrent dynamics", "memory capacity"]})


def candidate(name, title):
    return PaperCandidate(title, "fixture", abstract=PASSAGE, doi=f"10.0000/{name}",
                          pdf_url=f"https://example.invalid/{name}.pdf")


def run(settings, sources, monkeypatch, *, broken=(), limit=1):
    settings = settings.with_(research_dir=settings.papers_dir.parent / "reports", download_delay=0)

    def download(url, path):
        if any(name + ".pdf" in url for name in broken):
            raise ValueError("simulated invalid PDF")
        make_pdf(path, [PASSAGE])

    monkeypatch.setattr(module, "save_pdf", download)
    result = module.research(TOPIC, limit, settings, sources=sources,
                             llm=Planner(), embedder=HashEmbedder(), progress=lambda *args: None)
    return result, settings


def test_discovery_to_cited_answer(settings, monkeypatch):
    s = Source("fixture", lambda q: [candidate("memory", "Reservoir computing memory")])
    result, settings = run(settings, [s], monkeypatch)
    assert len(result.downloaded) == 1 and result.duplicates_removed == 2
    assert result.chunks_indexed > 0
    answer = RAGPipeline.from_settings(settings).ask("What controls memory?", topic=TOPIC)
    assert not answer.refused and answer.citations[0].page == 1
    assert answer.citations[0].paper_id == result.downloaded[0]
    assert "Spectral radius controls memory" in answer.answer
    print("S01 discovery: 1 unique PDF indexed; answer includes correct page 1 citation")


def test_outage_and_failed_download_recovery(settings, monkeypatch):
    def unavailable(q):
        raise TimeoutError("simulated source outage")

    bad = Source("unavailable", unavailable)
    good = Source("available", lambda q: [
        candidate("broken", "Reservoir computing memory"), candidate("backup", "Reservoir computing alternative")])
    result, _ = run(settings, [bad, good], monkeypatch, broken=("broken",))
    assert len(bad.calls) == 2 and len(good.calls) == 3
    assert result.failed and len(result.downloaded) == 1 and result.chunks_indexed > 0
    assert any("Circuit open" in d for d in result.decisions)
    assert any("Download failed" in d for d in result.decisions)
    assert Path(result.report_path).exists()
    print("S02 resilience: 2 failed calls then circuit open; 1 failed PDF replaced; report written")


def test_sparse_search_reformulates_and_missing_scope_refuses(settings, monkeypatch):
    s = Source("sparse", lambda q: [candidate("recovered", "Reservoir computing memory")] if q == TOPIC else [])
    result, settings = run(settings, [s], monkeypatch)
    assert s.calls[-1] == TOPIC and len(s.calls) == 4
    assert len(result.downloaded) == 1 and result.chunks_indexed > 0
    assert any("original topic keywords" in d for d in result.decisions)
    answer = RAGPipeline.from_settings(settings).ask("What is the GDP of Mars?", topic="missing topic")
    assert answer.refused and not answer.citations
    print("S03 sparse results: keyword fallback recovered 1 PDF; missing topic refused without citations")
