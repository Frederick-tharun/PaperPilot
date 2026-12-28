"""Local demo only: real API/ingestion with clearly labeled synthetic paper fixtures."""
import tempfile
from pathlib import Path

from paperpilot import api, research
from paperpilot.config import get_settings
from paperpilot.rag import RAGPipeline
from paperpilot.ingest import ingest
from tests.conftest import make_pdf, PAPER_A
from tests.test_adaptive_workflows import Source, candidate, PASSAGE, Planner

root = Path(tempfile.mkdtemp(prefix="paperpilot-demo-"))
settings = get_settings(papers_dir=root / "papers", db_dir=root / "index",
                        research_dir=root / "reports", embed_backend="hash",
                        llm_backend="extractive", rerank=False, download_delay=0, min_score=0.05)
settings.papers_dir.mkdir()
make_pdf(settings.papers_dir / "demo-echo-state.pdf", PAPER_A)
(settings.papers_dir / "metadata.jsonl").write_text(
    '{"paper_id":"demo-echo-state","title":"Synthetic fixture: Echo state networks"}\n')
ingest(settings, reset=True)
pipeline = RAGPipeline.from_settings(settings)
api.get_pipeline = lambda: pipeline

original_research = research.research


def demo_research(topic, max_papers, settings, **kwargs):
    def unavailable(query):
        raise TimeoutError("simulated source outage")

    def available(query):
        return [candidate("demo-recovery", "Synthetic fixture: Reservoir computing memory")]

    def download(url, path):
        make_pdf(path, [PASSAGE])

    research.save_pdf = download
    kwargs["llm"] = Planner()
    return original_research(topic, max_papers, settings,
                             sources=[Source("demo-unavailable", unavailable), Source("demo-available", available)],
                             **kwargs)


research.research = demo_research
app = api.app
