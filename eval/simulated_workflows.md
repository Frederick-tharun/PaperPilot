# Simulated researcher workflow verification

Executed 28 December 2026 on Python 3.12. These are **synthetic test scenarios, not feedback from students or actual users**. Sources and PDF downloads are simulated; generated PDFs, PyMuPDF extraction, ChromaDB indexing, hash retrieval and the extractive answer backend execute for real.

| Scenario | Expected behaviour | Observed result |
|---|---|---|
| S01 – Literature discovery | Deduplicate papers, index a PDF, answer with page evidence | PASS: 1 unique PDF, 2 duplicate records removed, correct paper/page 1 citation |
| S02 – Service interruption | Stop repeated failed source calls, continue with another source, replace failed PDF | PASS: circuit opens after 2 failed calls; 1 replacement PDF indexed; report written |
| S03 – Sparse evidence | Retry original keywords when expanded queries yield nothing; decline a missing-topic question | PASS: one additional search recovers and indexes 1 PDF; missing topic refused without citations |

Reproduce:
```bash
python -m pytest -q -s tests/test_adaptive_workflows.py
```

All three scenario tests passed. The local research/API subset plus these additions passed 18 tests. These results establish workflow behaviour under controlled inputs, not live API availability, answer entailment, production reliability, user satisfaction or real-world time savings. The prior 19-question retrieval and citation benchmark remains separate.
