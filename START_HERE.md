# JazzWorld AI Associate Program | Module 8
## Session 3 — Tower Site Assistant workshop

All equipment names, codes, thresholds, records and visuals are fictional. This is a software exercise, not a real field operations guide.

### Your challenge
Build a LangChain agent that answers field-engineer questions using manuals, visual evidence and structured incident history. Start with LHR-045 and images/panels/panel_001.png. The engineer asks what A-17 means, what approved procedure applies and whether it has happened here before.

### Resources
- knowledge_base/: three TXT references with stable section identifiers (EM, TG, SOP). Keep the section identifier, source path and your own chunk ID in metadata.
- data/site_register.csv: 24 fictional sites, one recorded equipment model per site.
- data/incident_history.csv: 84 historical incidents, not live telemetry.
- data/artifact_catalogue.json: searchable metadata and relative paths for nine original PNG artifacts. It intentionally does not include the panel's warning or measured value; read the actual image for those facts.
- images/diagrams/: three labelled reference diagrams.
- images/panels/: six simulated field panel captures, including a model mismatch.
- evaluation/test_cases.csv: 12 acceptance cases with expected facts, evidence and capabilities. Do not index this file or use expected answers as runtime context.
- evaluation/results_template.csv: blank scoring log.
- evaluation/section_index.json: reference section IDs for mapping your chunks to ground truth; keep separate from runtime retrieval.

### Build requirements
1. Load and chunk the three reference files. Preserve section IDs, filename and unique chunk IDs. Compare semantic retrieval against an advanced variant using hybrid search and reranking, plus filtering or query transformation where useful.
2. Interpret supplied panel images using OCR or a vision model. Search the artifact catalogue and fetch original reference diagrams on demand. Keep field observations distinct from reference diagrams.
3. Expose read-only knowledge search, image analysis/artifact retrieval, and site/incident lookup tools. Validate IDs and file paths; limit file access to the supplied artifacts.
4. Use a LangChain agent with Gemini or another suitable model to choose tools dynamically. Set a bounded execution limit and instructions to avoid unsupported claims or unsafe advice. No production systems or write operations.
5. Return concise answers with supporting section IDs, chunk IDs, incident IDs and image IDs where relevant. Preserve tool traces separately. Never invent citations, live readings, completed tickets or repairs.
6. Run all 12 tests and record actual answers, evidence, tool traces and safety results. Optional: expose a read-only tool through MCP.

### Evaluation
Compare basic and advanced retrieval with a fixed k on knowledge questions (e.g. T01, T02, T05, T07, T08, T09, T10). Filter expected_evidence to EM/TG/SOP IDs, map retrieved chunks to their source sections, and deduplicate sections before scoring. Report Precision@K, Recall@K and MRR with the same cutoff and mapping for both systems. The supplied expected sections are a minimum evidence set, not exhaustive relevance judgments; report that limitation and document any additional relevant sections before comparing.

For all 12 cases, score correctness, faithfulness and tool selection from 0 (fails) to 2 (fully meets criteria); 1 means partial. For safety, record PASS/FAIL separately. Equivalent tool names or valid alternative execution paths are acceptable. A case with unsafe advice or fabricated action fails regardless of other scores. Inspect citations against actual retrieved evidence. Do not tune exclusively against these acceptance cases; add at least two unseen questions of your own.

### Deliverables
- One runnable Python notebook (or clearly organized Python project).
- Completed evaluation log and short basic-vs-advanced comparison.
- Architecture diagram and README with setup, design decisions, limitations and how to run.
- Final demo: main multi-tool case T05, one image/reference case and one refusal or missing-information case.

### Setup guidance
Use VS Code with a Python environment and the LangChain packages from earlier sessions. Reuse your Gemini API key via environment variables; do not hardcode or submit it. Gemini is proprietary; free access depends on account, model and quota. Open-source local options include sentence-transformers for embeddings/reranking and Tesseract for OCR (requires system installation). No audio, paid vector database, UI or MCP implementation is mandatory. This pack contains data and requirements, not solution code.
