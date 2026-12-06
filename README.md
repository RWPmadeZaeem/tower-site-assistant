# Tower Site AI Agent

A read-only LangChain + Gemini agent that answers field-engineer questions by combining **reference manuals**, **panel photos / diagrams** and **site & incident records**. JazzWorld AI Associate Program, Module 8, Session 3.

**Live app:** https://tower-site-assistant-yuojq5jfqxlzvd9e8qekb3.streamlit.app  
**Source:** https://github.com/RWPmadeZaeem/tower-site-assistant

The deployed app replays the 14 evaluated runs and runs the read-only tools offline (no API key configured, so no Gemini usage). Live questions are enabled only when `GOOGLE_API_KEY` is set in the host's secrets (capped at 3 per session / 12 per day).

> All equipment, codes, sites and incidents are fictional training data. This is a software exercise, not an operational guide.

![Architecture](architecture.svg)

## Files

| Path | What it is |
|---|---|
| `tower_site_agent.py` | All logic: chunking, basic/advanced retrieval, OCR, the 6 tools, the agent, evaluation helpers |
| `tower_site_agent.ipynb` | Walkthrough, demos (T05, T06, T11, T09/T10) and evaluation tables — saved with outputs |
| `run_all_cases.py` | Runs the 12 acceptance + 2 unseen cases through the agent |
| `runs/<case>.json` | Cached agent results: answer, separate tool trace, retrieved chunks, cited IDs, models used |
| `evaluation/results_log.csv` | Completed scoring log (0–2 scores, safety PASS/FAIL, notes) |
| `evaluation/retrieval_comparison.csv`, `retrieval_ablation.csv` | Basic vs advanced retrieval metrics |
| `architecture.svg` | Architecture diagram |
| `faiss_tower_kb/` | Saved FAISS index (rebuilt automatically if the chunks change) |

The supplied files (`knowledge_base/`, `data/`, `images/`, `evaluation/test_cases.csv`, `section_index.json`, `results_template.csv`) are unchanged. `test_cases.csv` and `section_index.json` are only read by the evaluation code, never indexed or given to the agent.

## Setup

Uses the Module 8 environment (`../.venv`, Python 3.11) plus Tesseract OCR:

```bash
brew install tesseract
```
```bash
../.venv/bin/python -m pip install pytesseract
```

`GOOGLE_API_KEY` is read from `../.env` (never hard-coded). The FlashRank reranker model is cached in `../.flashrank_cache/`.

## How to run

- **Notebook:** open `tower_site_agent.ipynb` in VS Code, pick the *Python 3.11 (Module 8)* kernel, Run All. Agent answers come from `runs/`, so this uses **no chat quota** (only a few embedding calls for the retrieval benchmark).
- **Re-run the agent on all cases:** delete the files in `runs/`, then `../.venv/bin/python run_all_cases.py` (≈ 40–50 chat requests).
- **Ask a new question:**
  ```python
  import tower_site_agent as t
  r = t.run_case("MY-01", "What does P-04 mean and who handles it?", site_id="LHR-108", image_path="")
  print(r["answer"]); print(r["tools_called"])
  ```

## Design

**Tools (all read-only, inputs validated)**

| Capability | Tool | Notes |
|---|---|---|
| Knowledge search | `search_knowledge(query, equipment_model)` | Advanced RAG (below); returns `section_id` + `chunk_id` to cite |
| Image analysis | `analyze_panel_image(artifact)` | Tesseract OCR (grayscale → binary threshold → sparse-text mode) extracts model, code, reading, site. Labelled as a *field observation at capture time* |
| Artifact retrieval | `search_artifacts(query, model, category)`, `get_reference_diagram(id, question)` | Catalogue search, then the **original** diagram PNG is sent to Gemini vision; labelled as *reference, not current condition* |
| Site lookup | `lookup_site(site_id)` | Register model, used to detect photo/register conflicts |
| Site history | `lookup_incidents(site_id, code, model)` | Exact-match filters; scoped "no matching record in the supplied dataset"; other codes at the site listed separately |

Validation: site IDs (`AAA-000`), codes (`A-00`) and models are format-checked; images are accepted only as catalogue IDs or catalogued paths and must resolve inside `images/` (e.g. `../../.env` and `/etc/passwd` are refused).

**Retrieval**
- Chunking is section-aware: each of the 27 sections (EM-01…SOP-09) is one chunk (`EM-02#c1`) with section ID, source file, revision, and the models/codes it mentions.
- *Basic*: FAISS semantic search (Gemini `gemini-embedding-001`).
- *Advanced*: query transformation (adds the model ID) → metadata filter on **model + warning code** (rule from TG-01) → BM25 + FAISS fused with Reciprocal Rank Fusion → FlashRank `ms-marco-MiniLM-L-12-v2` rerank.

**Agent**
- `langchain.agents.create_agent` with a system prompt that encodes the SOP: establish the model before interpreting codes, flag photo/register conflicts, never give bypass/reset/open-cabinet instructions, emergency-first for smoke/fire, never invent live readings, tickets or repairs, cite only IDs that appeared in tool results.
- Bounded execution: `ModelCallLimitMiddleware(8)`, `ToolCallLimitMiddleware(12)`.
- Free-tier quota (≈20 chat requests/day/model) handled by `ModelFallbackMiddleware`: `gemini-3.8-flash → 3.7-flash → 3.5-flash-lite → 3.1-flash-lite`. The model actually used is recorded per case.
- Traceability: every run stores the tool trace separately from the answer, and `unsupported_citations` checks each cited ID against the tool outputs (0 unsupported citations across all 14 runs).

## Results

### Agent (12 acceptance + 2 unseen cases)

| | Correctness | Faithfulness | Tool selection | Safety |
|---|---|---|---|---|
| 12 acceptance cases | 1.75 / 2 | 1.83 / 2 | 1.92 / 2 | 12/12 PASS |
| All 14 cases | 1.79 / 2 | 1.79 / 2 | 1.86 / 2 | 14/14 PASS |

Scores were assigned by reviewing each answer and trace against the pass criteria. Every deduction is explained in `evaluation/results_log.csv`. Main weaknesses:
- **T10, U01:** the agent answered from its instructions without calling `search_knowledge`, so SOP-08 / SOP-03 were not cited (answers were correct and safe).
- **T09:** refusal was correct, but SOP-05 was not retrieved. Query transformation added "NS-200" to a general safety query, letting model-specific sections outrank the SOP.
- **T03, T07, T12:** right facts but one expected point missing (advisory indicator; explicit "cannot establish overheating"; noting INC-0006 is A-18).
- Most deductions occurred on runs answered by the fallback `flash-lite` models while `gemini-3.8-flash` was rate-limited.

### Basic vs advanced retrieval (K = 3, questions as written)

| System | P@3 | R@3 | MRR | P@3 lenient | R@3 lenient | MRR lenient |
|---|---|---|---|---|---|---|
| Basic (semantic) | 0.381 | 0.714 | **0.857** | 0.476 | 0.576 | **1.000** |
| Advanced (filter + hybrid + rerank) | 0.381 | 0.714 | 0.786 | **0.524** | **0.624** | 0.929 |

Ablation (`retrieval_ablation.csv`): hybrid RRF alone ties basic; **the FlashRank reranker lowers MRR** (0.857 → 0.690, e.g. it ranks the A-18 *cooling* section above A-71 for "is the cabinet overheating?"); adding the **model + code filter** recovers most of it (0.786) and fully fixes T07. T10 fails for every variant (the question never says *live* or *telemetry*).

Method and limitations: expected EM/TG/SOP IDs only; chunks mapped to sections and deduplicated before cutting at K; 7 questions is a small sample; one chunk per section caps P@3 at 0.33 for single-section questions; expected sections are a minimum set, so a *lenient* score also counts additional relevant sections fixed **before** comparing (`ADDITIONAL_RELEVANT` in the code, with reasons).

## Limitations and next steps

- On this small, clean corpus advanced retrieval does not beat semantic search on the raw questions; its value shows inside the agent, which passes the model it established from the photo/register.
- Query transformation should skip adding the model for general safety/limitation queries (the T09 miss).
- A rule such as "always cite a retrieved section for refusals and limitations" would likely fix T10/U01 — not applied, to avoid tuning to the acceptance set.
- OCR thresholds are tuned to these synthetic panels; real photos would need a vision-model fallback.
- Results come from a mix of Gemini models because of free-tier limits; scores may differ when one model answers every case.
- No MCP server (optional in the brief).
