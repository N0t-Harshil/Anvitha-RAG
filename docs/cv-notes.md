# ANVITHA: notes for a CV

Every number here comes from the measured runs in the README (one laptop, 2026-11-04). Adjust the wording to your own role in the project.

## One-line description

ANVITHA: a local-first document assistant that turns PDFs and notes into a linked Markdown knowledge vault and answers questions only from it, with page-level citations and code-level checking of every answer.

## Bullet points (pick 3–5)

- Built a document-to-knowledge-vault pipeline in Python (FastAPI, SQLite, NumPy, BM25) that splits files into topic notes, merges the same topic across files, and records every change in an append-only Markdown log.
- Designed grounding checks that run in code rather than relying on the prompt: facts are kept only if their words and numbers appear in the source section, and answer sentences and clauses are cut unless a vault fact supports them.
- Added a relevance gate in front of the model, so unrelated questions were refused in under 0.3 s without a model call (4 of 4 in testing), while 8 of 8 in-scope questions were answered.
- Achieved a median 4.4 s to first word and 7.4 s per full answer on a laptop CPU (i5-1135G7, no GPU) with a 0.8B-parameter local model.
- Implemented two-level retrieval (note and individual fact embeddings, plus BM25 and feedback weights) after finding that facts filed under the wrong topic made notes hard to find.
- Wrote a provider layer supporting 12 LLM providers (Ollama, OpenAI, Anthropic, Gemini, OpenRouter, Groq, DeepSeek, Mistral, Together, xAI, LM Studio, custom OpenAI-compatible), with answer and embedding models chosen independently.
- Built a dependency-free web front end (about 100 KB, no framework) with streaming answers, citation drill-down to the original PDF page, a canvas graph view of the vault, a Ctrl+K search palette, and dark, light and phone layouts.
- Covered the pipeline with 26 pytest tests using a scripted fake model (about 1.5 s, no model server needed).

## Skills shown

Python, FastAPI, SQLite, retrieval (embeddings, BM25, hybrid ranking), LLM integration (Ollama, OpenAI-compatible APIs, Anthropic SDK), structured JSON output, hallucination mitigation, PDF processing, streaming APIs (NDJSON), vanilla JavaScript, Canvas, CSS theming, responsive design, accessibility basics, pytest.

## Things to be ready to talk about

- Why the model was not allowed to choose notes by default (it picked worse than the score ranking in testing), and how the top-scored note is always kept.
- Why checking answers in code catches invented facts but not every wrong combination of real words (see "Known limitations" in the README).
- The bugs found by testing against a real small model, listed under "Engineering highlights" in the README.
