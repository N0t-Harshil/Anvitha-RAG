# ANVITHA: notes for a CV

Numbers come from the measured runs in the README (one laptop, 2026-12-31). Adjust the wording to your own role.

## One-line description

ANVITHA: a local-first Windows app in Rust that turns PDFs, Office files and notes into a linked Markdown
knowledge vault and answers questions only from it, with page-level citations and code-level checking.

## Bullet points (pick 3–5)

- Rebuilt a Python document assistant as a Rust and Tauri desktop app: engine memory fell from 60 MB to
  9.5 MB idle and start-up from 1.8 s to 0.08 s, with no web server or open port.
- Wrote readers for PDF (including multi-column research layouts), DOCX, XLSX, CSV, PPTX and LaTeX, each
  keeping the page, slide or row a fact came from.
- Designed grounding checks that run in code rather than in the prompt: facts are kept only if their words and
  numbers appear in the source, and unsupported answer clauses are removed.
- Built cross-document linking where every connection between topics quotes the fact behind it and links to the
  original page.
- Refused all unrelated test questions in about 0.05 s without calling the model (4 of 4 in each of three runs).
- Wrote one provider layer for 25 local and cloud LLM providers, with answer and embedding models chosen
  independently.
- Covered the engine with 46 tests using a scripted fake model (no model server needed).

- Built a hallucination benchmark against chunk and hybrid RAG, traced the weak spot to what the model was
  shown, and cut wrong answers to near-miss questions from 14 of 20 to 2, level with plain RAG, with all 23
  covered questions answered.

## Skills shown

Rust, Tauri, SQLite, retrieval (embeddings, BM25, hybrid ranking), LLM integration, structured output,
hallucination mitigation, document parsing (PDF, OOXML, LaTeX), JavaScript, CSS design systems, benchmarking.

## Things to be ready to talk about

- Why the desktop window costs more memory than the engine, and what turning off GPU drawing saved (about 108 MB
  to 74 MB).
- Why checking words and numbers catches invented facts but not every bad combination of true ones.
- Why accuracy did not change with the rewrite: it depends on the model, not the language.
- Which providers were actually exercised (Ollama only).
