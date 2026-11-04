"""Tests for extraction, the vault, ingestion and answering, using a scripted fake LLM."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

import anvitha_rag
from anvitha_extract import (
    Page,
    build_sections,
    clean_pages,
    numbers_supported,
    support_score,
    content_tokens,
)
from anvitha_rag import BrainRAG
from anvitha_vault import Citation, Fact, TopicNote, parse_topic, render_topic, title_key


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------

VOCAB = ["solar", "panel", "photovoltaic", "battery", "storage", "lithium", "wind", "turbine", "policy", "subsidy",
         "grid", "efficiency", "silicon", "cell"]


class FakeEmbedder:
    label = "fake-embed (test)"

    async def embed(self, texts: List[str], kind: str = "document") -> np.ndarray:
        rows = []
        for t in texts:
            low = t.lower()
            v = np.array([low.count(w) for w in VOCAB], dtype=np.float32) + 0.01
            rows.append(v / np.linalg.norm(v))
        return np.vstack(rows)


class FakeLLM:
    label = "fake-llm (test)"
    model = "fake-llm"

    def __init__(self, topics_by_marker: Dict[str, List[Dict[str, Any]]]):
        self.topics_by_marker = topics_by_marker
        self.calls: List[str] = []

    async def complete(self, system: str, prompt: str, *, json_schema=None, max_tokens=1200) -> str:
        self.calls.append(prompt)
        if "List the main topics" in prompt:
            text = prompt.split('TEXT:\n"""', 1)[1].split('"""', 1)[0]
            for marker, topics in self.topics_by_marker.items():
                if marker in text:
                    return json.dumps({"topics": topics})
            return json.dumps({"topics": []})
        if "Which notes contain" in prompt:
            return json.dumps({"notes": [1]})
        if "Write a 1-2 sentence summary" in prompt:
            facts = re.findall(r"^- (.+)$", prompt, re.MULTILINE)
            return json.dumps({"summary": facts[0] if facts else ""})
        if "overview of this document" in prompt:
            return json.dumps({"summary": "A document about energy."})
        return "ready"

    async def stream(self, system: str, messages, max_tokens: int = 900):
        for piece in ["Solar panels convert sunlight ", "into electricity [1]. ", "Bogus [9]."]:
            yield piece

    async def warmup(self) -> None:
        return None


SOLAR_TEXT = (
    "Solar Panels\n\n"
    "Solar panels use photovoltaic cells made of silicon to convert sunlight into electricity. "
    "A typical silicon solar cell has an efficiency of about 20 percent. "
    "Panels are usually installed on roofs facing the sun.\n\n"
    "Battery Storage\n\n"
    "Lithium battery storage keeps solar electricity for use at night. "
    "Home batteries commonly store 10 kWh of energy."
)

POLICY_TEXT = (
    "Energy Policy\n\n"
    "Governments offer a subsidy for solar panels to lower installation costs. "
    "Solar panels use photovoltaic cells made of silicon to convert sunlight into electricity. "
    "The subsidy covers 30 percent of the installation cost in the example programme."
)

TOPICS = {
    "Panels are usually installed": [
        {"title": "Solar Panels", "aliases": ["photovoltaic cells"], "summary": "Solar panels convert sunlight into electricity.",
         "facts": ["Solar panels use photovoltaic cells made of silicon to convert sunlight into electricity.",
                   "A typical silicon solar cell has an efficiency of about 20 percent.",
                   "Solar panels were invented on the Moon in 1802."]},  # ungrounded -> dropped
        {"title": "Battery Storage", "aliases": [], "summary": "Batteries store solar electricity.",
         "facts": ["Lithium battery storage keeps solar electricity for use at night.",
                   "Home batteries commonly store 10 kWh of energy."]},
    ],
    "Governments offer a subsidy": [
        {"title": "solar panels", "aliases": [], "summary": "Solar panels make electricity from sunlight.",
         "facts": ["Solar panels use photovoltaic cells made of silicon to convert sunlight into electricity."]},
        {"title": "Solar Subsidy", "aliases": [], "summary": "A subsidy lowers solar installation costs.",
         "facts": ["Governments offer a subsidy for solar panels to lower installation costs.",
                   "The subsidy covers 30 percent of the installation cost in the example programme.",
                   "The subsidy covers 45 percent of the cost."]},  # wrong number -> dropped
    ],
}


@pytest.fixture()
def rag(tmp_path: Path) -> BrainRAG:
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"answer": {"min_score": 0.1}}))
    r = BrainRAG(config_path=str(cfg), data_dir=str(tmp_path / "data"), env_path=str(tmp_path / ".env"))
    asyncio.run(r.initialize())
    r.llm = FakeLLM(TOPICS)
    r.embedder = FakeEmbedder()
    return r


def write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------


def test_clean_pages_removes_repeated_headers_and_page_numbers():
    pages = [Page(i, f"ACME Report 2024\nBody text number {i} continues here.\n{i}") for i in range(1, 6)]
    cleaned = clean_pages(pages)
    for p in cleaned:
        assert "ACME Report" not in p.text
        assert not re.search(r"^\d+$", p.text, re.MULTILINE)
        assert "Body text" in p.text


def test_reflow_joins_wrapped_lines_and_hyphenation():
    page = Page(1, "This sentence was wrapped across\nseveral lines by the PDF and has a hyph-\nenated word.")
    text = clean_pages([page])[0].text
    assert "across several lines" in text
    assert "hyphenated" in text


def test_sections_break_at_headings_and_track_pages():
    pages = [Page(1, "Intro Heading\n\n" + "word " * 300), Page(2, "Second Heading\n\n" + "other " * 300)]
    sections = build_sections(pages, target_words=250, max_words=400)
    assert len(sections) >= 2
    assert sections[0].page_start == 1
    assert sections[-1].page_end == 2


def test_grounding_rejects_invented_facts_and_numbers():
    src = "Solar panels have an efficiency of about 20 percent."
    toks = content_tokens(src)
    assert support_score("Solar panels have an efficiency of 20 percent.", toks) >= 0.6
    assert support_score("Wind turbines spin in strong coastal storms.", toks) < 0.6
    assert numbers_supported("efficiency of 20 percent", src)
    assert not numbers_supported("efficiency of 45 percent", src)


# ---------------------------------------------------------------------------
# note format
# ---------------------------------------------------------------------------


def test_topic_note_round_trip():
    note = TopicNote(title="Solar Panels", summary="Panels make power.", aliases=["PV"],
                     facts=[Fact("Panels use silicon.", [Citation("a.pdf", 3), Citation("notes.txt", 2)])],
                     related=["Battery Storage"])
    text = render_topic(note)
    assert "[[a.pdf#page=3|a p.3]]" in text
    back = parse_topic(text)
    assert back.title == "Solar Panels"
    assert back.aliases == ["PV"]
    assert back.facts[0].text == "Panels use silicon."
    assert [(c.source, c.page) for c in back.facts[0].citations] == [("a.pdf", 3), ("notes.txt", 2)]
    assert back.related == ["Battery Storage"]


def test_title_key_merges_case_and_plurals():
    assert title_key("Solar Panels") == title_key("solar panel")


# ---------------------------------------------------------------------------
# ingestion
# ---------------------------------------------------------------------------


def test_ingest_builds_vault_merges_topics_and_logs(rag: BrainRAG, tmp_path: Path):
    a = write(tmp_path, "solar.txt", SOLAR_TEXT)
    b = write(tmp_path, "policy.txt", POLICY_TEXT)
    asyncio.run(rag.ingest(str(a)))
    asyncio.run(rag.ingest(str(b)))
    vault = rag.vault
    titles = sorted(n.title for n in vault.topics.values())
    assert titles == ["Battery Storage", "Solar Panels", "Solar Subsidy"]

    solar = vault.get("Solar Panels")
    shared = next(f for f in solar.facts if "photovoltaic cells" in f.text)
    assert {c.source for c in shared.citations} == {"solar.txt", "policy.txt"}  # merged, two citations
    assert not any("Moon" in f.text for f in solar.facts)  # ungrounded fact dropped
    subsidy = vault.get("Solar Subsidy")
    assert not any("45 percent" in f.text for f in subsidy.facts)  # invented number dropped

    root = vault.root
    assert (root / "originals" / "solar.txt").read_text(encoding="utf-8") == SOLAR_TEXT  # original kept as-is
    assert (root / "sources" / "Source - solar.md").exists()
    index = (root / "index.md").read_text(encoding="utf-8")
    assert "[[Solar Panels]]" in index and "[[Solar Subsidy]]" in index
    log = (root / "log.md").read_text(encoding="utf-8")
    assert "ingest | solar.txt" in log and "ingest | policy.txt" in log
    assert "system · fake-llm (test)" in log
    assert "updated [[Solar Panels]]" in log  # second file updated an existing note


def test_duplicate_file_is_skipped(rag: BrainRAG, tmp_path: Path):
    a = write(tmp_path, "solar.txt", SOLAR_TEXT)
    asyncio.run(rag.ingest(str(a)))
    again = asyncio.run(rag.ingest(str(a)))
    assert again["skipped"] is True
    assert len(rag.list_files()) == 1


def test_delete_file_removes_its_facts_and_empty_notes(rag: BrainRAG, tmp_path: Path):
    a = write(tmp_path, "solar.txt", SOLAR_TEXT)
    b = write(tmp_path, "policy.txt", POLICY_TEXT)
    asyncio.run(rag.ingest(str(a)))
    asyncio.run(rag.ingest(str(b)))
    policy_id = next(f["id"] for f in rag.list_files() if f["filename"] == "policy.txt")
    asyncio.run(rag.delete_file(policy_id))
    vault = rag.vault
    assert vault.get("Solar Subsidy") is None  # only came from policy.txt
    solar = vault.get("Solar Panels")
    assert all(c.source != "policy.txt" for f in solar.facts for c in f.citations)
    assert not (vault.root / "originals" / "policy.txt").exists()
    assert "delete | policy.txt" in (vault.root / "log.md").read_text(encoding="utf-8")


def test_external_edit_is_detected_and_logged(rag: BrainRAG, tmp_path: Path):
    asyncio.run(rag.ingest(str(write(tmp_path, "solar.txt", SOLAR_TEXT))))
    path = rag.vault.root / rag.vault.path_for(rag.vault.get("Battery Storage"))
    path.write_text(path.read_text(encoding="utf-8").replace("## Related", "- Batteries need cooling.\n\n## Related"),
                    encoding="utf-8")
    changed = asyncio.run(rag.refresh_vault())
    assert changed == 1
    log = (rag.vault.root / "log.md").read_text(encoding="utf-8")
    assert "user · external edit" in log and "Batteries need cooling" in log


def test_app_edit_is_logged(rag: BrainRAG, tmp_path: Path):
    asyncio.run(rag.ingest(str(write(tmp_path, "solar.txt", SOLAR_TEXT))))
    rel = rag.vault.path_for(rag.vault.get("Battery Storage"))
    content = (rag.vault.root / rel).read_text(encoding="utf-8") + "\n## My notes\nCheck warranty.\n"
    result = asyncio.run(rag.save_note(rel, content))
    assert result["changed"]
    assert "user · app editor" in (rag.vault.root / "log.md").read_text(encoding="utf-8")
    assert ("My notes", "Check warranty.") in rag.vault.get("Battery Storage").extra_sections


def test_note_paths_cannot_escape_vault(rag: BrainRAG):
    with pytest.raises(ValueError):
        rag.vault.resolve("../config.json")
    with pytest.raises(ValueError):
        rag.vault.resolve("topics/../../secret.md")


# ---------------------------------------------------------------------------
# answering
# ---------------------------------------------------------------------------


async def _collect(agen):
    return [e async for e in agen]


def test_answer_uses_vault_notes_and_drops_invalid_citations(rag: BrainRAG, tmp_path: Path):
    asyncio.run(rag.ingest(str(write(tmp_path, "solar.txt", SOLAR_TEXT))))
    events = asyncio.run(_collect(rag.ask("How do solar panels make electricity?")))
    done = events[-1]
    assert done["type"] == "done"
    assert done["notes"][0]["title"] == "Solar Panels"
    assert "[1]" in done["answer"] and "[9]" not in done["answer"]
    assert done["citations"][0]["file"] == "solar.txt"
    assert done["citations"][0]["excerpt"]


def test_empty_vault_answers_without_calling_the_model(rag: BrainRAG):
    events = asyncio.run(_collect(rag.ask("What is in my files?")))
    assert anvitha_rag.NOT_IN_VAULT in events[-1]["answer"]
    assert rag.llm.calls == []


def test_feedback_changes_note_weight(rag: BrainRAG, tmp_path: Path):
    asyncio.run(rag.ingest(str(write(tmp_path, "solar.txt", SOLAR_TEXT))))
    done = asyncio.run(_collect(rag.ask("How do solar panels work?")))[-1]
    rag.record_feedback(done["conversation_id"], 1)
    path = done["notes"][0]["path"]
    assert rag._weights[path] > 1.0


def test_grounding_removes_unsupported_sentences():
    from anvitha_rag import _ground_answer
    ctx = "## Net Metering\n- Net metering lets households with solar panels send surplus electricity to the grid and receive a credit on their bill. [1]"
    answer = ("Net metering lets households send surplus solar electricity to the grid for a bill credit [1]. "
              "It was invented in Paris in 1979 by the national utility company.")
    text, removed = _ground_answer(answer, ctx)
    assert "surplus" in text and "Paris" not in text
    assert removed and "Paris" in removed[0]
    text, _ = _ground_answer("Paris is the capital and largest city of France [1].", ctx)
    assert text == anvitha_rag.NOT_IN_VAULT


def test_unrelated_question_is_refused_without_model_call(rag: BrainRAG, tmp_path: Path):
    asyncio.run(rag.ingest(str(write(tmp_path, "solar.txt", SOLAR_TEXT))))
    calls_before = len(rag.llm.calls)
    rag.config["answer"]["min_score"] = 0.42
    events = asyncio.run(_collect(rag.ask("Who won the football world cup?")))
    assert anvitha_rag.NOT_IN_VAULT in events[-1]["answer"]
    assert len(rag.llm.calls) == calls_before


def test_misfiled_fact_moves_to_the_topic_it_names():
    from anvitha_rag import ExtractedTopic, _reassign_facts
    a = ExtractedTopic("Net Metering", [], "s", [Fact("Net metering gives a bill credit.", []),
                                                Fact("Subsidies cut solar costs by 80 percent.", [])], 0)
    b = ExtractedTopic("Solar Subsidies", [], "s", [Fact("Subsidies lower upfront cost.", [])], 0)
    out = _reassign_facts([a, b])
    assert [f.text for f in out[0].facts] == ["Net metering gives a bill credit."]
    assert "Subsidies cut solar costs by 80 percent." in [f.text for f in out[1].facts]


def test_prefix_matching_tolerates_word_forms():
    assert support_score("Inverters need replacement after 10 years", content_tokens("inverters need replacing after 10 years")) == 1.0


def test_grounding_trims_unsupported_clause_but_keeps_fact():
    from anvitha_rag import _ground_answer
    ctx = "## Inverters\n- Inverters usually need replacing after 10 to 15 years. [1]"
    text, removed = _ground_answer(
        "Inverters typically require replacement after 10 to 15 years due to aging and degradation of internal components.", ctx)
    assert text.startswith("Inverters typically require replacement after 10 to 15 years")
    assert "aging" not in text and "[1]" in text
    assert any("aging" in r for r in removed)


def test_same_fact_merges_paraphrases_with_same_numbers():
    from anvitha_rag import _same_fact
    assert _same_fact("A typical home battery stores between 10 and 15 kilowatt-hours of energy.",
                      "A typical unit stores between 10 and 15 kilowatt-hours.")
    assert not _same_fact("Panels last 25 years.", "Inverters last 10 to 15 years.")


def test_paraphrased_battery_facts_merge():
    from anvitha_rag import _same_fact
    assert _same_fact("Home batteries typically store between 10 and 15 kilowatt-hours of energy.",
                      "A typical unit stores between 10 and 15 kilowatt-hours.")


def test_citation_after_full_stop_stays_with_its_sentence():
    from anvitha_rag import _tidy_answer
    assert _tidy_answer("Turbines stop at 25 m/s. [1] Modern ones start at 3 m/s. [2]", 2) == \
        "Turbines stop at 25 m/s [1]. Modern ones start at 3 m/s [2]."


def test_follow_up_detection():
    from anvitha_rag import _is_follow_up
    assert _is_follow_up("How efficient are they?")
    assert _is_follow_up("How long do they last?")
    assert not _is_follow_up("What is net metering and why does it help?")
    assert not _is_follow_up("How much energy does a home battery store?")


def test_document_named_topic_is_renamed_not_dropped():
    from anvitha_rag import _strip_doc_words
    assert _strip_doc_words("Heat Pump Notes") == "Heat Pump"
    assert _strip_doc_words("Notes") == ""


def test_markdown_headings_become_section_headings():
    pages = clean_pages([Page(1, "# Heat pump notes\n\n## How heat pumps work\n\nA heat pump moves heat instead of burning fuel.")])
    sections = build_sections(pages, target_words=50, max_words=100)
    assert "#" not in sections[0].text
