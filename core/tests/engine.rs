//! Ingestion and answering end to end with a scripted fake model (ported from the Python tests).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anvitha_core::engine::Engine;
use anvitha_core::llm::{Chat, Embed, Message, OnDelta};
use anvitha_core::rules::NOT_IN_VAULT;
use anyhow::Result;
use async_trait::async_trait;
use serde_json::{json, Value};

const VOCAB: [&str; 14] = [
    "solar", "panel", "photovoltaic", "battery", "storage", "lithium", "wind", "turbine", "policy", "subsidy", "grid",
    "efficiency", "silicon", "cell",
];

struct FakeEmbed;

#[async_trait]
impl Embed for FakeEmbed {
    fn label(&self) -> String {
        "fake-embed (test)".into()
    }
    async fn embed(&self, texts: &[String], _query: bool) -> Result<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|t| {
                let low = t.to_lowercase();
                let v: Vec<f32> = VOCAB.iter().map(|w| low.matches(w).count() as f32 + 0.01).collect();
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.into_iter().map(|x| x / norm).collect()
            })
            .collect())
    }
}

#[derive(Default)]
struct FakeChat {
    calls: Mutex<Vec<String>>,
}

#[async_trait]
impl Chat for FakeChat {
    fn label(&self) -> String {
        "fake-llm (test)".into()
    }
    fn model(&self) -> String {
        "fake-llm".into()
    }
    async fn complete(&self, _s: &str, prompt: &str, _schema: Option<&Value>, _max: u32) -> Result<String> {
        self.calls.lock().unwrap().push(prompt.to_string());
        let reply = if prompt.contains("List the main topics") {
            let text = prompt.split("TEXT:\n\"\"\"\n").nth(1).unwrap_or("").split("\n\"\"\"").next().unwrap_or("");
            if text.contains("Panels are usually installed") {
                solar_topics()
            } else if text.contains("Governments offer a subsidy") {
                policy_topics()
            } else {
                json!({"topics": []})
            }
        } else if prompt.contains("summary of this topic") {
            let fact = prompt.lines().find_map(|l| l.strip_prefix("- ")).unwrap_or("");
            json!({"summary": fact})
        } else {
            json!({"summary": "A document about energy."})
        };
        Ok(reply.to_string())
    }
    async fn stream(&self, _s: &str, m: &[Message], _max: u32, on_delta: OnDelta<'_>) -> Result<()> {
        if m.last().is_some_and(|m| m.content.contains("QUESTION: How much do solar panels cost?")) {
            on_delta("That is not in the documents.");
            return Ok(());
        }
        for piece in ["Solar panels convert sunlight ", "into electricity [1]. ", "Bogus [9]."] {
            on_delta(piece);
        }
        Ok(())
    }
}

const SHARED: &str = "Solar panels use photovoltaic cells made of silicon to convert sunlight into electricity.";

fn solar_topics() -> Value {
    json!({"topics": [
        {"title": "Solar Panels", "aliases": ["photovoltaic cells"], "summary": "Solar panels convert sunlight into electricity.",
         "facts": [SHARED, "A typical silicon solar cell has an efficiency of about 20 percent.",
                   "Solar panels were invented on the Moon in 1802."]},
        {"title": "Battery Storage", "aliases": [], "summary": "Batteries store solar electricity.",
         "facts": ["Lithium battery storage keeps solar electricity for use at night.",
                   "Home batteries commonly store 10 kWh of energy."]}
    ]})
}

fn policy_topics() -> Value {
    json!({"topics": [
        {"title": "solar panels", "aliases": [], "summary": "Solar panels make electricity from sunlight.", "facts": [SHARED]},
        {"title": "Solar Subsidy", "aliases": [], "summary": "A subsidy lowers solar installation costs.",
         "facts": ["Governments offer a subsidy for solar panels to lower installation costs.",
                   "The subsidy covers 30 percent of the installation cost in the example programme.",
                   "The subsidy covers 45 percent of the cost."]}
    ]})
}

const SOLAR_TEXT: &str = "Solar Panels\n\nSolar panels use photovoltaic cells made of silicon to convert sunlight into \
electricity. A typical silicon solar cell has an efficiency of about 20 percent. Panels are usually installed on roofs \
facing the sun.\n\nBattery Storage\n\nLithium battery storage keeps solar electricity for use at night. Home batteries \
commonly store 10 kWh of energy.";

const POLICY_TEXT: &str = "Energy Policy\n\nGovernments offer a subsidy for solar panels to lower installation costs. \
Solar panels use photovoltaic cells made of silicon to convert sunlight into electricity. The subsidy covers 30 percent \
of the installation cost in the example programme.";

struct Rig {
    dir: tempfile::TempDir,
    engine: Engine,
    chat: Arc<FakeChat>,
}

impl Rig {
    fn new() -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"answer": {"min_score": 0.1}}"#).unwrap();
        let engine = Engine::open(&config, &dir.path().join("data"), &dir.path().join(".env")).unwrap();
        let chat = Arc::new(FakeChat::default());
        engine.set_models(chat.clone(), Arc::new(FakeEmbed));
        Rig { dir, engine, chat }
    }

    fn file(&self, name: &str, text: &str) -> PathBuf {
        let path = self.dir.path().join(name);
        std::fs::write(&path, text).unwrap();
        path
    }

    async fn ingest(&self, name: &str, text: &str) -> Value {
        self.engine.ingest(&self.file(name, text), None, &|_| {}).await.unwrap()
    }

    async fn ask(&self, question: &str) -> Value {
        self.engine.ask(question, None, None, &|_| {}).await.unwrap()
    }

    fn read(&self, rel: &str) -> String {
        std::fs::read_to_string(self.engine.vault_dir.join(rel)).unwrap()
    }

    fn note(&self, title: &str) -> Option<String> {
        let topic = self.engine.list_topics().into_iter().find(|t| t["title"] == title)?;
        Some(self.read(topic["path"].as_str().unwrap()))
    }
}

#[tokio::test]
async fn ingest_builds_merges_and_logs() {
    let rig = Rig::new();
    rig.ingest("solar.txt", SOLAR_TEXT).await;
    rig.ingest("policy.txt", POLICY_TEXT).await;
    let titles: Vec<String> =
        rig.engine.list_topics().iter().map(|t| t["title"].as_str().unwrap().to_string()).collect();
    assert_eq!(titles, ["Battery Storage", "Solar Panels", "Solar Subsidy"]);

    let solar = rig.note("Solar Panels").unwrap();
    let shared = solar.lines().find(|l| l.starts_with("- Solar panels use photovoltaic")).unwrap();
    assert!(shared.contains("solar.txt") && shared.contains("policy.txt"), "merged with two citations: {shared}");
    assert!(!solar.contains("Moon"), "ungrounded fact dropped");
    assert!(!rig.note("Solar Subsidy").unwrap().contains("45 percent"), "invented number dropped");

    assert_eq!(rig.read("originals/solar.txt"), SOLAR_TEXT);
    assert!(rig.read("sources/Source - solar.md").contains("[[sections/solar.txt/001"));
    assert!(std::fs::read_dir(rig.engine.vault_dir.join("sections/solar.txt")).unwrap().count() >= 1);
    let index = rig.read("index.md");
    assert!(index.contains("[[Solar Panels]]") && index.contains("[[Solar Subsidy]]"));
    let log = rig.read("log.md");
    assert!(log.contains("ingest | solar.txt") && log.contains("ingest | policy.txt"));
    assert!(log.contains("system · fake-llm (test)") && log.contains("updated [[Solar Panels]]"));
}

#[tokio::test]
async fn duplicate_file_is_skipped() {
    let rig = Rig::new();
    rig.ingest("solar.txt", SOLAR_TEXT).await;
    assert_eq!(rig.ingest("solar.txt", SOLAR_TEXT).await["skipped"], true);
    assert_eq!(rig.engine.list_files().unwrap().len(), 1);
}

#[tokio::test]
async fn delete_removes_facts_empty_notes_and_sections() {
    let rig = Rig::new();
    rig.ingest("solar.txt", SOLAR_TEXT).await;
    rig.ingest("policy.txt", POLICY_TEXT).await;
    let files = rig.engine.list_files().unwrap();
    let id = files.iter().find(|f| f["filename"] == "policy.txt").unwrap()["id"].as_i64().unwrap();
    rig.engine.delete_file(id).await.unwrap();
    assert!(rig.note("Solar Subsidy").is_none());
    assert!(!rig.note("Solar Panels").unwrap().contains("policy.txt"));
    assert!(!rig.engine.vault_dir.join("originals/policy.txt").exists());
    assert!(!rig.engine.vault_dir.join("sections/policy.txt").exists());
    assert!(rig.read("log.md").contains("delete | policy.txt"));
}

#[tokio::test]
async fn edits_inside_and_outside_the_app_are_logged() {
    let rig = Rig::new();
    rig.ingest("solar.txt", SOLAR_TEXT).await;
    let rel = "topics/Battery Storage.md";
    let changed = rig.read(rel).replace("## Related", "- Batteries need cooling.\n\n## Related");
    std::fs::write(rig.engine.vault_dir.join(rel), changed).unwrap();
    assert_eq!(rig.engine.refresh_vault().unwrap(), 1);
    let log = rig.read("log.md");
    assert!(log.contains("user · external edit") && log.contains("Batteries need cooling"));

    let edited = rig.read(rel) + "\n## My notes\nCheck warranty.\n";
    assert_eq!(rig.engine.save_note(rel, &edited).await.unwrap()["changed"], true);
    assert!(rig.read("log.md").contains("user · app editor"));
    assert!(rig.engine.save_note("topics/../../x.md", "x").await.is_err());
}

#[tokio::test]
async fn answer_cites_the_vault_and_drops_invalid_citations() {
    let rig = Rig::new();
    rig.ingest("solar.txt", SOLAR_TEXT).await;
    let done = rig.ask("How do solar panels make electricity?").await;
    assert_eq!(done["notes"][0]["title"], "Solar Panels");
    let answer = done["answer"].as_str().unwrap();
    assert!(answer.contains("[1]") && !answer.contains("[9]"), "{answer}");
    assert_eq!(done["citations"][0]["file"], "solar.txt");
    assert!(!done["citations"][0]["excerpt"].as_str().unwrap().is_empty());

    let id = done["conversation_id"].as_i64().unwrap();
    rig.engine.record_feedback(id, 1.0).unwrap();
    let session = done["session_id"].as_str().unwrap();
    assert_eq!(rig.engine.history(session, 10).unwrap()[0]["feedback"], 1.0);
}

#[tokio::test]
async fn empty_vault_and_unrelated_questions_never_call_the_model() {
    let rig = Rig::new();
    assert!(rig.ask("What is in my files?").await["answer"].as_str().unwrap().contains(NOT_IN_VAULT));
    assert!(rig.chat.calls.lock().unwrap().is_empty());

    rig.ingest("solar.txt", SOLAR_TEXT).await;
    let before = rig.chat.calls.lock().unwrap().len();
    // The fake embeddings rate everything as similar, so require a shared word as well.
    rig.engine.set_config("answer", "strong_score", json!(2.0));
    assert!(rig.ask("Who won the football world cup?").await["answer"].as_str().unwrap().contains(NOT_IN_VAULT));
    assert_eq!(rig.chat.calls.lock().unwrap().len(), before);
}

#[tokio::test]
async fn files_are_connected_and_every_line_has_a_source() {
    let rig = Rig::new();
    rig.ingest("solar.txt", SOLAR_TEXT).await;
    rig.ingest("policy.txt", POLICY_TEXT).await;

    let subsidy = rig.note("Solar Subsidy").unwrap();
    let link = subsidy.lines().find(|l| l.starts_with("- [[Solar Panels]] — ")).expect("linked, with a reason");
    assert!(link.contains("solar.txt"), "the reason comes from the other file: {link}");

    let map = rig.read("connections.md");
    assert!(map.contains("### [[Solar Panels]]") && map.contains("Solar Subsidy"), "{map}");

    // Every line of content names where it came from.
    let section = std::fs::read_dir(rig.engine.vault_dir.join("sections/solar.txt")).unwrap().next().unwrap().unwrap();
    let section = std::fs::read_to_string(section.path()).unwrap();
    let pages = [subsidy, rig.note("Solar Panels").unwrap(), map, section];
    for note in &pages {
        let body = note.rsplit("---\n").next().unwrap();
        for line in body.lines().filter(|l| l.starts_with("- ") && !l.contains("(none")) {
            assert!(line.contains(".txt"), "no source: {line}");
        }
    }

    // Removing a file removes it from every reason too.
    let files = rig.engine.list_files().unwrap();
    let id = files.iter().find(|f| f["filename"] == "solar.txt").unwrap()["id"].as_i64().unwrap();
    rig.engine.delete_file(id).await.unwrap();
    for topic in rig.engine.list_topics() {
        assert!(!rig.read(topic["path"].as_str().unwrap()).contains("solar.txt"));
    }
}

#[tokio::test]
async fn an_on_topic_question_the_files_cannot_answer_is_refused() {
    let rig = Rig::new();
    rig.ingest("solar.txt", SOLAR_TEXT).await;
    let done = rig.engine.ask("How much do solar panels cost?", None, None, &|_| {}).await.unwrap();
    assert!(done["answer"].as_str().unwrap().starts_with(NOT_IN_VAULT), "{done}");
    assert!(done["citations"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn a_file_that_produced_no_notes_is_still_answerable() {
    let rig = Rig::new();
    // The fake model returns no topics for this text, as a small model sometimes does.
    rig.ingest("cells.txt", "Photovoltaic cells made of silicon turn sunlight into electricity in solar panels.").await;
    assert!(rig.engine.list_topics().is_empty());
    let done = rig.ask("What do solar panels do?").await;
    assert!(!done["answer"].as_str().unwrap().starts_with(NOT_IN_VAULT), "{done}");
    assert_eq!(done["citations"][0]["file"], "cells.txt");
}

struct NeverHolds;

impl anvitha_core::checker::Judge for NeverHolds {
    fn holds(&self, _question: &str, _passage: &str) -> Result<bool> {
        Ok(false)
    }
}

#[tokio::test]
async fn a_failed_answer_check_refuses_without_asking_the_chat_model_unless_switched_off() {
    let rig = Rig::new();
    rig.ingest("cells.txt", "Photovoltaic cells made of silicon turn sunlight into electricity in solar panels.").await;
    rig.engine.set_judge(Arc::new(NeverHolds));
    let done = rig.ask("What do solar panels do?").await;
    assert!(done["answer"].as_str().unwrap().starts_with(NOT_IN_VAULT), "{done}");
    assert_eq!(done["citations"], json!([]));

    rig.engine.update_settings(&json!({"answer": {"only_from_files": false}})).unwrap();
    rig.engine.set_models(Arc::new(FakeChat::default()), Arc::new(FakeEmbed));
    let done = rig.ask("What do solar panels do?").await;
    assert_eq!(done["citations"][0]["file"], "cells.txt", "{done}");
}

#[tokio::test]
async fn a_correction_is_remembered_and_the_map_follows_the_files() {
    let rig = Rig::new();
    rig.ingest("cells.txt", "Photovoltaic cells made of silicon turn sunlight into electricity in solar panels.").await;
    let map = || std::fs::read_to_string(rig.engine.vault_dir.join("backbone.md")).unwrap();
    assert!(map().contains("## cells.txt"), "{}", map());

    let first = rig.ask("What do solar panels do?").await;
    rig.engine.correct(first["conversation_id"].as_i64().unwrap(), "They charge the school battery.").await.unwrap();
    assert!(map().contains("What do solar panels do?"));
    // The file produced no topics, and is still on the graph, hanging from the backbone.
    let graph = rig.engine.graph();
    let has = |a: &str, b: &str| graph["edges"].as_array().unwrap().iter().any(|e| e["source"] == a && e["target"] == b);
    assert!(has("Backbone", "Source - cells") && has("Backbone", "Lessons") && has("Backbone", "Index"), "{graph}");
    let again = rig.ask("what do solar panels do").await;
    assert!(again["answer"].as_str().unwrap().starts_with("They charge the school battery."), "{again}");
    assert!(again["answer"].as_str().unwrap().contains("From your correction"));
    // Asking and answering on their own teach it nothing.
    let lessons = std::fs::read_to_string(rig.engine.vault_dir.join("learn.md")).unwrap();
    assert_eq!(lessons.matches("\n## ").count(), 1);

    let file = rig.engine.list_files().unwrap()[0]["id"].as_i64().unwrap();
    rig.engine.delete_file(file).await.unwrap();
    assert!(!map().contains("## cells.txt"));
}
