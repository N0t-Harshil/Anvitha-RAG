//! Terminal access to the same engine: add files, ask questions, run the benchmark.
//!
//!     anvitha-cli add FILE...
//!     anvitha-cli ask "question"
//!     anvitha-cli bench DATA_DIR OUT.json
//!     anvitha-cli batch QUESTIONS.json OUT.json
//!
//! ANVITHA_DATA sets the data folder (default: ./data).

use std::path::{Path, PathBuf};
use std::time::Instant;

use anvitha_core::engine::Engine;
use anyhow::{bail, Result};
use serde_json::{json, Value};

fn open(data: &Path) -> Result<Engine> {
    Engine::open(Path::new("config.json"), data, Path::new(".env"))
}

async fn add(engine: &Engine, file: &Path) -> Result<Value> {
    let result = engine
        .ingest(file, None, &|e| println!("  {}", e["message"].as_str().unwrap_or("")))
        .await?;
    Ok(result)
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let data = PathBuf::from(std::env::var("ANVITHA_DATA").unwrap_or_else(|_| "data".into()));
    match args.first().map(String::as_str) {
        Some("add") if args.len() > 1 => {
            let engine = open(&data)?;
            for f in &args[1..] {
                add(&engine, Path::new(f)).await?;
            }
        }
        Some("ask") if args.len() > 1 => {
            let engine = open(&data)?;
            let done = engine.ask(&args[1..].join(" "), None, None, &|_| {}).await?;
            println!("{}", done["answer"].as_str().unwrap_or(""));
            for c in done["citations"].as_array().into_iter().flatten() {
                println!("  [{}] {} {}", c["n"], c["file"].as_str().unwrap_or(""), c["page"]);
            }
        }
        Some("checker") => {
            open(&data)?.install_checker(&|mb| eprint!("\r  {mb} MB")).await?;
            eprintln!("\nThe answer checker is installed.");
        }
        Some("bench") if args.len() == 3 => bench(Path::new(&args[1]), Path::new(&args[2])).await?,
        Some("batch") if args.len() == 3 => batch(&open(&data)?, Path::new(&args[1]), Path::new(&args[2])).await?,
        _ => bail!("Usage: anvitha-cli add FILE... | ask QUESTION | bench DATA_DIR OUT.json | batch IN.json OUT.json | checker"),
    }
    Ok(())
}

/// Same measurements as bench/baseline_python.py. Memory is sampled from outside by bench/run.ps1.
async fn bench(data: &Path, out: &Path) -> Result<()> {
    let started = Instant::now();
    let engine = open(data)?;
    let startup = started.elapsed().as_secs_f64();
    engine.warmup().await;

    let mut samples: Vec<PathBuf> = std::fs::read_dir("samples")?.filter_map(|e| Some(e.ok()?.path())).filter(|p| p.is_file()).collect();
    samples.sort();
    let mut ingest = serde_json::Map::new();
    for file in &samples {
        let t = Instant::now();
        let r = add(&engine, file).await?;
        let name = file.file_name().unwrap_or_default().to_string_lossy().into_owned();
        ingest.insert(name, json!({"s": t.elapsed().as_secs_f64(), "topics": r["topics"], "facts": r["facts"],
                                   "dropped": r["dropped"]}));
    }

    let questions: Value = serde_json::from_str(&std::fs::read_to_string("bench/questions.json")?)?;
    let covered = questions["covered"].as_array().into_iter().flatten().map(|c| (c[0].clone(), Some(c[1].clone())));
    let uncovered = questions["uncovered"].as_array().into_iter().flatten().map(|q| (q.clone(), None));
    let mut answers = vec![];
    for (question, expect) in covered.chain(uncovered) {
        let question = question.as_str().unwrap_or("");
        let session = engine.create_session(None)?;
        let t = Instant::now();
        let first = std::sync::Mutex::new(None);
        let done = engine
            .ask(question, Some(&session), None, &|e| {
                if e["type"] == "token" {
                    first.lock().unwrap().get_or_insert(t.elapsed().as_secs_f64());
                }
            })
            .await?;
        let answer = done["answer"].as_str().unwrap_or("").to_string();
        let refused = answer.starts_with("Your vault doesn't cover");
        let ok = match &expect {
            None => refused,
            Some(words) => !refused && words.as_array().into_iter().flatten().all(|w| answer.contains(w.as_str().unwrap_or(""))),
        };
        let first = *first.lock().unwrap();
        answers.push(json!({"q": question, "covered": expect.is_some(), "ok": ok, "first_s": first,
                            "total_s": t.elapsed().as_secs_f64(), "answer": answer}));
    }
    let result = json!({"startup_s": startup, "ingest": ingest, "answers": answers});
    std::fs::write(out, serde_json::to_string_pretty(&result)?)?;
    Ok(())
}

/// Ask a list of questions, keeping both what the model wrote and what survived the check (bench/compare.py).
async fn batch(engine: &Engine, questions: &Path, out: &Path) -> Result<()> {
    let questions: Vec<String> = serde_json::from_str(&std::fs::read_to_string(questions)?)?;
    let mut answers = vec![];
    for q in questions {
        let session = engine.create_session(None)?;
        let raw = std::sync::Mutex::new(String::new());
        let done = engine
            .ask(&q, Some(&session), None, &|e| {
                if e["type"] == "token" {
                    raw.lock().unwrap().push_str(e["text"].as_str().unwrap_or(""));
                }
            })
            .await?;
        answers.push(json!({"q": q, "raw": raw.into_inner().unwrap(), "answer": done["answer"]}));
    }
    std::fs::write(out, serde_json::to_string(&answers)?)?;
    Ok(())
}
