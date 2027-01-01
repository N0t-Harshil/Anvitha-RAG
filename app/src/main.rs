//! Desktop shell: the screen in `web/` talking to the engine in `core/`. No server, no open port.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anvitha_core::engine::Engine;
use anvitha_core::llm;
use percent_encoding::{percent_decode_str, utf8_percent_encode, NON_ALPHANUMERIC};
use serde_json::{json, Value};
use tauri::ipc::{Channel, InvokeBody, Request};
use tauri::{AppHandle, Manager, State, WebviewUrl, WebviewWindowBuilder};

struct App {
    engine: Arc<Engine>,
    /// The answer being written, so that Stop can end it.
    answering: Mutex<Option<tauri::async_runtime::JoinHandle<()>>>,
    uploads: PathBuf,
}

type Reply = Result<Value, String>;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn decode(s: &str) -> String {
    percent_decode_str(s).decode_utf8_lossy().into_owned()
}

/// Every plain request the screen makes, using the same paths as the old web server.
#[tauri::command]
async fn api(state: State<'_, App>, method: String, path: String, body: Option<Value>) -> Reply {
    let engine = &state.engine;
    let body = body.unwrap_or(Value::Null);
    let (route, query) = path.split_once('?').unwrap_or((&path, ""));
    let param = |name: &str| {
        query
            .split('&')
            .filter_map(|p| p.split_once('='))
            .find(|(k, _)| *k == name)
            .map(|(_, v)| decode(v))
            .unwrap_or_default()
    };
    let parts: Vec<String> = route.trim_start_matches("/api/").split('/').map(decode).collect();
    let parts: Vec<&str> = parts.iter().map(String::as_str).collect();
    let str_of = |key: &str| body[key].as_str().unwrap_or("").to_string();

    let out = match (method.as_str(), parts.as_slice()) {
        ("GET", ["status"]) => engine.status().map_err(text)?,
        ("GET", ["health"]) => engine.health().await,
        ("POST", ["feedback"]) => {
            let id = body["conversation_id"].as_i64().ok_or("Missing conversation.")?;
            engine.record_feedback(id, body["score"].as_f64().unwrap_or(0.0)).map_err(text)?;
            json!({"ok": true})
        }
        ("POST", ["correct"]) => {
            let id = body["conversation_id"].as_i64().ok_or("Missing conversation.")?;
            engine.correct(id, &str_of("text")).await.map_err(text)?;
            json!({"ok": true})
        }
        ("GET", ["sessions"]) => json!(engine.list_sessions().map_err(text)?),
        ("POST", ["sessions"]) => json!({"session_id": engine.create_session(body["name"].as_str()).map_err(text)?}),
        ("PATCH", ["sessions", id]) => {
            engine.rename_session(id, &str_of("name")).map_err(text)?;
            json!({"ok": true})
        }
        ("DELETE", ["sessions", id]) => {
            engine.delete_session(id).map_err(text)?;
            json!({"ok": true})
        }
        ("GET", ["sessions", id, "messages"]) => json!(engine.history(id, 200).map_err(text)?),
        ("GET", ["files"]) => json!(engine.list_files().map_err(text)?),
        ("DELETE", ["files", id]) => engine.delete_file(id.parse().map_err(text)?).await.map_err(text)?,
        ("GET", ["vault", "topics"]) => {
            engine.refresh_vault().map_err(text)?;
            json!({"topics": engine.list_topics(), "sources": engine.list_sources(), "stats": engine.stats().map_err(text)?})
        }
        ("GET", ["vault", "note"]) => engine.get_note(&param("path")).map_err(text)?,
        ("PUT", ["vault", "note"]) => engine.save_note(&str_of("path"), &str_of("content")).await.map_err(text)?,
        ("GET", ["vault", "resolve"]) => json!({"path": engine.resolve_link(&param("target"))}),
        ("GET", ["vault", "graph"]) => engine.graph(),
        ("GET", ["vault", "log"]) => json!(engine.log_entries()),
        ("GET", ["settings"]) => engine.settings(),
        ("PUT", ["settings"]) => engine.update_settings(&body).map_err(text)?,
        ("POST", ["settings", "key"]) => {
            engine.save_api_key(&str_of("provider"), &str_of("key")).map_err(text)?;
            engine.settings()
        }
        ("POST", ["settings", "test"]) => engine.test_connection().await,
        ("POST", ["settings", "checker"]) => {
            engine.install_checker(&|_| {}).await.map_err(text)?;
            engine.settings()
        }
        ("GET", ["providers", provider, "models"]) => match llm::list_models(provider, &param("base_url")).await {
            Ok(models) => json!({"models": models}),
            Err(e) => json!({"models": [], "error": e.to_string()}),
        },
        _ => return Err(format!("Unknown request: {method} {route}")),
    };
    Ok(out)
}

#[tauri::command]
async fn chat(
    state: State<'_, App>,
    question: String,
    session_id: Option<String>,
    style: Option<String>,
    on_event: Channel<Value>,
) -> Result<(), String> {
    if question.trim().is_empty() {
        return Err("Ask a question first.".into());
    }
    let engine = state.engine.clone();
    let (finished, wait) = tokio::sync::oneshot::channel::<()>();
    let task = tauri::async_runtime::spawn(async move {
        let emit = |e: Value| {
            let _ = on_event.send(e);
        };
        if let Err(e) = engine.ask(question.trim(), session_id.as_deref(), style.as_deref(), &emit).await {
            emit(json!({"type": "error", "error": e.to_string()}));
        }
        let _ = finished.send(());
    });
    *state.answering.lock().unwrap() = Some(task);
    // Ends when the answer is finished, or when Stop drops the task.
    let _ = wait.await;
    Ok(())
}

#[tauri::command]
fn stop(state: State<'_, App>) {
    if let Some(task) = state.answering.lock().unwrap().take() {
        task.abort();
    }
}

/// Keep a dropped file's bytes until `ingest` reads it.
#[tauri::command]
fn upload(state: State<'_, App>, request: Request<'_>) -> Result<String, String> {
    let InvokeBody::Raw(bytes) = request.body() else { return Err("No file data.".into()) };
    let name = request.headers().get("name").and_then(|v| v.to_str().ok()).map(decode).unwrap_or_default();
    let name = Path::new(&name).file_name().ok_or("That file has no name.")?.to_owned();
    std::fs::create_dir_all(&state.uploads).map_err(text)?;
    let path = state.uploads.join(&name);
    std::fs::write(&path, bytes).map_err(text)?;
    Ok(name.to_string_lossy().into_owned())
}

#[tauri::command]
async fn ingest(state: State<'_, App>, names: Vec<String>, on_event: Channel<Value>) -> Result<(), String> {
    let count = names.len();
    for (i, name) in names.iter().enumerate() {
        let Some(plain) = Path::new(name).file_name() else { continue };
        let path = state.uploads.join(plain);
        let result = state
            .engine
            .ingest(&path, Some(name), &|mut e: Value| {
                e["type"] = json!("progress");
                e["file"] = json!(name);
                e["index"] = json!(i + 1);
                e["count"] = json!(count);
                let _ = on_event.send(e);
            })
            .await;
        let _ = std::fs::remove_file(&path);
        if let Err(e) = result {
            let _ = on_event.send(json!({"type": "error", "file": name, "error": e.to_string()}));
        }
    }
    let _ = on_event.send(json!({"type": "finished", "stats": state.engine.stats().map_err(text)?}));
    Ok(())
}

#[tauri::command]
async fn build(state: State<'_, App>, file_id: i64, on_event: Channel<Value>) -> Result<(), String> {
    let result = state
        .engine
        .build_vault_for_file(file_id, &|mut e: Value| {
            e["type"] = json!("progress");
            let _ = on_event.send(e);
        })
        .await;
    if let Err(e) = result {
        let _ = on_event.send(json!({"type": "error", "error": e.to_string()}));
    }
    let _ = on_event.send(json!({"type": "finished", "stats": state.engine.stats().map_err(text)?}));
    Ok(())
}

/// PDFs and plain text open in a reader window (so `#page=` works); Office files in their own program.
/// Async: creating a window from a blocking command deadlocks on Windows.
#[tauri::command]
async fn open_original(app: AppHandle, state: State<'_, App>, name: String, page: Option<u32>) -> Result<(), String> {
    let path = state.engine.original_path(&name).map_err(text)?;
    if content_type(&path).is_none() {
        return tauri_plugin_opener::open_path(path, None::<&str>).map_err(text);
    }
    let mut url = format!("http://original.localhost/{}", utf8_percent_encode(&name, NON_ALPHANUMERIC));
    if let Some(page) = page {
        url.push_str(&format!("#page={page}"));
    }
    if let Some(old) = app.get_webview_window("original") {
        let _ = old.destroy();
    }
    WebviewWindowBuilder::new(&app, "original", WebviewUrl::External(url.parse().map_err(text)?))
        // Windows that share a data folder must be started with the same settings as the main one.
        .additional_browser_args("--disable-gpu --disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection")
        .title(name)
        .inner_size(900.0, 900.0)
        .build()
        .map_err(text)?;
    Ok(())
}

#[tauri::command]
fn open_url(url: String) -> Result<(), String> {
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        return Err("Only web links can be opened.".into());
    }
    tauri_plugin_opener::open_url(url, None::<&str>).map_err(text)
}

/// What the reader window may show. Never HTML, so a file from outside cannot run anything.
fn content_type(path: &Path) -> Option<&'static str> {
    match path.extension()?.to_str()?.to_lowercase().as_str() {
        "pdf" => Some("application/pdf"),
        "txt" | "md" | "markdown" | "tex" | "csv" => Some("text/plain; charset=utf-8"),
        _ => None,
    }
}

/// The folder holding config.json, .env and data/: beside the program or a parent of it (a source
/// checkout), otherwise the user's app-data folder.
fn home(app: &AppHandle) -> PathBuf {
    let exe = std::env::current_exe().unwrap_or_default();
    exe.ancestors()
        .skip(1)
        .take(3)
        .find(|d| d.join("data").is_dir() || d.join("config.json").is_file())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| app.path().app_data_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

fn main() {
    tauri::Builder::default()
        .register_uri_scheme_protocol("original", |ctx, request| {
            let name = decode(request.uri().path().trim_start_matches('/'));
            let found = ctx.app_handle().state::<App>().engine.original_path(&name).ok().and_then(|p| {
                Some((content_type(&p)?, std::fs::read(&p).ok()?))
            });
            let (status, kind, body) = match found {
                Some((kind, body)) => (200, kind, body),
                None => (404, "text/plain", b"Not found".to_vec()),
            };
            tauri::http::Response::builder()
                .status(status)
                .header("Content-Type", kind)
                .header("X-Content-Type-Options", "nosniff")
                .body(Cow::Owned(body))
                .expect("fixed headers")
        })
        .setup(|app| {
            let root = home(app.handle());
            std::fs::create_dir_all(&root)?;
            let data = std::env::var_os("ANVITHA_DATA").map(PathBuf::from).unwrap_or_else(|| root.join("data"));
            let engine = Arc::new(
                Engine::open(&root.join("config.json"), &data, &root.join(".env")).map_err(|e| e.to_string())?,
            );
            let warm = engine.clone();
            tauri::async_runtime::spawn(async move { warm.warmup().await });
            let uploads = std::env::temp_dir().join(format!("anvitha-{}", std::process::id()));
            app.manage(App { engine, answering: Mutex::new(None), uploads });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![api, chat, stop, upload, ingest, build, open_original, open_url])
        .run(tauri::generate_context!())
        .expect("ANVITHA could not start");
}
