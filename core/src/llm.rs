//! Model providers over plain HTTP: Ollama, OpenAI-compatible endpoints and Anthropic.
//! Error messages are safe to show in the UI.

use std::sync::LazyLock;
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use regex::Regex;
use serde::Serialize;
use serde_json::{json, Value};
use tokio::sync::Semaphore;

#[derive(Clone, Copy, PartialEq, Debug, Serialize)]
pub enum Kind {
    Ollama,
    OpenAi,
    Anthropic,
}

#[derive(Debug, Serialize)]
pub struct Provider {
    pub id: &'static str,
    pub label: &'static str,
    pub kind: Kind,
    pub base_url: &'static str,
    pub key_env: Option<&'static str>,
    pub embeddings: bool,
    pub local: bool,
    pub chat_model: &'static str,
    pub embed_model: &'static str,
    /// Supports response_format={"type": "json_object"}.
    pub json_mode: bool,
}

macro_rules! provider {
    ($id:expr, $label:expr, $kind:ident, $url:expr, $key:expr, $emb:expr, $local:expr, $chat:expr, $embed:expr, $json:expr) => {
        Provider {
            id: $id, label: $label, kind: Kind::$kind, base_url: $url, key_env: $key,
            embeddings: $emb, local: $local, chat_model: $chat, embed_model: $embed, json_mode: $json,
        }
    };
}

pub static PROVIDERS: [Provider; 25] = [
    provider!("ollama", "Ollama", Ollama, "http://localhost:11434", None, true, true, "qwen3.5:0.8b", "nomic-embed-text", true),
    provider!("lmstudio", "LM Studio", OpenAi, "http://localhost:1234/v1", None, true, true, "", "", false),
    provider!("openai", "OpenAI", OpenAi, "https://api.openai.com/v1", Some("OPENAI_API_KEY"), true, false, "gpt-5-mini", "text-embedding-3-small", true),
    provider!("anthropic", "Anthropic (Claude)", Anthropic, "https://api.anthropic.com", Some("ANTHROPIC_API_KEY"), false, false, "claude-opus-5-5", "", true),
    provider!("gemini", "Google Gemini", OpenAi, "https://generativelanguage.googleapis.com/v1beta/openai", Some("GEMINI_API_KEY"), true, false, "gemini-2.5-flash", "text-embedding-004", true),
    provider!("openrouter", "OpenRouter", OpenAi, "https://openrouter.ai/api/v1", Some("OPENROUTER_API_KEY"), false, false, "openai/gpt-5-mini", "", true),
    provider!("groq", "Groq", OpenAi, "https://api.groq.com/openai/v1", Some("GROQ_API_KEY"), false, false, "llama-3.1-8b-instant", "", true),
    provider!("deepseek", "DeepSeek", OpenAi, "https://api.deepseek.com/v1", Some("DEEPSEEK_API_KEY"), false, false, "deepseek-chat", "", true),
    provider!("mistral", "Mistral", OpenAi, "https://api.mistral.ai/v1", Some("MISTRAL_API_KEY"), true, false, "mistral-small-latest", "mistral-embed", true),
    provider!("together", "Together AI", OpenAi, "https://api.together.xyz/v1", Some("TOGETHER_API_KEY"), true, false, "meta-llama/Llama-3.3-70B-Instruct-Turbo", "BAAI/bge-base-en-v1.5", true),
    provider!("xai", "xAI (Grok)", OpenAi, "https://api.x.ai/v1", Some("XAI_API_KEY"), false, false, "grok-3-mini", "", true),
    provider!("cohere", "Cohere", OpenAi, "https://api.cohere.com/compatibility/v1", Some("COHERE_API_KEY"), true, false, "", "", false),
    provider!("perplexity", "Perplexity", OpenAi, "https://api.perplexity.ai", Some("PERPLEXITY_API_KEY"), false, false, "", "", false),
    provider!("nvidia", "NVIDIA NIM", OpenAi, "https://integrate.api.nvidia.com/v1", Some("NVIDIA_API_KEY"), true, false, "", "", false),
    provider!("cerebras", "Cerebras", OpenAi, "https://api.cerebras.ai/v1", Some("CEREBRAS_API_KEY"), false, false, "", "", false),
    provider!("fireworks", "Fireworks AI", OpenAi, "https://api.fireworks.ai/inference/v1", Some("FIREWORKS_API_KEY"), true, false, "", "", false),
    provider!("huggingface", "Hugging Face", OpenAi, "https://router.huggingface.co/v1", Some("HF_TOKEN"), false, false, "", "", false),
    provider!("qwen", "Qwen (Alibaba)", OpenAi, "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", Some("DASHSCOPE_API_KEY"), true, false, "", "", false),
    provider!("moonshot", "Moonshot (Kimi)", OpenAi, "https://api.moonshot.ai/v1", Some("MOONSHOT_API_KEY"), false, false, "", "", false),
    provider!("zai", "Z.ai (GLM)", OpenAi, "https://api.z.ai/api/paas/v4", Some("ZAI_API_KEY"), false, false, "", "", false),
    provider!("azure", "Azure OpenAI", OpenAi, "", Some("AZURE_OPENAI_API_KEY"), true, false, "", "", false),
    provider!("llamacpp", "llama.cpp", OpenAi, "http://localhost:8080/v1", None, true, true, "", "", false),
    provider!("jan", "Jan", OpenAi, "http://localhost:1337/v1", None, true, true, "", "", false),
    provider!("vllm", "vLLM", OpenAi, "http://localhost:8000/v1", None, true, true, "", "", false),
    provider!("custom", "Custom (OpenAI-compatible)", OpenAi, "", Some("CUSTOM_API_KEY"), true, false, "", "", false),
];

pub fn provider(id: &str) -> Result<&'static Provider> {
    PROVIDERS.iter().find(|p| p.id == id).ok_or_else(|| anyhow!("Unknown provider '{id}'."))
}

pub fn api_key(p: &Provider) -> Option<String> {
    let v = std::env::var(p.key_env?).ok()?.trim().to_string();
    (!v.is_empty()).then_some(v)
}

static FENCE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?im)^```(?:json)?\s*|\s*```$").unwrap());
static TRAILING_COMMA: LazyLock<Regex> = LazyLock::new(|| Regex::new(r",\s*([}\]])").unwrap());

/// Small models wrap JSON in prose or code fences.
pub fn parse_json(text: &str) -> Option<Value> {
    let cleaned = FENCE.replace_all(text.trim(), "");
    if let Ok(v) = serde_json::from_str(&cleaned) {
        return Some(v);
    }
    let start = cleaned.find('{')?;
    let (mut depth, mut in_str, mut escape) = (0, false, false);
    for (i, c) in cleaned[start..].char_indices() {
        if in_str {
            match c {
                _ if escape => escape = false,
                '\\' => escape = true,
                '"' => in_str = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    let candidate = TRAILING_COMMA.replace_all(&cleaned[start..start + i + 1], "$1");
                    return serde_json::from_str(&candidate).ok();
                }
            }
            _ => {}
        }
    }
    None
}

#[derive(Clone, Debug, Serialize)]
pub struct Message {
    pub role: &'static str,
    pub content: String,
}

pub type OnDelta<'a> = &'a mut (dyn FnMut(&str) + Send);

#[async_trait]
pub trait Chat: Send + Sync {
    fn label(&self) -> String;
    fn model(&self) -> String;
    /// One non-streaming reply. With a schema the reply is JSON text.
    async fn complete(&self, system: &str, prompt: &str, schema: Option<&Value>, max_tokens: u32) -> Result<String>;
    async fn stream(&self, system: &str, messages: &[Message], max_tokens: u32, on_delta: OnDelta<'_>) -> Result<()>;
    /// Load a local model into memory so the first real call is fast. Best effort.
    async fn warmup(&self) {}
}

#[async_trait]
pub trait Embed: Send + Sync {
    fn label(&self) -> String;
    /// Unit-length vectors, one per text. `query` selects the query-side task prefix.
    async fn embed(&self, texts: &[String], query: bool) -> Result<Vec<Vec<f32>>>;
}

struct Http {
    provider: &'static Provider,
    model: String,
    base_url: String,
    client: reqwest::Client,
}

fn text_at<'a>(v: &'a Value, path: &str) -> &'a str {
    v.pointer(path).and_then(Value::as_str).unwrap_or("")
}

impl Http {
    fn new(cfg: &Value, embedding: bool) -> Result<Http> {
        let p = provider(cfg["provider"].as_str().unwrap_or("ollama"))?;
        if embedding && !p.embeddings {
            bail!("{} does not offer embeddings. Pick another embedding provider.", p.label);
        }
        let pick = |key: &str, default: &str| {
            cfg[key].as_str().filter(|s| !s.is_empty()).unwrap_or(default).to_string()
        };
        let model = pick("model", if embedding { p.embed_model } else { p.chat_model });
        if model.is_empty() {
            let what = if embedding { "an embedding model" } else { "a model" };
            bail!("Choose {what} for {} in Settings.", p.label);
        }
        let timeout = cfg["timeout_seconds"].as_f64().unwrap_or(if embedding { 120.0 } else { 300.0 });
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .read_timeout(Duration::from_secs_f64(timeout.max(1.0)))
            .build()?;
        Ok(Http { provider: p, model, base_url: pick("base_url", p.base_url).trim_end_matches('/').to_string(), client })
    }

    fn label(&self) -> String {
        format!("{} ({})", self.model, self.provider.label)
    }

    fn request(&self, method: reqwest::Method, path: &str) -> Result<reqwest::RequestBuilder> {
        let p = self.provider;
        if self.base_url.is_empty() {
            bail!("Set a base URL for {} in Settings.", p.label);
        }
        let mut req = self.client.request(method, format!("{}{path}", self.base_url));
        let key = api_key(p);
        if let Some(env) = p.key_env {
            if key.is_none() && !p.local && p.id != "custom" {
                bail!("Add your {} API key in Settings ({env}).", p.label);
            }
        }
        match (p.kind, key) {
            (Kind::Anthropic, Some(k)) => req = req.header("x-api-key", k).header("anthropic-version", "2023-06-01"),
            (_, Some(k)) => req = req.bearer_auth(k),
            _ => {}
        }
        Ok(req)
    }

    fn wrap(&self, e: reqwest::Error) -> anyhow::Error {
        if e.is_timeout() {
            anyhow!("{} did not answer in time. Raise llm.timeout_seconds in config.json or pick a faster model.", self.label())
        } else if e.is_connect() && self.provider.kind == Kind::Ollama {
            anyhow!("Cannot reach Ollama. Start it with: ollama serve")
        } else {
            anyhow!("{} error: {e}", self.provider.label)
        }
    }

    async fn checked(&self, req: reqwest::RequestBuilder) -> Result<reqwest::Response> {
        let resp = req.send().await.map_err(|e| self.wrap(e))?;
        let status = resp.status();
        if status.is_success() {
            return Ok(resp);
        }
        let body: String = resp.text().await.unwrap_or_default().chars().take(300).collect();
        if self.provider.kind == Kind::Ollama && body.to_lowercase().contains("not found") {
            bail!("Model '{}' is not installed. Run: ollama pull {}", self.model, self.model);
        }
        bail!("{} error: {status} {body}", self.provider.label)
    }

    async fn post(&self, path: &str, body: &Value) -> Result<Value> {
        let req = self.request(reqwest::Method::POST, path)?.json(body);
        let resp = self.checked(req).await?;
        resp.json().await.map_err(|e| self.wrap(e))
    }
}

pub struct HttpChat {
    http: Http,
    num_ctx: u64,
    temperature: f64,
    slots: Semaphore,
}

impl HttpChat {
    pub fn new(cfg: &Value) -> Result<Self> {
        Ok(HttpChat {
            http: Http::new(cfg, false)?,
            num_ctx: cfg["num_ctx"].as_u64().unwrap_or(8192),
            temperature: cfg["temperature"].as_f64().unwrap_or(0.1),
            slots: Semaphore::new(cfg["concurrency"].as_u64().unwrap_or(1).max(1) as usize),
        })
    }

    fn ollama_body(&self, system: &str, messages: &[Message], max_tokens: u32, stream: bool) -> Value {
        let mut all = vec![json!({"role": "system", "content": system})];
        all.extend(messages.iter().map(|m| json!(m)));
        let mut body = json!({
            "model": self.http.model, "messages": all, "stream": stream, "keep_alive": "30m",
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx, "num_predict": max_tokens},
        });
        // Thinking models are much faster with thinking off.
        let name = self.http.model.to_lowercase();
        if ["qwen3", "deepseek-r1", "magistral", "gpt-oss", "phi4-reasoning"].iter().any(|t| name.contains(t)) {
            body["think"] = json!(false);
        }
        body
    }

    fn openai_body(&self, system: &str, messages: &[Message], max_tokens: u32) -> Value {
        let mut all = vec![json!({"role": "system", "content": system})];
        all.extend(messages.iter().map(|m| json!(m)));
        json!({"model": self.http.model, "messages": all, "max_tokens": max_tokens})
    }
}

/// Text carried by one line of a streamed reply.
fn stream_delta(kind: Kind, line: &str) -> Result<String> {
    if kind == Kind::Ollama {
        let v: Value = serde_json::from_str(line)?;
        if let Some(e) = v["error"].as_str() {
            bail!("Ollama error: {e}");
        }
        return Ok(text_at(&v, "/message/content").to_string());
    }
    let Some(data) = line.strip_prefix("data:").map(str::trim) else { return Ok(String::new()) };
    if data == "[DONE]" {
        return Ok(String::new());
    }
    let v: Value = serde_json::from_str(data)?;
    if let Some(e) = v.pointer("/error/message").and_then(Value::as_str) {
        bail!("Provider error: {e}");
    }
    if kind == Kind::Anthropic {
        if text_at(&v, "/delta/stop_reason") == "refusal" {
            bail!("Claude declined this request.");
        }
        return Ok(text_at(&v, "/delta/text").to_string());
    }
    Ok(text_at(&v, "/choices/0/delta/content").to_string())
}

#[async_trait]
impl Chat for HttpChat {
    fn label(&self) -> String {
        self.http.label()
    }

    fn model(&self) -> String {
        self.http.model.clone()
    }

    async fn complete(&self, system: &str, prompt: &str, schema: Option<&Value>, max_tokens: u32) -> Result<String> {
        let _slot = self.slots.acquire().await?;
        let user = [Message { role: "user", content: prompt.to_string() }];
        let out = match self.http.provider.kind {
            Kind::Ollama => {
                let mut body = self.ollama_body(system, &user, max_tokens, false);
                if let Some(s) = schema {
                    body["format"] = s.clone();
                }
                text_at(&self.http.post("/api/chat", &body).await?, "/message/content").to_string()
            }
            Kind::OpenAi => {
                let mut body = self.openai_body(system, &user, max_tokens);
                body["temperature"] = json!(self.temperature);
                if schema.is_some() && self.http.provider.json_mode {
                    body["response_format"] = json!({"type": "json_object"});
                }
                let resp = match self.http.post("/chat/completions", &body).await {
                    // Some models reject response_format or temperature.
                    Err(e) if e.to_string().contains("response_format") || e.to_string().contains("temperature") => {
                        let obj = body.as_object_mut().unwrap();
                        obj.remove("response_format");
                        obj.remove("temperature");
                        self.http.post("/chat/completions", &body).await?
                    }
                    other => other?,
                };
                text_at(&resp, "/choices/0/message/content").to_string()
            }
            Kind::Anthropic => {
                let extra = if schema.is_some() { "\nReply with a single JSON object and nothing else." } else { "" };
                let body = json!({"model": self.http.model, "max_tokens": max_tokens.max(1024),
                                  "system": format!("{system}{extra}"), "messages": user});
                let resp = self.http.post("/v1/messages", &body).await?;
                if resp["stop_reason"] == "refusal" {
                    bail!("Claude declined this request.");
                }
                resp["content"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter(|b| b["type"] == "text")
                    .filter_map(|b| b["text"].as_str())
                    .collect()
            }
        };
        Ok(out.trim().to_string())
    }

    async fn stream(&self, system: &str, messages: &[Message], max_tokens: u32, on_delta: OnDelta<'_>) -> Result<()> {
        let _slot = self.slots.acquire().await?;
        let kind = self.http.provider.kind;
        let (path, body) = match kind {
            Kind::Ollama => ("/api/chat", self.ollama_body(system, messages, max_tokens, true)),
            Kind::OpenAi => {
                let mut b = self.openai_body(system, messages, max_tokens);
                b["stream"] = json!(true);
                ("/chat/completions", b)
            }
            Kind::Anthropic => (
                "/v1/messages",
                json!({"model": self.http.model, "max_tokens": max_tokens.max(1024), "system": system,
                       "messages": messages, "stream": true}),
            ),
        };
        let req = self.http.request(reqwest::Method::POST, path)?.json(&body);
        let mut resp = self.http.checked(req).await?;
        // Buffer bytes, not text: a chunk can end inside a UTF-8 character.
        let mut buf: Vec<u8> = Vec::new();
        while let Some(chunk) = resp.chunk().await.map_err(|e| self.http.wrap(e))? {
            buf.extend_from_slice(&chunk);
            while let Some(end) = buf.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = buf.drain(..=end).collect();
                let line = String::from_utf8_lossy(&line);
                if !line.trim().is_empty() {
                    let delta = stream_delta(kind, line.trim())?;
                    if !delta.is_empty() {
                        on_delta(&delta);
                    }
                }
            }
        }
        Ok(())
    }

    async fn warmup(&self) {
        if self.http.provider.kind == Kind::Ollama {
            let body = json!({"model": self.http.model, "prompt": "", "keep_alive": "30m"});
            let _ = self.http.post("/api/generate", &body).await;
        }
    }
}

pub struct HttpEmbed {
    http: Http,
    batch: usize,
}

impl HttpEmbed {
    pub fn new(cfg: &Value) -> Result<Self> {
        Ok(HttpEmbed { http: Http::new(cfg, true)?, batch: cfg["batch_size"].as_u64().unwrap_or(32).max(1) as usize })
    }
}

fn normalize(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
    v
}

#[async_trait]
impl Embed for HttpEmbed {
    fn label(&self) -> String {
        self.http.label()
    }

    async fn embed(&self, texts: &[String], query: bool) -> Result<Vec<Vec<f32>>> {
        // nomic-embed-text is trained with task prefixes; using them improves retrieval.
        let prefix = match (self.http.model.to_lowercase().contains("nomic"), query) {
            (false, _) => "",
            (true, true) => "search_query: ",
            (true, false) => "search_document: ",
        };
        let items: Vec<String> =
            texts.iter().map(|t| format!("{prefix}{}", t.chars().take(6000).collect::<String>())).collect();
        let ollama = self.http.provider.kind == Kind::Ollama;
        let mut out = Vec::with_capacity(items.len());
        for chunk in items.chunks(self.batch) {
            let mut body = json!({"model": self.http.model, "input": chunk});
            let rows: Vec<Vec<f32>> = if ollama {
                body["keep_alive"] = json!("30m");
                let resp = self.http.post("/api/embed", &body).await?;
                serde_json::from_value(resp["embeddings"].clone())?
            } else {
                let resp = self.http.post("/embeddings", &body).await?;
                let data = resp["data"].as_array().cloned().unwrap_or_default();
                data.iter().map(|d| serde_json::from_value(d["embedding"].clone())).collect::<Result<_, _>>()?
            };
            if rows.len() != chunk.len() {
                bail!("Embedding model {} returned an unexpected reply.", self.label());
            }
            out.extend(rows.into_iter().map(normalize));
        }
        Ok(out)
    }
}

pub async fn list_models(provider_id: &str, base_url: &str) -> Result<Vec<String>> {
    let p = provider(provider_id)?;
    let url = if base_url.is_empty() { p.base_url } else { base_url };
    if url.is_empty() || (p.kind == Kind::Anthropic && api_key(p).is_none()) {
        return Ok(vec![]);
    }
    let http = Http {
        provider: p,
        model: String::new(),
        base_url: url.trim_end_matches('/').to_string(),
        client: reqwest::Client::builder().timeout(Duration::from_secs(15)).build()?,
    };
    let (path, list, field) = match p.kind {
        Kind::Ollama => ("/api/tags", "models", "name"),
        Kind::OpenAi => ("/models", "data", "id"),
        Kind::Anthropic => ("/v1/models", "data", "id"),
    };
    // Listing works without a key on some local/custom servers, so don't require one here.
    let mut req = http.client.get(format!("{}{path}", http.base_url));
    match (p.kind, api_key(p)) {
        (Kind::Anthropic, Some(k)) => req = req.header("x-api-key", k).header("anthropic-version", "2023-06-01"),
        (_, Some(k)) => req = req.bearer_auth(k),
        _ => {}
    }
    let v: Value = http.checked(req).await?.json().await?;
    let mut names: Vec<String> =
        v[list].as_array().into_iter().flatten().filter_map(|m| m[field].as_str().map(str::to_string)).collect();
    if p.kind != Kind::Anthropic {
        names.sort();
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_is_recovered_from_prose_and_fences() {
        assert_eq!(parse_json("```json\n{\"a\":1}\n```").unwrap()["a"], 1);
        assert_eq!(parse_json("Sure! {\"a\": [1, 2,], \"b\": \"}\",} done").unwrap()["b"], "}");
        assert!(parse_json("no json here").is_none());
    }

    #[test]
    fn stream_lines_from_each_provider() {
        assert_eq!(stream_delta(Kind::Ollama, r#"{"message":{"content":"hi"}}"#).unwrap(), "hi");
        assert_eq!(stream_delta(Kind::OpenAi, r#"data: {"choices":[{"delta":{"content":"yo"}}]}"#).unwrap(), "yo");
        assert_eq!(stream_delta(Kind::OpenAi, "data: [DONE]").unwrap(), "");
        let a = r#"data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"ok"}}"#;
        assert_eq!(stream_delta(Kind::Anthropic, a).unwrap(), "ok");
        assert_eq!(stream_delta(Kind::Anthropic, "event: message_stop").unwrap(), "");
        assert!(stream_delta(Kind::Anthropic, r#"data: {"delta":{"stop_reason":"refusal"}}"#).is_err());
    }
}
