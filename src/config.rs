//! Configuration for Olympus.
//!
//! Every runtime knob lives in a single TOML file. Resolution order:
//!   1. `--config <path>` CLI flag
//!   2. `./config.toml` (current directory)
//!   3. `~/.olympus/config.toml` (created with defaults on first run)

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub server: ServerConfig,
    pub models: ModelsConfig,
    pub inference: InferenceConfig,
    pub download: DownloadConfig,
    pub memory: MemoryConfig,
    pub ui: UiConfig,
    pub log: LogConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            server: ServerConfig::default(),
            models: ModelsConfig::default(),
            inference: InferenceConfig::default(),
            download: DownloadConfig::default(),
            memory: MemoryConfig::default(),
            ui: UiConfig::default(),
            log: LogConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    /// Interface the API server binds to.
    pub host: String,
    /// Port the API server binds to.
    pub port: u16,
    /// Start the API server automatically on app launch.
    pub autostart: bool,
    /// Optional bearer token. When set, requests must send
    /// `Authorization: Bearer <api_key>`.
    pub api_key: Option<String>,
    /// CORS: list of allowed origins, or ["*"] for any.
    pub cors_allowed_origins: Vec<String>,
    /// If a request names a model that is not loaded, load it on the fly.
    pub auto_load_on_request: bool,
    /// Maximum concurrent generation requests queued before 503.
    pub max_queue: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 1998,
            autostart: false,
            api_key: None,
            cors_allowed_origins: vec!["*".into()],
            auto_load_on_request: true,
            max_queue: 32,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelsConfig {
    /// Directory where GGUF files and tokenizers are stored.
    /// Supports `~` expansion.
    pub dir: String,
    /// Model (registry `id`) to load on startup. Empty = none.
    pub default_model: String,
    /// Extra user-defined models, merged with the built-in registry.
    #[serde(rename = "custom")]
    pub custom: Vec<CustomModel>,
}

impl Default for ModelsConfig {
    fn default() -> Self {
        Self {
            dir: "~/.olympus/models".into(),
            default_model: String::new(),
            custom: Vec::new(),
        }
    }
}

/// A user-supplied model entry (any GGUF on the Hugging Face Hub).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustomModel {
    /// Unique id used in API calls and the UI, e.g. "my-llama".
    pub id: String,
    /// Hugging Face repo containing the GGUF file, e.g. "TheBloke/…-GGUF".
    pub repo: String,
    /// GGUF filename inside the repo.
    pub file: String,
    /// Repo to fetch `tokenizer.json` from (often the original model repo).
    pub tokenizer_repo: String,
    /// Chat template: chatml | llama2 | llama3 | mistral | gemma | zephyr | plain
    #[serde(default = "default_template")]
    pub template: String,
    /// Optional human-readable description shown in the UI.
    #[serde(default)]
    pub description: String,
}

fn default_template() -> String {
    "chatml".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct InferenceConfig {
    /// Context window in tokens. 0 = use the model's native maximum.
    pub context_length: usize,
    /// Default sampling temperature (0 = greedy).
    pub temperature: f64,
    /// Default nucleus sampling threshold (1.0 disables).
    pub top_p: f64,
    /// Default max tokens generated per request.
    pub max_tokens: usize,
    /// Penalty applied to recently generated tokens (1.0 disables).
    pub repeat_penalty: f32,
    /// How many trailing tokens the repeat penalty looks at.
    pub repeat_last_n: usize,
    /// RNG seed. 0 = random per request.
    pub seed: u64,
    /// CPU threads for inference. 0 = all cores.
    pub threads: usize,
    /// Default system prompt when a chat request has none.
    pub system_prompt: String,
    /// Extra stop strings applied to every request.
    pub stop: Vec<String>,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            context_length: 0,
            temperature: 0.7,
            top_p: 0.95,
            max_tokens: 512,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            seed: 0,
            threads: 0,
            system_prompt: "You are a helpful assistant.".into(),
            stop: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DownloadConfig {
    /// Base URL of the Hugging Face Hub (change for mirrors).
    pub hf_endpoint: String,
    /// Optional HF token for gated/private repos.
    pub hf_token: Option<String>,
    /// Resume partial downloads via HTTP Range requests.
    pub resume: bool,
    /// Per-request timeout in seconds for download connections.
    pub timeout_secs: u64,
}

impl Default for DownloadConfig {
    fn default() -> Self {
        Self {
            hf_endpoint: "https://huggingface.co".into(),
            hf_token: None,
            resume: true,
            timeout_secs: 30,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MemoryConfig {
    /// Enable LanceDB-backed long-term memory. When on, each chat model gets
    /// its own table of embedded past turns, retrieved by similarity and
    /// injected into future prompts.
    pub enabled: bool,
    /// Directory the embedded LanceDB database lives in. Supports `~` expansion.
    pub dir: String,
    /// Registry id of the embedding model used to vectorize turns.
    pub embedding_model: String,
    /// How many relevant past turns to retrieve per request.
    pub top_k: usize,
    /// Minimum similarity score (0.0-1.0-ish, metric-dependent) for a
    /// retrieved memory to be included. 0 = no cutoff.
    pub min_score: f32,
    /// Extra user-defined embedding models, merged with the built-in registry.
    #[serde(rename = "custom_embedding_models")]
    pub custom_embedding_models: Vec<CustomEmbeddingModel>,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            dir: "~/.olympus/lancedb".into(),
            embedding_model: "bge-small-en-v1.5".into(),
            top_k: 5,
            min_score: 0.0,
            custom_embedding_models: Vec::new(),
        }
    }
}

/// A user-supplied embedding model entry (any BERT-family safetensors model
/// on the Hugging Face Hub).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustomEmbeddingModel {
    /// Unique id used in the config and the UI, e.g. "my-embedder".
    pub id: String,
    /// Hugging Face repo containing model.safetensors + config.json + tokenizer.json.
    pub repo: String,
    /// Output embedding dimension (must match the model's hidden size).
    pub dim: usize,
    /// Optional human-readable description shown in the UI.
    #[serde(default)]
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UiConfig {
    /// Window width/height in logical pixels.
    pub width: u32,
    pub height: u32,
    /// Accent color as #rrggbb hex.
    pub accent: String,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            width: 1120,
            height: 720,
            accent: "#7c6cf4".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LogConfig {
    /// tracing filter, e.g. "info", "olympus=debug,tower_http=warn".
    pub level: String,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self { level: "info".into() }
    }
}

impl Config {
    /// Resolve which config file to use and load it, creating a default
    /// file on first run.
    pub fn load(cli_path: Option<&Path>) -> Result<(Self, PathBuf)> {
        let path = match cli_path {
            Some(p) => p.to_path_buf(),
            None => {
                let cwd = PathBuf::from("config.toml");
                if cwd.exists() {
                    cwd
                } else {
                    let dir = app_dir()?;
                    std::fs::create_dir_all(&dir)?;
                    dir.join("config.toml")
                }
            }
        };

        if !path.exists() {
            let cfg = Config::default();
            cfg.save(&path)?;
            tracing::info!("created default config at {}", path.display());
            return Ok((cfg, path));
        }

        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading config {}", path.display()))?;
        let cfg: Config = toml::from_str(&text)
            .with_context(|| format!("parsing config {}", path.display()))?;
        Ok((cfg, path))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = toml::to_string_pretty(self)?;
        std::fs::write(path, header_comment() + &text)?;
        Ok(())
    }

    /// Models directory with `~` expanded, created if missing.
    pub fn models_dir(&self) -> Result<PathBuf> {
        let dir = expand_tilde(&self.models.dir);
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    /// LanceDB memory directory with `~` expanded, created if missing.
    pub fn memory_dir(&self) -> Result<PathBuf> {
        let dir = expand_tilde(&self.memory.dir);
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }
}

fn header_comment() -> String {
    "# Olympus configuration file.\n\
     # Every setting the app uses lives here; edit and restart (or press\n\
     # 'Reload config' in the UI / send SIGHUP) to apply.\n\n"
        .to_string()
}

pub fn app_dir() -> Result<PathBuf> {
    let home = dirs::home_dir().context("cannot determine home directory")?;
    Ok(home.join(".olympus"))
}

pub fn expand_tilde(p: &str) -> PathBuf {
    if let Some(rest) = p.strip_prefix("~/") {
        if let Some(home) = dirs::home_dir() {
            return home.join(rest);
        }
    }
    PathBuf::from(p)
}
