//! Model registry: a curated set of small, open, ungated GGUF models that
//! work out of the box, merged with user-defined `[[models.custom]]` entries
//! from the config file.

use crate::config::Config;
use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct ModelEntry {
    pub id: String,
    pub repo: String,
    pub file: String,
    pub tokenizer_repo: String,
    pub template: String,
    pub description: String,
    /// Approximate download size, purely informational.
    pub approx_size: String,
}

fn builtin() -> Vec<ModelEntry> {
    let m = |id: &str,
             repo: &str,
             file: &str,
             tok: &str,
             template: &str,
             desc: &str,
             size: &str| ModelEntry {
        id: id.into(),
        repo: repo.into(),
        file: file.into(),
        tokenizer_repo: tok.into(),
        template: template.into(),
        description: desc.into(),
        approx_size: size.into(),
    };
    vec![
        m(
            "qwen2.5-0.5b-instruct",
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            "qwen2.5-0.5b-instruct-q4_k_m.gguf",
            "Qwen/Qwen2.5-0.5B-Instruct",
            "chatml",
            "Tiny but capable chat model. Great for testing the full pipeline quickly.",
            "0.4 GB",
        ),
        m(
            "qwen2.5-1.5b-instruct",
            "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            "Qwen/Qwen2.5-1.5B-Instruct",
            "chatml",
            "Strong small model for chat, summarization and light coding.",
            "1.0 GB",
        ),
        m(
            "smollm2-1.7b-instruct",
            "HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF",
            "smollm2-1.7b-instruct-q4_k_m.gguf",
            "HuggingFaceTB/SmolLM2-1.7B-Instruct",
            "chatml",
            "HuggingFace's compact instruct model, entirely open training stack.",
            "1.1 GB",
        ),
        m(
            "tinyllama-1.1b-chat",
            "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
            "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "zephyr",
            "The classic tiny chat model. Very fast on any CPU.",
            "0.7 GB",
        ),
        m(
            "llama-3.2-1b-instruct",
            "bartowski/Llama-3.2-1B-Instruct-GGUF",
            "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            "unsloth/Llama-3.2-1B-Instruct",
            "llama3",
            "Meta's Llama 3.2 1B instruct, quantized by bartowski.",
            "0.8 GB",
        ),
        m(
            "llama-3.2-3b-instruct",
            "bartowski/Llama-3.2-3B-Instruct-GGUF",
            "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            "unsloth/Llama-3.2-3B-Instruct",
            "llama3",
            "Llama 3.2 3B — a good quality/speed balance on modern CPUs.",
            "2.0 GB",
        ),
        m(
            "mistral-7b-instruct-v0.2",
            "TheBloke/Mistral-7B-Instruct-v0.2-GGUF",
            "mistral-7b-instruct-v0.2.Q4_K_M.gguf",
            "mistralai/Mistral-7B-Instruct-v0.2",
            "mistral",
            "Mistral 7B instruct — needs ~6 GB RAM but noticeably smarter.",
            "4.4 GB",
        ),
    ]
}

/// Built-ins merged with config `[[models.custom]]`; custom entries with a
/// clashing id override the built-in one.
pub fn all(cfg: &Config) -> Vec<ModelEntry> {
    let mut out = builtin();
    for c in &cfg.models.custom {
        let entry = ModelEntry {
            id: c.id.clone(),
            repo: c.repo.clone(),
            file: c.file.clone(),
            tokenizer_repo: c.tokenizer_repo.clone(),
            template: c.template.clone(),
            description: if c.description.is_empty() {
                format!("Custom model from {}", c.repo)
            } else {
                c.description.clone()
            },
            approx_size: "?".into(),
        };
        if let Some(slot) = out.iter_mut().find(|e| e.id == entry.id) {
            *slot = entry;
        } else {
            out.push(entry);
        }
    }
    out
}

pub fn find(cfg: &Config, id: &str) -> Option<ModelEntry> {
    all(cfg).into_iter().find(|e| e.id == id)
}

impl ModelEntry {
    pub fn gguf_path(&self, models_dir: &Path) -> PathBuf {
        models_dir.join(&self.id).join(&self.file)
    }
    pub fn tokenizer_path(&self, models_dir: &Path) -> PathBuf {
        models_dir.join(&self.id).join("tokenizer.json")
    }
    pub fn is_downloaded(&self, models_dir: &Path) -> bool {
        self.gguf_path(models_dir).exists() && self.tokenizer_path(models_dir).exists()
    }
    pub fn local_size(&self, models_dir: &Path) -> u64 {
        std::fs::metadata(self.gguf_path(models_dir))
            .map(|m| m.len())
            .unwrap_or(0)
    }
}

/// An embedding model used to vectorize text for LanceDB-backed context
/// memory. Always a BERT-family safetensors model: `model.safetensors` +
/// `config.json` + `tokenizer.json` in the same HF repo.
#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingModelEntry {
    pub id: String,
    pub repo: String,
    /// Output embedding dimension (the model's hidden size).
    pub dim: usize,
    pub description: String,
}

fn builtin_embedding() -> Vec<EmbeddingModelEntry> {
    vec![EmbeddingModelEntry {
        id: "bge-small-en-v1.5".into(),
        repo: "BAAI/bge-small-en-v1.5".into(),
        dim: 384,
        description: "Small BERT-family sentence embedder used for context memory retrieval.".into(),
    }]
}

/// Built-in embedding models merged with config `[[memory.custom_embedding_models]]`;
/// custom entries with a clashing id override the built-in one.
pub fn all_embedding(cfg: &Config) -> Vec<EmbeddingModelEntry> {
    let mut out = builtin_embedding();
    for c in &cfg.memory.custom_embedding_models {
        let entry = EmbeddingModelEntry {
            id: c.id.clone(),
            repo: c.repo.clone(),
            dim: c.dim,
            description: if c.description.is_empty() {
                format!("Custom embedding model from {}", c.repo)
            } else {
                c.description.clone()
            },
        };
        if let Some(slot) = out.iter_mut().find(|e| e.id == entry.id) {
            *slot = entry;
        } else {
            out.push(entry);
        }
    }
    out
}

pub fn find_embedding(cfg: &Config, id: &str) -> Option<EmbeddingModelEntry> {
    all_embedding(cfg).into_iter().find(|e| e.id == id)
}

impl EmbeddingModelEntry {
    fn dir(&self, models_dir: &Path) -> PathBuf {
        models_dir.join("embeddings").join(&self.id)
    }
    pub fn weights_path(&self, models_dir: &Path) -> PathBuf {
        self.dir(models_dir).join("model.safetensors")
    }
    pub fn config_path(&self, models_dir: &Path) -> PathBuf {
        self.dir(models_dir).join("config.json")
    }
    pub fn tokenizer_path(&self, models_dir: &Path) -> PathBuf {
        self.dir(models_dir).join("tokenizer.json")
    }
    pub fn is_downloaded(&self, models_dir: &Path) -> bool {
        self.weights_path(models_dir).exists()
            && self.config_path(models_dir).exists()
            && self.tokenizer_path(models_dir).exists()
    }
    pub fn local_size(&self, models_dir: &Path) -> u64 {
        std::fs::metadata(self.weights_path(models_dir))
            .map(|m| m.len())
            .unwrap_or(0)
    }
}

pub fn human_size(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = bytes as f64;
    let mut i = 0;
    while v >= 1024.0 && i < UNITS.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{bytes} B")
    } else {
        format!("{v:.1} {}", UNITS[i])
    }
}
