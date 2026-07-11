//! Embedding engine: a dedicated worker thread that owns a small BERT-family
//! sentence embedding model, mirroring the chat `engine` module's
//! single-owner-thread pattern so weights are loaded once and shared safely
//! between the memory-augmentation code path and the GUI.

use crate::registry::EmbeddingModelEntry;
use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config as BertConfig, DTYPE};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use tokenizers::{PaddingParams, Tokenizer};
use tokio::sync::oneshot;

struct LoadedEmbedder {
    model: BertModel,
    tokenizer: Tokenizer,
    device: Device,
    dim: usize,
}

impl LoadedEmbedder {
    fn load(entry: &EmbeddingModelEntry, models_dir: &std::path::Path) -> Result<Self> {
        let device = Device::Cpu;
        let config_text = std::fs::read_to_string(entry.config_path(models_dir))
            .with_context(|| format!("reading config.json for '{}'", entry.id))?;
        let config: BertConfig = serde_json::from_str(&config_text)
            .with_context(|| format!("parsing config.json for '{}'", entry.id))?;

        let mut tokenizer = Tokenizer::from_file(entry.tokenizer_path(models_dir))
            .map_err(|e| anyhow::anyhow!("loading tokenizer for '{}': {e}", entry.id))?;
        // Single-sequence embedding calls: disable padding, let the model see
        // exactly the tokens produced (no batching across requests).
        tokenizer.with_padding(None::<PaddingParams>);

        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(
                &[entry.weights_path(models_dir)],
                DTYPE,
                &device,
            )
        }
        .with_context(|| format!("loading weights for '{}'", entry.id))?;
        let model = BertModel::load(vb, &config)
            .with_context(|| format!("building BERT model for '{}'", entry.id))?;

        Ok(Self {
            model,
            tokenizer,
            device,
            dim: config.hidden_size,
        })
    }

    /// Mean-pool the last hidden state over real tokens, then L2-normalize —
    /// the standard sentence-embedding recipe for BERT-family encoders.
    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("tokenizing: {e}"))?;
        let ids = encoding.get_ids();
        if ids.is_empty() {
            anyhow::bail!("text is empty after tokenization");
        }

        let input_ids = Tensor::new(ids, &self.device)?.unsqueeze(0)?;
        let token_type_ids = input_ids.zeros_like()?;
        let hidden = self
            .model
            .forward(&input_ids, &token_type_ids, None)?; // [1, seq_len, hidden]

        let (_batch, seq_len, _hidden) = hidden.dims3()?;
        let pooled = (hidden.sum(1)? / seq_len as f64)?; // mean over tokens -> [1, hidden]
        let norm = pooled.sqr()?.sum_keepdim(1)?.sqrt()?;
        let normalized = pooled.broadcast_div(&norm)?;
        Ok(normalized.squeeze(0)?.to_dtype(DType::F32)?.to_vec1()?)
    }
}

enum Command {
    Load {
        entry: EmbeddingModelEntry,
        models_dir: PathBuf,
        resp: oneshot::Sender<Result<(), String>>,
    },
    Unload {
        resp: oneshot::Sender<()>,
    },
    Embed {
        text: String,
        resp: oneshot::Sender<Result<Vec<f32>, String>>,
    },
}

#[derive(Debug, Clone, Default)]
pub struct EmbedStatus {
    pub loaded_model: Option<String>,
    pub dim: Option<usize>,
}

#[derive(Clone)]
pub struct EmbedEngineHandle {
    tx: std::sync::mpsc::Sender<Command>,
    status: Arc<RwLock<EmbedStatus>>,
}

impl EmbedEngineHandle {
    pub fn status(&self) -> EmbedStatus {
        self.status.read().unwrap().clone()
    }

    pub async fn load(&self, entry: EmbeddingModelEntry, models_dir: PathBuf) -> Result<(), String> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(Command::Load { entry, models_dir, resp: tx })
            .map_err(|_| "embedding engine thread is gone".to_string())?;
        rx.await.map_err(|_| "embedding engine thread is gone".to_string())?
    }

    pub async fn unload(&self) {
        let (tx, rx) = oneshot::channel();
        if self.tx.send(Command::Unload { resp: tx }).is_ok() {
            let _ = rx.await;
        }
    }

    pub async fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(Command::Embed { text: text.to_string(), resp: tx })
            .map_err(|_| "embedding engine thread is gone".to_string())?;
        rx.await.map_err(|_| "embedding engine thread is gone".to_string())?
    }
}

/// Spawn the embedding engine worker thread. Runs alongside (not instead of)
/// the chat engine spawned by `crate::engine::spawn` — both models can be
/// resident in memory at once.
pub fn spawn() -> EmbedEngineHandle {
    let (tx, rx) = std::sync::mpsc::channel::<Command>();
    let status = Arc::new(RwLock::new(EmbedStatus::default()));

    let status_w = status.clone();
    std::thread::Builder::new()
        .name("olympus-embed-engine".into())
        .spawn(move || worker(rx, status_w))
        .expect("failed to spawn embedding engine thread");

    EmbedEngineHandle { tx, status }
}

fn worker(rx: std::sync::mpsc::Receiver<Command>, status: Arc<RwLock<EmbedStatus>>) {
    let mut current: Option<LoadedEmbedder> = None;

    while let Ok(cmd) = rx.recv() {
        match cmd {
            Command::Load { entry, models_dir, resp } => {
                current = None;
                status.write().unwrap().loaded_model = None;
                match LoadedEmbedder::load(&entry, &models_dir) {
                    Ok(m) => {
                        let mut s = status.write().unwrap();
                        s.loaded_model = Some(entry.id.clone());
                        s.dim = Some(m.dim);
                        drop(s);
                        current = Some(m);
                        let _ = resp.send(Ok(()));
                    }
                    Err(e) => {
                        let _ = resp.send(Err(format!("{e:#}")));
                    }
                }
            }
            Command::Unload { resp } => {
                current = None;
                *status.write().unwrap() = EmbedStatus::default();
                let _ = resp.send(());
            }
            Command::Embed { text, resp } => {
                let result = match current.as_ref() {
                    Some(m) => m.embed(&text).map_err(|e| format!("{e:#}")),
                    None => Err("no embedding model is loaded".to_string()),
                };
                let _ = resp.send(result);
            }
        }
    }
}
