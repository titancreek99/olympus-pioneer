//! Model puller: streams GGUF weights + tokenizer.json from the Hugging Face
//! Hub (or a configured mirror) with resume support and progress reporting.

use crate::config::DownloadConfig;
use crate::registry::{EmbeddingModelEntry, ModelEntry};
use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::AsyncWriteExt;

#[derive(Debug, Clone)]
pub struct Progress {
    pub model_id: String,
    pub downloaded: u64,
    pub total: u64,
    pub done: bool,
    pub error: Option<String>,
}

impl Progress {
    pub fn fraction(&self) -> f32 {
        if self.total == 0 {
            0.0
        } else {
            (self.downloaded as f64 / self.total as f64) as f32
        }
    }
}

fn client(cfg: &DownloadConfig) -> Result<reqwest::Client> {
    let mut headers = reqwest::header::HeaderMap::new();
    if let Some(token) = &cfg.hf_token {
        let value = format!("Bearer {token}");
        headers.insert(
            reqwest::header::AUTHORIZATION,
            value.parse().context("invalid hf_token")?,
        );
    }
    Ok(reqwest::Client::builder()
        .default_headers(headers)
        .connect_timeout(Duration::from_secs(cfg.timeout_secs))
        .read_timeout(Duration::from_secs(cfg.timeout_secs))
        .build()?)
}

fn hub_url(cfg: &DownloadConfig, repo: &str, file: &str) -> String {
    format!(
        "{}/{repo}/resolve/main/{file}",
        cfg.hf_endpoint.trim_end_matches('/')
    )
}

/// Pull a model: tokenizer.json first (small), then the GGUF weights.
/// `on_progress` is called with cumulative byte counts for the GGUF file.
pub async fn pull_model(
    cfg: &DownloadConfig,
    entry: &ModelEntry,
    models_dir: &Path,
    on_progress: impl Fn(Progress) + Send + Sync + 'static,
) -> Result<()> {
    let dir = models_dir.join(&entry.id);
    tokio::fs::create_dir_all(&dir).await?;
    let client = client(cfg)?;

    // 1. tokenizer.json
    let tok_path = entry.tokenizer_path(models_dir);
    if !tok_path.exists() {
        let url = hub_url(cfg, &entry.tokenizer_repo, "tokenizer.json");
        tracing::info!("fetching tokenizer from {url}");
        download_file(&client, &url, &tok_path, cfg.resume, |_, _| {}).await
            .with_context(|| {
                format!(
                    "downloading tokenizer.json from {} — for gated repos set \
                     download.hf_token in the config",
                    entry.tokenizer_repo
                )
            })?;
    }

    // 2. GGUF weights
    let gguf_path = entry.gguf_path(models_dir);
    if !gguf_path.exists() {
        let url = hub_url(cfg, &entry.repo, &entry.file);
        tracing::info!("pulling weights from {url}");
        let id = entry.id.clone();
        download_file(&client, &url, &gguf_path, cfg.resume, move |dl, total| {
            on_progress(Progress {
                model_id: id.clone(),
                downloaded: dl,
                total,
                done: false,
                error: None,
            });
        })
        .await
        .with_context(|| format!("downloading {} from {}", entry.file, entry.repo))?;
    }

    Ok(())
}

/// Stream a URL to `dest` atomically (via a .part file), resuming when the
/// server supports Range requests.
async fn download_file(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    resume: bool,
    on_progress: impl Fn(u64, u64),
) -> Result<()> {
    let part: PathBuf = dest.with_extension("part");
    let mut downloaded: u64 = if resume && part.exists() {
        tokio::fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };

    let mut req = client.get(url);
    if downloaded > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={downloaded}-"));
    }
    let resp = req.send().await?;
    let status = resp.status();

    if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        // Server says our .part already covers the file; treat as complete.
        tokio::fs::rename(&part, dest).await?;
        return Ok(());
    }
    if !status.is_success() {
        bail!("HTTP {status} for {url}");
    }

    let resuming = status == reqwest::StatusCode::PARTIAL_CONTENT;
    if !resuming {
        downloaded = 0; // server ignored the Range header, start over
    }
    let total = resp.content_length().map(|l| l + downloaded).unwrap_or(0);

    let mut file = if resuming {
        tokio::fs::OpenOptions::new().append(true).open(&part).await?
    } else {
        tokio::fs::File::create(&part).await?
    };

    let mut stream = resp.bytes_stream();
    let mut last_report = std::time::Instant::now();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        file.write_all(&chunk).await?;
        downloaded += chunk.len() as u64;
        if last_report.elapsed() >= Duration::from_millis(150) {
            on_progress(downloaded, total);
            last_report = std::time::Instant::now();
        }
    }
    file.flush().await?;
    drop(file);
    on_progress(downloaded, total);

    tokio::fs::rename(&part, dest).await?;
    Ok(())
}

/// Delete a model's on-disk files (weights, tokenizer, partials).
pub fn delete_model(entry: &ModelEntry, models_dir: &Path) -> Result<()> {
    let dir = models_dir.join(&entry.id);
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    Ok(())
}

/// Pull an embedding model: config.json, tokenizer.json, then
/// model.safetensors. `on_progress` reports cumulative byte counts for the
/// safetensors file (the other two are small and fetched without progress).
pub async fn pull_embedding_model(
    cfg: &DownloadConfig,
    entry: &EmbeddingModelEntry,
    models_dir: &Path,
    on_progress: impl Fn(Progress) + Send + Sync + 'static,
) -> Result<()> {
    let config_path = entry.config_path(models_dir);
    let dir = config_path
        .parent()
        .context("embedding model path has no parent directory")?
        .to_path_buf();
    tokio::fs::create_dir_all(&dir).await?;
    let client = client(cfg)?;

    for (file, dest) in [
        ("config.json", config_path),
        ("tokenizer.json", entry.tokenizer_path(models_dir)),
    ] {
        if !dest.exists() {
            let url = hub_url(cfg, &entry.repo, file);
            tracing::info!("fetching {file} from {url}");
            download_file(&client, &url, &dest, cfg.resume, |_, _| {})
                .await
                .with_context(|| format!("downloading {file} from {}", entry.repo))?;
        }
    }

    let weights_path = entry.weights_path(models_dir);
    if !weights_path.exists() {
        let url = hub_url(cfg, &entry.repo, "model.safetensors");
        tracing::info!("pulling embedding weights from {url}");
        let id = entry.id.clone();
        download_file(&client, &url, &weights_path, cfg.resume, move |dl, total| {
            on_progress(Progress {
                model_id: id.clone(),
                downloaded: dl,
                total,
                done: false,
                error: None,
            });
        })
        .await
        .with_context(|| format!("downloading model.safetensors from {}", entry.repo))?;
    }

    Ok(())
}

/// Delete an embedding model's on-disk files.
pub fn delete_embedding_model(entry: &EmbeddingModelEntry, models_dir: &Path) -> Result<()> {
    let dir = models_dir.join("embeddings").join(&entry.id);
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    Ok(())
}
