//! High-level operations shared by the web API, the GUI and the CLI.

use crate::download::{self, Progress};
use crate::engine::{Event, GenJob, PromptInput};
use crate::engine::model::GenParams;
use crate::memory::{MemoryHit, MemoryStats};
use crate::registry;
use crate::state::SharedState;
use anyhow::Result;
use tokio::sync::mpsc;

/// Kick off a background pull of `id` (weights + tokenizer). Progress is
/// published into `state.downloads`; completion flips `done` (or `error`).
pub fn start_pull(state: SharedState, id: &str) -> Result<(), String> {
    let cfg = state.config();
    let entry =
        registry::find(&cfg, id).ok_or_else(|| format!("unknown model '{id}'"))?;
    let dir = cfg
        .models_dir()
        .map_err(|e| format!("models dir: {e:#}"))?;

    if entry.is_downloaded(&dir) {
        return Err(format!("model '{id}' is already downloaded"));
    }
    {
        let downloads = state.downloads.lock().unwrap();
        if let Some(p) = downloads.get(id) {
            if !p.done && p.error.is_none() {
                return Err(format!("model '{id}' is already downloading"));
            }
        }
    }

    state.set_progress(Progress {
        model_id: id.to_string(),
        downloaded: 0,
        total: 0,
        done: false,
        error: None,
    });

    let id = id.to_string();
    let st = state.clone();
    state.rt.spawn(async move {
        let progress_state = st.clone();
        let result = download::pull_model(&cfg.download, &entry, &dir, move |p| {
            progress_state.set_progress(p);
        })
        .await;
        match result {
            Ok(()) => {
                tracing::info!("model '{id}' pulled successfully");
                st.set_progress(Progress {
                    model_id: id,
                    downloaded: 1,
                    total: 1,
                    done: true,
                    error: None,
                });
            }
            Err(e) => {
                tracing::error!("pulling '{id}' failed: {e:#}");
                st.set_progress(Progress {
                    model_id: id,
                    downloaded: 0,
                    total: 0,
                    done: true,
                    error: Some(format!("{e:#}")),
                });
            }
        }
    });
    Ok(())
}

/// Load a model into the engine (must already be downloaded).
pub async fn load_model(state: &SharedState, id: &str) -> Result<(), String> {
    let cfg = state.config();
    let entry =
        registry::find(&cfg, id).ok_or_else(|| format!("unknown model '{id}'"))?;
    let dir = cfg
        .models_dir()
        .map_err(|e| format!("models dir: {e:#}"))?;
    if !entry.is_downloaded(&dir) {
        return Err(format!("model '{id}' is not downloaded yet"));
    }
    state
        .engine
        .load(entry, dir, cfg.inference.context_length)
        .await
}

/// Prepare context memory: ensure the LanceDB directory/connection is open,
/// pull the configured embedding model if it isn't on disk yet, and load it
/// into the embedding engine. This is what the GUI's "Setup Context Memory"
/// button (and startup, when `memory.enabled`) calls.
pub async fn setup_memory(state: &SharedState) -> Result<(), String> {
    let cfg = state.config();
    state
        .memory_store()
        .await
        .map_err(|e| format!("opening memory store: {e:#}"))?;

    let entry = registry::find_embedding(&cfg, &cfg.memory.embedding_model)
        .ok_or_else(|| format!("unknown embedding model '{}'", cfg.memory.embedding_model))?;
    let models_dir = cfg.models_dir().map_err(|e| format!("models dir: {e:#}"))?;
    if !entry.is_downloaded(&models_dir) {
        download::pull_embedding_model(&cfg.download, &entry, &models_dir, |_| {})
            .await
            .map_err(|e| format!("pulling embedding model '{}': {e:#}", cfg.memory.embedding_model))?;
    }
    state.memory_engine.load(entry, models_dir).await
}

/// Drop a chat model's entire memory table.
pub async fn clear_model_memory(state: &SharedState, model_id: &str) -> Result<(), String> {
    let store = state
        .memory_store()
        .await
        .map_err(|e| format!("{e:#}"))?;
    store.clear(model_id).await.map_err(|e| format!("{e:#}"))
}

/// Row count for a chat model's memory table (zero if memory hasn't been set
/// up yet or the table doesn't exist).
pub async fn memory_stats(state: &SharedState, model_id: &str) -> MemoryStats {
    match state.memory_store().await {
        Ok(store) => store.stats(model_id).await,
        Err(_) => MemoryStats::default(),
    }
}

/// Submit a chat generation job, augmented with retrieved context memory when
/// `memory.enabled`. Behaves exactly like `state.engine.generate()` from the
/// caller's point of view (same `Event` stream) — memory retrieval/storage
/// happens transparently and degrades to a plain generation on any failure.
pub async fn generate_with_memory(
    state: &SharedState,
    model_id: &str,
    mut input: PromptInput,
    params: GenParams,
    default_system: String,
) -> Result<mpsc::UnboundedReceiver<Event>, String> {
    let cfg = state.config();

    let last_user = match &input {
        PromptInput::Messages(msgs) => {
            msgs.iter().rev().find(|m| m.role == "user").map(|m| m.content.clone())
        }
        PromptInput::Raw(_) => None,
    };

    let mut augmented_default_system = default_system;
    if cfg.memory.enabled {
        if let Some(user_text) = &last_user {
            match search_memory(state, model_id, user_text, &cfg).await {
                Ok(hits) if !hits.is_empty() => {
                    let block = format_memory_block(&hits);
                    if let PromptInput::Messages(msgs) = &mut input {
                        if let Some(sys) = msgs.iter_mut().find(|m| m.role == "system") {
                            sys.content.push_str(&block);
                        } else {
                            augmented_default_system.push_str(&block);
                        }
                    }
                }
                Ok(_) => {}
                Err(e) => tracing::warn!("memory retrieval for '{model_id}' failed: {e:#}"),
            }
        }
    }

    let (out_tx, out_rx) = mpsc::unbounded_channel::<Event>();
    let (inner_tx, mut inner_rx) = mpsc::unbounded_channel::<Event>();
    state.engine.generate(GenJob {
        input,
        params,
        default_system: augmented_default_system,
        events: inner_tx,
    })?;

    let st = state.clone();
    let model_id = model_id.to_string();
    let memory_enabled = cfg.memory.enabled;
    state.rt.spawn(async move {
        let mut assistant_text = String::new();
        while let Some(ev) = inner_rx.recv().await {
            if let Event::Token(t) = &ev {
                assistant_text.push_str(t);
            }
            let terminal = matches!(ev, Event::Done(_) | Event::Error(_));
            let is_done = matches!(ev, Event::Done(_));
            if out_tx.send(ev).is_err() {
                return; // caller dropped the receiver
            }
            if terminal {
                if is_done && memory_enabled {
                    if let Some(user_text) = last_user.clone() {
                        let st2 = st.clone();
                        let model_id2 = model_id.clone();
                        let session_id = st.session_id.clone();
                        st.rt.spawn(async move {
                            if let Err(e) =
                                store_turns(&st2, &model_id2, &session_id, &user_text, &assistant_text).await
                            {
                                tracing::warn!("storing memory for '{model_id2}' failed: {e:#}");
                            }
                        });
                    }
                }
                return;
            }
        }
    });

    Ok(out_rx)
}

async fn search_memory(
    state: &SharedState,
    model_id: &str,
    user_text: &str,
    cfg: &crate::config::Config,
) -> Result<Vec<MemoryHit>> {
    if state.memory_engine.status().loaded_model.is_none() {
        anyhow::bail!("embedding model not loaded — run Setup Context Memory first");
    }
    let vector = state
        .memory_engine
        .embed(user_text)
        .await
        .map_err(|e| anyhow::anyhow!(e))?;
    let store = state.memory_store().await?;
    store.search(model_id, vector, cfg.memory.top_k, cfg.memory.min_score).await
}

async fn store_turns(
    state: &SharedState,
    model_id: &str,
    session_id: &str,
    user_text: &str,
    assistant_text: &str,
) -> Result<()> {
    if assistant_text.trim().is_empty() {
        return Ok(());
    }
    let store = state.memory_store().await?;

    let user_vec = state
        .memory_engine
        .embed(user_text)
        .await
        .map_err(|e| anyhow::anyhow!(e))?;
    store.add_turn(model_id, session_id, "user", user_text, user_vec).await?;

    let assistant_vec = state
        .memory_engine
        .embed(assistant_text)
        .await
        .map_err(|e| anyhow::anyhow!(e))?;
    store.add_turn(model_id, session_id, "assistant", assistant_text, assistant_vec).await?;

    Ok(())
}

fn format_memory_block(hits: &[MemoryHit]) -> String {
    let mut block = String::from("\n\nRelevant memory from past conversations:\n");
    for hit in hits {
        block.push_str(&format!("- ({}) {}\n", hit.role, hit.content));
    }
    block
}
