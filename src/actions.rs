//! High-level operations shared by the web API, the GUI and the CLI.

use crate::download::{self, Progress};
use crate::registry;
use crate::state::SharedState;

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
