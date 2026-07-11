//! Slint GUI glue. The UI runs on the main thread; everything slow happens
//! on the tokio runtime or the engine thread, and results are marshalled
//! back with `Weak::upgrade_in_event_loop`.

use crate::engine::template::Message;
use crate::engine::{Event, PromptInput};
use crate::registry::{self, human_size};
use crate::state::SharedState;
use crate::{actions, server};
use crate::{AppWindow, ChatMsgUi, MemoryRow, ModelRow, Theme};
use anyhow::Result;
use slint::{ComponentHandle, Model, ModelRc, VecModel};
use std::cell::RefCell;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub fn run(state: SharedState) -> Result<()> {
    let ui = AppWindow::new()?;

    apply_config_to_ui(&ui, &state);
    refresh_models(&ui, &state);
    refresh_runtime_status(&ui, &state);
    refresh_memory(&ui, &state);

    let chat_history: Arc<Mutex<Vec<Message>>> = Arc::new(Mutex::new(Vec::new()));
    let cancel_flag: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));

    // ── Models page ────────────────────────────────────────────────
    {
        let (st, weak) = (state.clone(), ui.as_weak());
        ui.on_refresh(move || {
            if let Some(ui) = weak.upgrade() {
                refresh_models(&ui, &st);
            }
        });
    }
    {
        let (st, weak) = (state.clone(), ui.as_weak());
        ui.on_pull_model(move |idx| {
            let Some(ui) = weak.upgrade() else { return };
            let Some(row) = ui.get_models().row_data(idx as usize) else { return };
            match actions::start_pull(st.clone(), row.id.as_str()) {
                Ok(()) => ui.set_status_text(format!("Pulling {}…", row.id).into()),
                Err(e) => ui.set_status_text(e.into()),
            }
            refresh_models(&ui, &st);
        });
    }
    {
        let (st, weak) = (state.clone(), ui.as_weak());
        ui.on_load_model(move |idx| {
            let Some(ui) = weak.upgrade() else { return };
            let Some(row) = ui.get_models().row_data(idx as usize) else { return };
            let id = row.id.to_string();
            ui.set_status_text(format!("Loading {id} (this can take a moment)…").into());
            let st2 = st.clone();
            let weak2 = weak.clone();
            st.rt.spawn(async move {
                let result = actions::load_model(&st2, &id).await;
                let _ = weak2.upgrade_in_event_loop(move |ui| {
                    match result {
                        Ok(()) => ui.set_status_text(format!("{id} loaded.").into()),
                        Err(e) => ui.set_status_text(format!("Load failed: {e}").into()),
                    }
                });
            });
        });
    }
    {
        let (st, weak) = (state.clone(), ui.as_weak());
        ui.on_unload_model(move || {
            let st2 = st.clone();
            let weak2 = weak.clone();
            st.rt.spawn(async move {
                st2.engine.unload().await;
                let _ = weak2.upgrade_in_event_loop(|ui| {
                    ui.set_status_text("Model unloaded.".into());
                });
            });
        });
    }
    {
        let (st, weak) = (state.clone(), ui.as_weak());
        ui.on_delete_model(move |idx| {
            let Some(ui) = weak.upgrade() else { return };
            let Some(row) = ui.get_models().row_data(idx as usize) else { return };
            let id = row.id.to_string();
            let st2 = st.clone();
            let weak2 = weak.clone();
            st.rt.spawn(async move {
                if st2.engine.status().loaded_model.as_deref() == Some(id.as_str()) {
                    st2.engine.unload().await;
                }
                let cfg = st2.config();
                let msg = match (registry::find(&cfg, &id), cfg.models_dir()) {
                    (Some(entry), Ok(dir)) => {
                        st2.downloads.lock().unwrap().remove(&id);
                        match crate::download::delete_model(&entry, &dir) {
                            Ok(()) => format!("Deleted {id}."),
                            Err(e) => format!("Delete failed: {e:#}"),
                        }
                    }
                    _ => format!("Unknown model {id}."),
                };
                let st3 = st2.clone();
                let _ = weak2.upgrade_in_event_loop(move |ui| {
                    ui.set_status_text(msg.into());
                    refresh_models(&ui, &st3);
                });
            });
        });
    }

    // ── Server page ────────────────────────────────────────────────
    {
        let (st, weak) = (state.clone(), ui.as_weak());
        ui.on_toggle_server(move || {
            let st2 = st.clone();
            let weak2 = weak.clone();
            st.rt.spawn(async move {
                let msg = if st2.server_running() {
                    server::stop(&st2);
                    "API server stopped.".to_string()
                } else {
                    match server::start(st2.clone()).await {
                        Ok(addr) => format!("API server listening on http://{addr}"),
                        Err(e) => format!("Server failed to start: {e:#}"),
                    }
                };
                let st3 = st2.clone();
                let _ = weak2.upgrade_in_event_loop(move |ui| {
                    ui.set_status_text(msg.into());
                    refresh_runtime_status(&ui, &st3);
                });
            });
        });
    }

    // ── Chat page ──────────────────────────────────────────────────
    {
        let st = state.clone();
        let weak = ui.as_weak();
        let history = chat_history.clone();
        let cancel = cancel_flag.clone();
        ui.on_send_message(move |text| {
            let Some(ui) = weak.upgrade() else { return };
            let text = text.to_string();
            history.lock().unwrap().push(Message { role: "user".into(), content: text.clone() });

            append_chat_row(&ui, "user", &text);
            let user_row_idx = ui.get_chat_messages().row_count() - 1;
            apply_image_ref(&ui, &st, user_row_idx, &text);
            append_chat_row(&ui, "assistant", "");
            let assistant_row_idx = ui.get_chat_messages().row_count() - 1;
            ui.set_generating(true);
            cancel.store(false, Ordering::SeqCst);

            let cfg = st.config();
            let params = crate::engine::params_from(&cfg.inference, None, None, None, vec![], None);
            let model_id = st.engine.status().loaded_model.unwrap_or_default();
            let messages = history.lock().unwrap().clone();
            let default_system = cfg.inference.system_prompt.clone();

            let st2 = st.clone();
            let weak2 = weak.clone();
            let history2 = history.clone();
            let cancel2 = cancel.clone();
            st.rt.spawn(async move {
                let mut rx = match actions::generate_with_memory(
                    &st2,
                    &model_id,
                    PromptInput::Messages(messages),
                    params,
                    default_system,
                )
                .await
                {
                    Ok(rx) => rx,
                    Err(e) => {
                        let _ = weak2.upgrade_in_event_loop(move |ui| {
                            ui.set_generating(false);
                            ui.set_status_text(e.into());
                        });
                        return;
                    }
                };

                let mut assistant_text = String::new();
                while let Some(ev) = rx.recv().await {
                    if cancel2.load(Ordering::SeqCst) {
                        // Dropping rx makes the engine's send fail → cancels.
                        break;
                    }
                    match ev {
                        Event::Token(t) => {
                            assistant_text.push_str(&t);
                            let chunk = t.clone();
                            let _ = weak2.upgrade_in_event_loop(move |ui| {
                                extend_last_chat_row(&ui, &chunk);
                            });
                        }
                        Event::Done(stats) => {
                            let msg = format!(
                                "{} prompt + {} completion tokens · {:.1} tok/s",
                                stats.prompt_tokens,
                                stats.completion_tokens,
                                stats.tokens_per_sec
                            );
                            let final_text = assistant_text.clone();
                            let st4 = st2.clone();
                            let _ = weak2.upgrade_in_event_loop(move |ui| {
                                ui.set_generating(false);
                                ui.set_status_text(msg.into());
                                apply_image_ref(&ui, &st4, assistant_row_idx, &final_text);
                            });
                            break;
                        }
                        Event::Error(e) => {
                            let msg = format!("Error: {e}");
                            let _ = weak2.upgrade_in_event_loop(move |ui| {
                                extend_last_chat_row(&ui, &format!("⚠ {e}"));
                                ui.set_generating(false);
                                ui.set_status_text(msg.into());
                            });
                            break;
                        }
                    }
                }
                history2.lock().unwrap().push(Message {
                    role: "assistant".into(),
                    content: assistant_text,
                });
                let _ = weak2.upgrade_in_event_loop(|ui| ui.set_generating(false));
            });
        });
    }
    {
        let cancel = cancel_flag.clone();
        ui.on_stop_generation(move || {
            cancel.store(true, Ordering::SeqCst);
        });
    }
    {
        let weak = ui.as_weak();
        let history = chat_history.clone();
        ui.on_clear_chat(move || {
            history.lock().unwrap().clear();
            if let Some(ui) = weak.upgrade() {
                ui.set_chat_messages(ModelRc::new(VecModel::<ChatMsgUi>::default()));
            }
        });
    }

    // ── Memory page ────────────────────────────────────────────────
    {
        let (st, weak) = (state.clone(), ui.as_weak());
        ui.on_refresh_memory(move || {
            if let Some(ui) = weak.upgrade() {
                refresh_memory(&ui, &st);
            }
        });
    }
    {
        let (st, weak) = (state.clone(), ui.as_weak());
        ui.on_toggle_memory_enabled(move || {
            let Some(ui) = weak.upgrade() else { return };
            let mut cfg = st.config();
            cfg.memory.enabled = !cfg.memory.enabled;
            if let Err(e) = cfg.save(&st.config_path) {
                ui.set_status_text(format!("Save failed: {e:#}").into());
                return;
            }
            *st.config.write().unwrap() = cfg;
            refresh_memory(&ui, &st);
        });
    }
    {
        let (st, weak) = (state.clone(), ui.as_weak());
        ui.on_setup_memory(move || {
            let Some(ui) = weak.upgrade() else { return };
            ui.set_memory_busy(true);
            ui.set_status_text("Setting up context memory (this can take a moment)…".into());
            let st2 = st.clone();
            let weak2 = weak.clone();
            st.rt.spawn(async move {
                let result = actions::setup_memory(&st2).await;
                let msg = match &result {
                    Ok(()) => "Context memory ready.".to_string(),
                    Err(e) => format!("Setup failed: {e}"),
                };
                let st3 = st2.clone();
                let _ = weak2.upgrade_in_event_loop(move |ui| {
                    ui.set_memory_busy(false);
                    ui.set_status_text(msg.into());
                    refresh_memory(&ui, &st3);
                });
            });
        });
    }
    {
        let (st, weak) = (state.clone(), ui.as_weak());
        ui.on_clear_memory(move |idx| {
            let Some(ui) = weak.upgrade() else { return };
            let Some(row) = ui.get_memory_rows().row_data(idx as usize) else { return };
            let id = row.id.to_string();
            let st2 = st.clone();
            let weak2 = weak.clone();
            st.rt.spawn(async move {
                let result = actions::clear_model_memory(&st2, &id).await;
                let msg = match &result {
                    Ok(()) => format!("Cleared memory for {id}."),
                    Err(e) => format!("Clear failed: {e}"),
                };
                let st3 = st2.clone();
                let _ = weak2.upgrade_in_event_loop(move |ui| {
                    ui.set_status_text(msg.into());
                    refresh_memory(&ui, &st3);
                });
            });
        });
    }

    // ── Settings page ──────────────────────────────────────────────
    {
        let (st, weak) = (state.clone(), ui.as_weak());
        ui.on_save_config(move |text| {
            let Some(ui) = weak.upgrade() else { return };
            match toml::from_str::<crate::config::Config>(&text) {
                Ok(cfg) => {
                    if let Err(e) = cfg.save(&st.config_path) {
                        ui.set_status_text(format!("Save failed: {e:#}").into());
                        return;
                    }
                    *st.config.write().unwrap() = cfg;
                    apply_config_to_ui(&ui, &st);
                    refresh_models(&ui, &st);
                    ui.set_status_text("Config saved and applied. (Server restart needed for host/port changes.)".into());
                }
                Err(e) => ui.set_status_text(format!("Invalid TOML: {e}").into()),
            }
        });
    }
    {
        let (st, weak) = (state.clone(), ui.as_weak());
        ui.on_reload_config(move || {
            let Some(ui) = weak.upgrade() else { return };
            match st.reload_config() {
                Ok(()) => {
                    apply_config_to_ui(&ui, &st);
                    refresh_models(&ui, &st);
                    ui.set_status_text("Config reloaded from disk.".into());
                }
                Err(e) => ui.set_status_text(format!("Reload failed: {e:#}").into()),
            }
        });
    }

    // ── Periodic refresh (download progress, engine/server status) ─
    let timer = slint::Timer::default();
    {
        let st = state.clone();
        let weak = ui.as_weak();
        let fingerprint = Rc::new(RefCell::new(String::new()));
        timer.start(
            slint::TimerMode::Repeated,
            std::time::Duration::from_millis(400),
            move || {
                let Some(ui) = weak.upgrade() else { return };
                refresh_runtime_status(&ui, &st);
                let fp = status_fingerprint(&st);
                if *fingerprint.borrow() != fp {
                    *fingerprint.borrow_mut() = fp;
                    refresh_models(&ui, &st);
                }
            },
        );
    }

    ui.run()?;
    Ok(())
}

fn status_fingerprint(state: &SharedState) -> String {
    let downloads = state.downloads.lock().unwrap();
    let mut fp = String::new();
    for (id, p) in downloads.iter() {
        fp.push_str(&format!("{id}:{}:{}:{};", p.downloaded, p.done, p.error.is_some()));
    }
    fp.push_str(&format!(
        "|{:?}",
        state.engine.status().loaded_model
    ));
    fp
}

fn apply_config_to_ui(ui: &AppWindow, state: &SharedState) {
    let cfg = state.config();
    ui.set_config_path(state.config_path.display().to_string().into());
    ui.set_config_text(
        std::fs::read_to_string(&state.config_path)
            .unwrap_or_else(|_| toml::to_string_pretty(&cfg).unwrap_or_default())
            .into(),
    );
    if let Some(color) = parse_hex_color(&cfg.ui.accent) {
        ui.global::<Theme>().set_accent(color);
    }
}

fn parse_hex_color(hex: &str) -> Option<slint::Color> {
    let h = hex.trim().trim_start_matches('#');
    if h.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&h[0..2], 16).ok()?;
    let g = u8::from_str_radix(&h[2..4], 16).ok()?;
    let b = u8::from_str_radix(&h[4..6], 16).ok()?;
    Some(slint::Color::from_rgb_u8(r, g, b))
}

fn refresh_runtime_status(ui: &AppWindow, state: &SharedState) {
    let status = state.engine.status();
    ui.set_loaded_model(status.loaded_model.unwrap_or_default().into());
    ui.set_server_running(state.server_running());
    let url = state.server_url().unwrap_or_default();
    ui.set_server_url(url.clone().into());

    let base = if url.is_empty() {
        let cfg = state.config();
        format!("http://{}:{}", cfg.server.host, cfg.server.port)
    } else {
        url
    };
    let model = {
        let m = ui.get_loaded_model();
        if m.is_empty() { "qwen2.5-0.5b-instruct".into() } else { m.to_string() }
    };
    ui.set_curl_example(
        format!(
            "curl {base}/v1/chat/completions \\\n  -H 'Content-Type: application/json' \\\n  -d '{{\"model\": \"{model}\", \"messages\": [{{\"role\": \"user\", \"content\": \"Hello!\"}}], \"stream\": true}}'"
        )
        .into(),
    );
}

fn refresh_models(ui: &AppWindow, state: &SharedState) {
    let cfg = state.config();
    let Ok(dir) = cfg.models_dir() else { return };
    let loaded = state.engine.status().loaded_model;

    let rows: Vec<ModelRow> = registry::all(&cfg)
        .iter()
        .map(|m| {
            let downloaded = m.is_downloaded(&dir);
            let is_loaded = loaded.as_deref() == Some(m.id.as_str());
            let progress = state.progress(&m.id);
            let downloading = progress
                .as_ref()
                .map(|p| !p.done && p.error.is_none())
                .unwrap_or(false);
            let status = if let Some(p) = &progress {
                if let Some(e) = &p.error {
                    format!("Download failed: {e}")
                } else if !p.done {
                    if p.total > 0 {
                        format!(
                            "Downloading… {:.0}% ({} / {})",
                            p.fraction() * 100.0,
                            human_size(p.downloaded),
                            human_size(p.total)
                        )
                    } else {
                        "Downloading…".to_string()
                    }
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            ModelRow {
                id: m.id.clone().into(),
                description: format!("{} · {}", m.description, m.repo).into(),
                size: if downloaded {
                    format!("{} on disk", human_size(m.local_size(&dir)))
                } else {
                    format!("~{}", m.approx_size)
                }
                .into(),
                status: status.into(),
                downloaded,
                downloading,
                loaded: is_loaded,
                progress: progress.map(|p| p.fraction()).unwrap_or(0.0),
            }
        })
        .collect();

    ui.set_models(ModelRc::new(VecModel::from(rows)));
}

fn refresh_memory(ui: &AppWindow, state: &SharedState) {
    let cfg = state.config();
    let embed_status = state.memory_engine.status();

    ui.set_memory_enabled(cfg.memory.enabled);
    ui.set_memory_embedding_model(cfg.memory.embedding_model.clone().into());
    ui.set_memory_ready(embed_status.loaded_model.is_some());
    ui.set_memory_info(
        match (&embed_status.loaded_model, embed_status.dim) {
            (Some(id), Some(dim)) => format!("{id} · {dim}-dim vectors · {}", cfg.memory.dir),
            _ => format!(
                "{} · not loaded yet · {}",
                cfg.memory.embedding_model, cfg.memory.dir
            ),
        }
        .into(),
    );

    let st = state.clone();
    let weak = ui.as_weak();
    state.rt.spawn(async move {
        let ids: Vec<String> = registry::all(&cfg).into_iter().map(|m| m.id).collect();
        let mut rows = Vec::with_capacity(ids.len());
        for id in ids {
            let stats = actions::memory_stats(&st, &id).await;
            rows.push(MemoryRow { id: id.into(), rows: stats.rows as i32 });
        }
        let _ = weak.upgrade_in_event_loop(move |ui| {
            ui.set_memory_rows(ModelRc::new(VecModel::from(rows)));
        });
    });
}

fn append_chat_row(ui: &AppWindow, role: &str, text: &str) {
    let model = ui.get_chat_messages();
    let row = ChatMsgUi { role: role.into(), text: text.into(), image: slint::Image::default() };
    if let Some(vm) = model.as_any().downcast_ref::<VecModel<ChatMsgUi>>() {
        vm.push(row);
    } else {
        let mut rows: Vec<ChatMsgUi> = model.iter().collect();
        rows.push(row);
        ui.set_chat_messages(ModelRc::new(VecModel::from(rows)));
    }
    ui.set_chat_rev(ui.get_chat_rev() + 1);
}

/// Set the image of a specific chat row (index into `chat-messages`),
/// ignoring stale indices from a background fetch that outlived a
/// `Clear chat` click.
fn set_chat_row_image(ui: &AppWindow, idx: usize, image: slint::Image) {
    let model = ui.get_chat_messages();
    if idx >= model.row_count() {
        return;
    }
    if let Some(mut row) = model.row_data(idx) {
        row.image = image;
        model.set_row_data(idx, row);
    }
    ui.set_chat_rev(ui.get_chat_rev() + 1);
}

/// Find the first image reference in a chat message: a markdown image
/// (`![alt](src)`) or a bare local path / http(s) URL ending in a common
/// image extension. `src` may be a local file path or a remote URL.
fn find_image_ref(text: &str) -> Option<String> {
    if let Some(bang) = text.find("![") {
        let after_alt = bang + 2;
        if let Some(close_bracket) = text[after_alt..].find(']') {
            let paren_start = after_alt + close_bracket + 1;
            if text[paren_start..].starts_with('(') {
                if let Some(close_paren) = text[paren_start + 1..].find(')') {
                    let src = text[paren_start + 1..paren_start + 1 + close_paren].trim();
                    if !src.is_empty() {
                        return Some(src.to_string());
                    }
                }
            }
        }
    }

    const EXTS: [&str; 6] = [".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"];
    text.split_whitespace()
        .map(|tok| tok.trim_matches(|c: char| ".,;:!?)\"'".contains(c)))
        .find(|tok| {
            let lower = tok.to_ascii_lowercase();
            let path_part = lower.split('?').next().unwrap_or(&lower);
            EXTS.iter().any(|ext| path_part.ends_with(ext))
        })
        .map(|s| s.to_string())
}

/// Load a local-path image reference synchronously (cheap: no network).
fn load_local_image(src: &str) -> Option<slint::Image> {
    if src.starts_with("http://") || src.starts_with("https://") {
        return None;
    }
    let path = crate::config::expand_tilde(src);
    if path.is_file() {
        slint::Image::load_from_path(&path).ok()
    } else {
        None
    }
}

/// Download a remote image to a local cache file (`~/.olympus/cache/images`)
/// and return its path, reusing a previously cached copy if present.
async fn fetch_and_cache_image(url: &str) -> Option<PathBuf> {
    let cache_dir = crate::config::app_dir().ok()?.join("cache").join("images");
    tokio::fs::create_dir_all(&cache_dir).await.ok()?;

    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    url.hash(&mut hasher);
    let ext = url
        .split('?')
        .next()
        .unwrap_or(url)
        .rsplit('.')
        .next()
        .filter(|e| e.len() <= 5 && e.chars().all(|c| c.is_ascii_alphanumeric()))
        .unwrap_or("img");
    let dest = cache_dir.join(format!("{:016x}.{ext}", hasher.finish()));
    if dest.is_file() {
        return Some(dest);
    }

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .ok()?;
    let resp = client.get(url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    // Cap download size to avoid a runaway fetch stalling the UI thread pool.
    const MAX_BYTES: u64 = 25 * 1024 * 1024;
    if resp.content_length().is_some_and(|len| len > MAX_BYTES) {
        return None;
    }
    let bytes = resp.bytes().await.ok()?;
    if bytes.len() as u64 > MAX_BYTES {
        return None;
    }
    tokio::fs::write(&dest, &bytes).await.ok()?;
    Some(dest)
}

/// Scan `text` for an image reference and, if found, resolve it (locally or
/// via a background download) and set it on chat row `row_idx`.
fn apply_image_ref(ui: &AppWindow, state: &SharedState, row_idx: usize, text: &str) {
    let Some(src) = find_image_ref(text) else { return };
    if let Some(image) = load_local_image(&src) {
        set_chat_row_image(ui, row_idx, image);
        return;
    }
    if src.starts_with("http://") || src.starts_with("https://") {
        let weak = ui.as_weak();
        state.rt.spawn(async move {
            let Some(path) = fetch_and_cache_image(&src).await else { return };
            // slint::Image is tied to the UI thread (not Send) — decode it
            // inside upgrade_in_event_loop rather than out here.
            let _ = weak.upgrade_in_event_loop(move |ui| {
                if let Ok(image) = slint::Image::load_from_path(&path) {
                    set_chat_row_image(&ui, row_idx, image);
                }
            });
        });
    }
}

fn extend_last_chat_row(ui: &AppWindow, chunk: &str) {
    let model = ui.get_chat_messages();
    let count = model.row_count();
    if count == 0 {
        return;
    }
    if let Some(mut row) = model.row_data(count - 1) {
        row.text = format!("{}{}", row.text, chunk).into();
        model.set_row_data(count - 1, row);
    }
    ui.set_chat_rev(ui.get_chat_rev() + 1);
}
