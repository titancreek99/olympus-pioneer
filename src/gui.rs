//! Slint GUI glue. The UI runs on the main thread; everything slow happens
//! on the tokio runtime or the engine thread, and results are marshalled
//! back with `Weak::upgrade_in_event_loop`.

use crate::engine::template::Message;
use crate::engine::{Event, GenJob, PromptInput};
use crate::registry::{self, human_size};
use crate::state::SharedState;
use crate::{actions, server};
use crate::{AppWindow, ChatMsgUi, ModelRow, Theme};
use anyhow::Result;
use slint::{ComponentHandle, Model, ModelRc, VecModel, Weak};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub fn run(state: SharedState) -> Result<()> {
    let ui = AppWindow::new()?;

    apply_config_to_ui(&ui, &state);
    refresh_models(&ui, &state);
    refresh_runtime_status(&ui, &state);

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
            append_chat_row(&ui, "assistant", "");
            ui.set_generating(true);
            cancel.store(false, Ordering::SeqCst);

            let cfg = st.config();
            let params = crate::engine::params_from(&cfg.inference, None, None, None, vec![], None);
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
            let job = GenJob {
                input: PromptInput::Messages(history.lock().unwrap().clone()),
                params,
                default_system: cfg.inference.system_prompt.clone(),
                events: tx,
            };
            if let Err(e) = st.engine.generate(job) {
                ui.set_generating(false);
                ui.set_status_text(e.into());
                return;
            }

            let weak2 = weak.clone();
            let history2 = history.clone();
            let cancel2 = cancel.clone();
            st.rt.spawn(async move {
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
                            let _ = weak2.upgrade_in_event_loop(move |ui| {
                                ui.set_generating(false);
                                ui.set_status_text(msg.into());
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

fn append_chat_row(ui: &AppWindow, role: &str, text: &str) {
    let model = ui.get_chat_messages();
    if let Some(vm) = model.as_any().downcast_ref::<VecModel<ChatMsgUi>>() {
        vm.push(ChatMsgUi { role: role.into(), text: text.into() });
    } else {
        let mut rows: Vec<ChatMsgUi> = model.iter().collect();
        rows.push(ChatMsgUi { role: role.into(), text: text.into() });
        ui.set_chat_messages(ModelRc::new(VecModel::from(rows)));
    }
    ui.set_chat_rev(ui.get_chat_rev() + 1);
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
