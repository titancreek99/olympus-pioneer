//! Engine: a single worker thread that owns the loaded model and processes
//! load/unload/generate commands from a queue. Both the GUI and the web
//! server talk to it through the same cloneable [`EngineHandle`], so only
//! one copy of the weights ever lives in memory.

pub mod model;
pub mod template;
pub mod token_stream;

use crate::engine::model::{GenParams, GenStats, LoadedModel};
use crate::engine::template::{render, Message, Template};
use crate::registry::ModelEntry;
use anyhow::Result;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use tokio::sync::{mpsc, oneshot};

#[derive(Debug, Clone)]
pub enum PromptInput {
    /// Chat messages, rendered with the model's template.
    Messages(Vec<Message>),
    /// Raw prompt used verbatim (`/v1/completions`).
    Raw(String),
}

#[derive(Debug)]
pub struct GenJob {
    pub input: PromptInput,
    pub params: GenParams,
    /// When no system message is present, this one is injected.
    pub default_system: String,
    pub events: mpsc::UnboundedSender<Event>,
}

#[derive(Debug, Clone)]
pub enum Event {
    Token(String),
    Done(GenStats),
    Error(String),
}

enum Command {
    Load {
        entry: ModelEntry,
        models_dir: PathBuf,
        ctx: usize,
        resp: oneshot::Sender<Result<(), String>>,
    },
    Unload {
        resp: oneshot::Sender<()>,
    },
    Generate(Box<GenJob>),
}

#[derive(Debug, Clone, Default)]
pub struct EngineStatus {
    pub loaded_model: Option<String>,
    pub busy: bool,
    pub last_stats: Option<GenStats>,
}

#[derive(Clone)]
pub struct EngineHandle {
    tx: std::sync::mpsc::Sender<Command>,
    status: Arc<RwLock<EngineStatus>>,
    queued: Arc<AtomicUsize>,
}

impl EngineHandle {
    pub fn status(&self) -> EngineStatus {
        self.status.read().unwrap().clone()
    }

    pub fn queued(&self) -> usize {
        self.queued.load(Ordering::Relaxed)
    }

    pub async fn load(
        &self,
        entry: ModelEntry,
        models_dir: PathBuf,
        ctx: usize,
    ) -> Result<(), String> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(Command::Load { entry, models_dir, ctx, resp: tx })
            .map_err(|_| "engine thread is gone".to_string())?;
        rx.await.map_err(|_| "engine thread is gone".to_string())?
    }

    pub async fn unload(&self) {
        let (tx, rx) = oneshot::channel();
        if self.tx.send(Command::Unload { resp: tx }).is_ok() {
            let _ = rx.await;
        }
    }

    /// Queue a generation job; events stream back on `job.events`.
    pub fn generate(&self, job: GenJob) -> Result<(), String> {
        self.queued.fetch_add(1, Ordering::Relaxed);
        self.tx
            .send(Command::Generate(Box::new(job)))
            .map_err(|_| "engine thread is gone".to_string())
    }
}

/// Spawn the engine worker thread.
pub fn spawn(threads: usize) -> EngineHandle {
    if threads > 0 {
        // candle parallelizes matmuls with rayon; this caps its pool.
        std::env::set_var("RAYON_NUM_THREADS", threads.to_string());
    }

    let (tx, rx) = std::sync::mpsc::channel::<Command>();
    let status = Arc::new(RwLock::new(EngineStatus::default()));
    let queued = Arc::new(AtomicUsize::new(0));

    let status_w = status.clone();
    let queued_w = queued.clone();
    std::thread::Builder::new()
        .name("olympus-engine".into())
        .spawn(move || worker(rx, status_w, queued_w))
        .expect("failed to spawn engine thread");

    EngineHandle { tx, status, queued }
}

fn worker(
    rx: std::sync::mpsc::Receiver<Command>,
    status: Arc<RwLock<EngineStatus>>,
    queued: Arc<AtomicUsize>,
) {
    let mut current: Option<LoadedModel> = None;

    while let Ok(cmd) = rx.recv() {
        match cmd {
            Command::Load { entry, models_dir, ctx, resp } => {
                // Drop the old model before loading the new one so peak
                // memory stays at one model.
                current = None;
                status.write().unwrap().loaded_model = None;

                let result = LoadedModel::load(
                    &entry.id,
                    &entry.gguf_path(&models_dir),
                    &entry.tokenizer_path(&models_dir),
                    Template::parse(&entry.template),
                    ctx,
                );
                match result {
                    Ok(m) => {
                        status.write().unwrap().loaded_model = Some(entry.id.clone());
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
                status.write().unwrap().loaded_model = None;
                let _ = resp.send(());
            }
            Command::Generate(job) => {
                queued.fetch_sub(1, Ordering::Relaxed);
                let Some(model) = current.as_mut() else {
                    let _ = job
                        .events
                        .send(Event::Error("no model is loaded".into()));
                    continue;
                };
                status.write().unwrap().busy = true;
                run_job(model, *job, &status);
                status.write().unwrap().busy = false;
            }
        }
    }
}

fn run_job(model: &mut LoadedModel, job: GenJob, status: &Arc<RwLock<EngineStatus>>) {
    let mut params = job.params;
    // The template's own end-of-turn markers always count as stop strings.
    for s in model.template.stop_strings() {
        if !params.stop.contains(&s) {
            params.stop.push(s);
        }
    }

    let prompt = match &job.input {
        PromptInput::Raw(p) => p.clone(),
        PromptInput::Messages(msgs) => render(model.template, msgs, &job.default_system),
    };

    let events = job.events;
    let result = model.generate(&prompt, &params, |tok| {
        events.send(Event::Token(tok.to_string())).is_ok()
    });
    match result {
        Ok(stats) => {
            status.write().unwrap().last_stats = Some(stats.clone());
            let _ = events.send(Event::Done(stats));
        }
        Err(e) => {
            let _ = events.send(Event::Error(format!("{e:#}")));
        }
    }
}

/// Shared helper: build GenParams from config defaults + optional overrides.
pub fn params_from(
    cfg: &crate::config::InferenceConfig,
    max_tokens: Option<usize>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    stop: Vec<String>,
    seed: Option<u64>,
) -> GenParams {
    let mut all_stop = cfg.stop.clone();
    for s in stop {
        if !all_stop.contains(&s) {
            all_stop.push(s);
        }
    }
    GenParams {
        max_tokens: max_tokens.unwrap_or(cfg.max_tokens),
        temperature: temperature.unwrap_or(cfg.temperature),
        top_p: top_p.unwrap_or(cfg.top_p),
        repeat_penalty: cfg.repeat_penalty,
        repeat_last_n: cfg.repeat_last_n,
        seed: seed.unwrap_or(cfg.seed),
        stop: all_stop,
    }
}
