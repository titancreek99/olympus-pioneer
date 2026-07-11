//! Olympus — a featherweight, LM Studio-style local LLM studio.
//!
//! GUI by default; `olympus serve` runs the API server headless (great for
//! containers/servers), `olympus pull <id>` fetches models from the CLI.

mod actions;
mod config;
mod download;
mod engine;
mod gui;
mod memory;
mod registry;
mod server;
mod state;

slint::include_modules!();

use anyhow::Result;
use clap::{Parser, Subcommand};
use config::Config;
use state::AppState;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "olympus",
    version,
    about = "Featherweight local LLM studio: pull open GGUF models, chat with them, and serve them over an OpenAI-compatible API."
)]
struct Cli {
    /// Path to the config file (default: ./config.toml, then ~/.olympus/config.toml)
    #[arg(short, long, global = true)]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Run the API server without the GUI (headless).
    Serve {
        /// Override [server].port from the config file.
        #[arg(short, long)]
        port: Option<u16>,
        /// Override [server].host from the config file.
        #[arg(long)]
        host: Option<String>,
        /// Model id to load on startup (overrides [models].default_model).
        #[arg(short, long)]
        model: Option<String>,
    },
    /// Download a model (weights + tokenizer) by registry id.
    Pull { id: String },
    /// List known models and their download state.
    List,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let (mut cfg, cfg_path) = Config::load(cli.config.as_deref())?;

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(cfg.log.level.clone())),
        )
        .init();
    tracing::info!("using config {}", cfg_path.display());

    // Apply CLI overrides before anything reads the config.
    if let Some(Command::Serve { port, host, model }) = &cli.command {
        if let Some(p) = port {
            cfg.server.port = *p;
        }
        if let Some(h) = host {
            cfg.server.host = h.clone();
        }
        if let Some(m) = model {
            cfg.models.default_model = m.clone();
        }
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let engine = engine::spawn(cfg.inference.threads);
    let memory_engine = memory::embed_engine::spawn();
    let state = AppState::new(cfg, cfg_path, engine, memory_engine, rt.handle().clone());

    match cli.command {
        Some(Command::Serve { .. }) => rt.block_on(run_headless(state)),
        Some(Command::Pull { id }) => rt.block_on(run_pull(state, id)),
        Some(Command::List) => run_list(state),
        None => {
            // GUI mode: preload + autostart happen in the background while
            // the Slint event loop owns the main thread.
            let st = state.clone();
            rt.spawn(async move {
                startup_tasks(st).await;
            });
            gui::run(state)
        }
    }
}

/// Load the default model (if configured) and autostart the server.
async fn startup_tasks(state: state::SharedState) {
    let cfg = state.config();
    if !cfg.models.default_model.is_empty() {
        let id = cfg.models.default_model.clone();
        match actions::load_model(&state, &id).await {
            Ok(()) => tracing::info!("default model '{id}' loaded"),
            Err(e) => tracing::warn!("could not load default model '{id}': {e}"),
        }
    }
    if cfg.memory.enabled {
        match actions::setup_memory(&state).await {
            Ok(()) => tracing::info!("context memory ready"),
            Err(e) => tracing::warn!("could not set up context memory: {e}"),
        }
    }
    if cfg.server.autostart && !state.server_running() {
        if let Err(e) = server::start(state.clone()).await {
            tracing::error!("autostart failed: {e:#}");
        }
    }
}

async fn run_headless(state: state::SharedState) -> Result<()> {
    let cfg = state.config();
    if !cfg.models.default_model.is_empty() {
        let id = cfg.models.default_model.clone();
        tracing::info!("loading default model '{id}'…");
        if let Err(e) = actions::load_model(&state, &id).await {
            tracing::warn!("could not load '{id}': {e} — continuing; models can be loaded per request");
        }
    }
    if cfg.memory.enabled {
        tracing::info!("setting up context memory…");
        if let Err(e) = actions::setup_memory(&state).await {
            tracing::warn!("could not set up context memory: {e} — continuing without it");
        }
    }
    server::start(state.clone()).await?;
    println!(
        "Olympus API server running on {} — press Ctrl-C to stop.",
        state.server_url().unwrap_or_default()
    );

    // SIGHUP reloads the config file without restarting.
    #[cfg(unix)]
    {
        let st = state.clone();
        tokio::spawn(async move {
            let Ok(mut hup) =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())
            else {
                return;
            };
            while hup.recv().await.is_some() {
                match st.reload_config() {
                    Ok(()) => tracing::info!("config reloaded (SIGHUP)"),
                    Err(e) => tracing::error!("config reload failed: {e:#}"),
                }
            }
        });
    }

    tokio::signal::ctrl_c().await?;
    println!("\nshutting down…");
    server::stop(&state);
    Ok(())
}

async fn run_pull(state: state::SharedState, id: String) -> Result<()> {
    let cfg = state.config();
    let entry = registry::find(&cfg, &id)
        .ok_or_else(|| anyhow::anyhow!("unknown model '{id}' — see `olympus list`"))?;
    let dir = cfg.models_dir()?;
    if entry.is_downloaded(&dir) {
        println!("'{id}' is already downloaded.");
        return Ok(());
    }
    println!("pulling {id} from {} …", entry.repo);
    download::pull_model(&cfg.download, &entry, &dir, |p| {
        if p.total > 0 {
            eprint!(
                "\r  {:>5.1}%  {} / {}      ",
                p.fraction() * 100.0,
                registry::human_size(p.downloaded),
                registry::human_size(p.total)
            );
        }
    })
    .await?;
    eprintln!();
    println!("done — stored in {}", dir.join(&entry.id).display());
    Ok(())
}

fn run_list(state: state::SharedState) -> Result<()> {
    let cfg = state.config();
    let dir = cfg.models_dir()?;
    println!("{:<28} {:>10}  {:<10}  DESCRIPTION", "ID", "SIZE", "STATE");
    for m in registry::all(&cfg) {
        let state_str = if m.is_downloaded(&dir) { "on disk" } else { "remote" };
        println!(
            "{:<28} {:>10}  {:<10}  {}",
            m.id, m.approx_size, state_str, m.description
        );
    }
    Ok(())
}
