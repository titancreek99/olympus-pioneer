//! Shared application state used by the GUI, CLI and web server.

use crate::config::Config;
use crate::download::Progress;
use crate::engine::EngineHandle;
use anyhow::Result;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use tokio::sync::watch;

pub struct AppState {
    pub config: RwLock<Config>,
    pub config_path: PathBuf,
    pub engine: EngineHandle,
    /// Handle to the tokio runtime, so GUI callbacks (which run on the Slint
    /// event-loop thread) can spawn async work.
    pub rt: tokio::runtime::Handle,
    /// Live download progress per model id.
    pub downloads: Mutex<HashMap<String, Progress>>,
    /// Shutdown signal for a running API server (None = stopped).
    pub server_stop: Mutex<Option<watch::Sender<bool>>>,
    pub server_addr: Mutex<Option<SocketAddr>>,
}

pub type SharedState = Arc<AppState>;

impl AppState {
    pub fn new(
        config: Config,
        config_path: PathBuf,
        engine: EngineHandle,
        rt: tokio::runtime::Handle,
    ) -> SharedState {
        Arc::new(Self {
            config: RwLock::new(config),
            config_path,
            engine,
            rt,
            downloads: Mutex::new(HashMap::new()),
            server_stop: Mutex::new(None),
            server_addr: Mutex::new(None),
        })
    }

    pub fn config(&self) -> Config {
        self.config.read().unwrap().clone()
    }

    /// Re-read the config file from disk (used by the UI "reload" action).
    pub fn reload_config(&self) -> Result<()> {
        let (cfg, _) = Config::load(Some(&self.config_path))?;
        *self.config.write().unwrap() = cfg;
        Ok(())
    }

    pub fn server_running(&self) -> bool {
        self.server_stop.lock().unwrap().is_some()
    }

    pub fn server_url(&self) -> Option<String> {
        self.server_addr
            .lock()
            .unwrap()
            .map(|a| format!("http://{a}"))
    }

    pub fn set_progress(&self, p: Progress) {
        self.downloads
            .lock()
            .unwrap()
            .insert(p.model_id.clone(), p);
    }

    pub fn progress(&self, id: &str) -> Option<Progress> {
        self.downloads.lock().unwrap().get(id).cloned()
    }
}
