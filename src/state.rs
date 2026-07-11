//! Shared application state used by the GUI, CLI and web server.

use crate::config::Config;
use crate::download::Progress;
use crate::engine::EngineHandle;
use crate::memory::{EmbedEngineHandle, MemoryStore};
use anyhow::Result;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use tokio::sync::{watch, OnceCell};

pub struct AppState {
    pub config: RwLock<Config>,
    pub config_path: PathBuf,
    pub engine: EngineHandle,
    /// Handle to the tokio runtime, so GUI callbacks (which run on the Slint
    /// event-loop thread) can spawn async work.
    pub rt: tokio::runtime::Handle,
    /// Live download progress per model id (chat models and embedding models
    /// share this map — ids never collide since embedding ids live in a
    /// separate registry namespace).
    pub downloads: Mutex<HashMap<String, Progress>>,
    /// Shutdown signal for a running API server (None = stopped).
    pub server_stop: Mutex<Option<watch::Sender<bool>>>,
    pub server_addr: Mutex<Option<SocketAddr>>,
    /// Worker thread that owns the loaded sentence-embedding model, used to
    /// vectorize chat turns for context memory.
    pub memory_engine: EmbedEngineHandle,
    /// Lazily-opened LanceDB connection (opened on first use, since
    /// `memory.dir` may not exist yet on a fresh install).
    memory_store: OnceCell<Arc<MemoryStore>>,
    /// Per-process id, stored alongside each memory row for provenance only
    /// — retrieval is not scoped to it (memory is long-term across sessions).
    pub session_id: String,
}

pub type SharedState = Arc<AppState>;

impl AppState {
    pub fn new(
        config: Config,
        config_path: PathBuf,
        engine: EngineHandle,
        memory_engine: EmbedEngineHandle,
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
            memory_engine,
            memory_store: OnceCell::new(),
            session_id: uuid::Uuid::new_v4().to_string(),
        })
    }

    /// The shared LanceDB connection, opened (and its directory created) on
    /// first use.
    pub async fn memory_store(&self) -> Result<Arc<MemoryStore>> {
        self.memory_store
            .get_or_try_init(|| async {
                let dir = self.config().memory_dir()?;
                let store = MemoryStore::open(&dir).await?;
                Ok::<_, anyhow::Error>(Arc::new(store))
            })
            .await
            .cloned()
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
