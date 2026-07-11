//! Context memory: per-model long-term memory backed by an embedded LanceDB
//! database. Chat turns are embedded with a small local BERT-family model
//! (`embed_engine`) and stored/retrieved per chat-model table (`store`).
//! Orchestration (when to embed, search and inject) lives in `crate::actions`
//! alongside the other cross-cutting operations shared by the GUI, API and CLI.

pub mod embed_engine;
pub mod store;

pub use embed_engine::EmbedEngineHandle;
pub use store::{MemoryHit, MemoryStats, MemoryStore};
