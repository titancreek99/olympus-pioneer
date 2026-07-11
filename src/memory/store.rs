//! Thin wrapper around an embedded LanceDB database: one table per chat
//! model id, each row a single (embedded) chat turn.

use anyhow::{Context, Result};
use futures_util::TryStreamExt;
use lancedb::arrow::arrow_array::types::Float32Type;
use lancedb::arrow::arrow_array::{
    FixedSizeListArray, Float32Array, Int64Array, RecordBatch, StringArray,
};
use lancedb::arrow::arrow_schema::{DataType, Field, Schema};
use lancedb::query::{ExecutableQuery, QueryBase};
use lancedb::{connect, Connection, DistanceType, Table};
use std::path::Path;
use std::sync::Arc;

pub struct MemoryStore {
    conn: Connection,
}

#[derive(Debug, Clone)]
pub struct MemoryHit {
    pub role: String,
    pub content: String,
    /// 1.0 - cosine distance; higher means more similar.
    pub score: f32,
}

#[derive(Debug, Clone, Default)]
pub struct MemoryStats {
    pub rows: usize,
}

/// LanceDB table names are restricted; map a model id (which may contain
/// `.`, `/`, etc.) to a safe, stable table name.
fn table_name(model_id: &str) -> String {
    let sanitized: String = model_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    format!("memory_{sanitized}")
}

fn schema(dim: usize) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("session_id", DataType::Utf8, false),
        Field::new("role", DataType::Utf8, false),
        Field::new("content", DataType::Utf8, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim as i32),
            false,
        ),
        Field::new("created_at", DataType::Int64, false),
    ]))
}

fn vector_dim(schema: &Schema) -> Option<usize> {
    schema
        .field_with_name("vector")
        .ok()
        .and_then(|f| match f.data_type() {
            DataType::FixedSizeList(_, n) => Some(*n as usize),
            _ => None,
        })
}

impl MemoryStore {
    pub async fn open(dir: &Path) -> Result<Self> {
        let conn = connect(&dir.to_string_lossy())
            .execute()
            .await
            .with_context(|| format!("opening LanceDB at {}", dir.display()))?;
        Ok(Self { conn })
    }

    /// Open (or create) the table for `model_id`, checking that its vector
    /// dimension matches the embedding model currently in use.
    async fn ensure_table(&self, model_id: &str, dim: usize) -> Result<Table> {
        let name = table_name(model_id);
        match self.conn.open_table(&name).execute().await {
            Ok(table) => {
                let table_schema = table.schema().await?;
                if let Some(existing) = vector_dim(&table_schema) {
                    if existing != dim {
                        anyhow::bail!(
                            "memory for '{model_id}' was built with a {existing}-dim embedding \
                             model, but the configured embedding model produces {dim}-dim \
                             vectors — clear this model's memory (Memory page) before switching \
                             embedding models"
                        );
                    }
                }
                Ok(table)
            }
            Err(_) => self
                .conn
                .create_empty_table(name.clone(), schema(dim))
                .execute()
                .await
                .with_context(|| format!("creating memory table for '{model_id}'")),
        }
    }

    pub async fn add_turn(
        &self,
        model_id: &str,
        session_id: &str,
        role: &str,
        content: &str,
        vector: Vec<f32>,
    ) -> Result<()> {
        let dim = vector.len();
        let table = self.ensure_table(model_id, dim).await?;
        let batch = RecordBatch::try_new(
            schema(dim),
            vec![
                Arc::new(StringArray::from(vec![uuid::Uuid::new_v4().to_string()])),
                Arc::new(StringArray::from(vec![session_id.to_string()])),
                Arc::new(StringArray::from(vec![role.to_string()])),
                Arc::new(StringArray::from(vec![content.to_string()])),
                Arc::new(FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
                    [Some(vector.into_iter().map(Some).collect::<Vec<_>>())],
                    dim as i32,
                )),
                Arc::new(Int64Array::from(vec![now_millis()])),
            ],
        )
        .context("building memory row batch")?;
        table.add(batch).execute().await.context("inserting memory row")?;
        Ok(())
    }

    /// Semantic search within one model's memory. Returns an empty list
    /// (rather than erroring) if the model has no memory table yet.
    pub async fn search(
        &self,
        model_id: &str,
        query: Vec<f32>,
        top_k: usize,
        min_score: f32,
    ) -> Result<Vec<MemoryHit>> {
        let name = table_name(model_id);
        let table = match self.conn.open_table(&name).execute().await {
            Ok(t) => t,
            Err(_) => return Ok(Vec::new()),
        };
        if table.count_rows(None).await.unwrap_or(0) == 0 {
            return Ok(Vec::new());
        }

        let batches = table
            .query()
            .nearest_to(query.as_slice())?
            .distance_type(DistanceType::Cosine)
            .limit(top_k)
            .execute()
            .await
            .context("searching memory")?
            .try_collect::<Vec<_>>()
            .await
            .context("collecting memory search results")?;

        let mut hits = Vec::new();
        for batch in &batches {
            let roles = column_str(batch, "role")?;
            let contents = column_str(batch, "content")?;
            let distances = column_f32(batch, "_distance")?;
            for i in 0..batch.num_rows() {
                let score = 1.0 - distances.value(i);
                if score >= min_score {
                    hits.push(MemoryHit {
                        role: roles.value(i).to_string(),
                        content: contents.value(i).to_string(),
                        score,
                    });
                }
            }
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(top_k);
        Ok(hits)
    }

    /// Drop a model's entire memory table. No-op if it doesn't exist.
    pub async fn clear(&self, model_id: &str) -> Result<()> {
        let _ = self.conn.drop_table(&table_name(model_id), &[]).await;
        Ok(())
    }

    pub async fn stats(&self, model_id: &str) -> MemoryStats {
        match self.conn.open_table(&table_name(model_id)).execute().await {
            Ok(t) => MemoryStats {
                rows: t.count_rows(None).await.unwrap_or(0),
            },
            Err(_) => MemoryStats::default(),
        }
    }
}

fn column_str<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a StringArray> {
    batch
        .column_by_name(name)
        .with_context(|| format!("missing column '{name}'"))?
        .as_any()
        .downcast_ref::<StringArray>()
        .with_context(|| format!("column '{name}' has unexpected type"))
}

fn column_f32<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a Float32Array> {
    batch
        .column_by_name(name)
        .with_context(|| format!("missing column '{name}'"))?
        .as_any()
        .downcast_ref::<Float32Array>()
        .with_context(|| format!("column '{name}' has unexpected type"))
}

fn now_millis() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}
