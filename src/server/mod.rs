//! OpenAI-compatible HTTP API plus a small management API.
//!
//! Endpoints:
//!   GET  /health
//!   GET  /v1/models
//!   POST /v1/chat/completions   (streaming + non-streaming)
//!   POST /v1/completions        (streaming + non-streaming)
//!   GET  /api/status
//!   GET  /api/models
//!   POST /api/models/{id}/pull
//!   POST /api/models/{id}/load
//!   POST /api/models/{id}/unload
//!   DELETE /api/models/{id}

pub mod openai;

use crate::engine::{self, Event, GenJob, PromptInput};
use crate::engine::template::Message;
use crate::registry;
use crate::state::SharedState;
use axum::extract::{Path, Request, State};
use axum::http::{HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use openai::*;
use serde_json::json;
use tokio::sync::{mpsc, watch};
use tower_http::cors::{AllowOrigin, Any, CorsLayer};

type ApiError = (StatusCode, Json<ErrorBody>);

fn err(status: StatusCode, msg: impl Into<String>) -> ApiError {
    (status, Json(ErrorBody::new(msg, "invalid_request_error")))
}

/// Start the API server in the background; the shutdown handle is stored in
/// the shared state so the GUI can stop it later.
pub async fn start(state: SharedState) -> anyhow::Result<std::net::SocketAddr> {
    if state.server_running() {
        anyhow::bail!("server is already running");
    }
    let cfg = state.config();
    let addr = format!("{}:{}", cfg.server.host, cfg.server.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    let local = listener.local_addr()?;

    let (stop_tx, mut stop_rx) = watch::channel(false);
    *state.server_stop.lock().unwrap() = Some(stop_tx);
    *state.server_addr.lock().unwrap() = Some(local);

    let app = router(state.clone());
    let st = state.clone();
    tokio::spawn(async move {
        let shutdown = async move {
            let _ = stop_rx.wait_for(|stopped| *stopped).await;
        };
        if let Err(e) = axum::serve(listener, app)
            .with_graceful_shutdown(shutdown)
            .await
        {
            tracing::error!("api server error: {e}");
        }
        *st.server_stop.lock().unwrap() = None;
        *st.server_addr.lock().unwrap() = None;
        tracing::info!("api server stopped");
    });

    tracing::info!("api server listening on http://{local}");
    Ok(local)
}

pub fn stop(state: &SharedState) {
    if let Some(tx) = state.server_stop.lock().unwrap().take() {
        let _ = tx.send(true);
    }
    *state.server_addr.lock().unwrap() = None;
}

fn cors_layer(origins: &[String]) -> CorsLayer {
    let layer = CorsLayer::new()
        .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
        .allow_headers(Any);
    if origins.iter().any(|o| o == "*") {
        layer.allow_origin(Any)
    } else {
        let parsed: Vec<HeaderValue> = origins
            .iter()
            .filter_map(|o| o.parse().ok())
            .collect();
        layer.allow_origin(AllowOrigin::list(parsed))
    }
}

fn router(state: SharedState) -> Router {
    let cfg = state.config();
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/api/status", get(api_status))
        .route("/api/models", get(api_models))
        .route("/api/models/{id}/pull", post(api_pull))
        .route("/api/models/{id}/load", post(api_load))
        .route("/api/models/{id}/unload", post(api_unload))
        .route("/api/models/{id}", delete(api_delete))
        .layer(middleware::from_fn_with_state(state.clone(), auth))
        .layer(cors_layer(&cfg.server.cors_allowed_origins))
        .with_state(state)
}

/// Bearer-token auth, enabled by setting `server.api_key` in the config.
/// `/health` stays open for liveness probes.
async fn auth(State(state): State<SharedState>, req: Request, next: Next) -> Response {
    let key = state.config().server.api_key;
    if let Some(expected) = key.filter(|k| !k.is_empty()) {
        if req.uri().path() != "/health" {
            let ok = req
                .headers()
                .get(axum::http::header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.strip_prefix("Bearer "))
                .map(|t| t == expected)
                .unwrap_or(false);
            if !ok {
                return err(StatusCode::UNAUTHORIZED, "invalid or missing API key")
                    .into_response();
            }
        }
    }
    next.run(req).await
}

async fn health(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let status = state.engine.status();
    Json(json!({
        "status": "ok",
        "loaded_model": status.loaded_model,
        "busy": status.busy,
    }))
}

async fn list_models(State(state): State<SharedState>) -> Result<Json<ModelList>, ApiError> {
    let cfg = state.config();
    let dir = cfg
        .models_dir()
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?;
    let data = registry::all(&cfg)
        .into_iter()
        .filter(|m| m.is_downloaded(&dir))
        .map(|m| ModelItem::new(&m.id, &m.repo))
        .collect();
    Ok(Json(ModelList { object: "list", data }))
}

async fn api_status(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let status = state.engine.status();
    let downloads: Vec<serde_json::Value> = state
        .downloads
        .lock()
        .unwrap()
        .values()
        .map(|p| {
            json!({
                "model": p.model_id,
                "downloaded_bytes": p.downloaded,
                "total_bytes": p.total,
                "done": p.done,
                "error": p.error,
            })
        })
        .collect();
    Json(json!({
        "loaded_model": status.loaded_model,
        "busy": status.busy,
        "queued": state.engine.queued(),
        "downloads": downloads,
        "last_stats": status.last_stats.map(|s| json!({
            "prompt_tokens": s.prompt_tokens,
            "completion_tokens": s.completion_tokens,
            "tokens_per_sec": s.tokens_per_sec,
        })),
    }))
}

async fn api_models(State(state): State<SharedState>) -> Result<Json<serde_json::Value>, ApiError> {
    let cfg = state.config();
    let dir = cfg
        .models_dir()
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?;
    let loaded = state.engine.status().loaded_model;
    let list: Vec<serde_json::Value> = registry::all(&cfg)
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "repo": m.repo,
                "file": m.file,
                "template": m.template,
                "description": m.description,
                "approx_size": m.approx_size,
                "downloaded": m.is_downloaded(&dir),
                "local_bytes": m.local_size(&dir),
                "loaded": loaded.as_deref() == Some(m.id.as_str()),
            })
        })
        .collect();
    Ok(Json(json!({ "models": list })))
}

async fn api_pull(
    State(state): State<SharedState>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    crate::actions::start_pull(state.clone(), &id)
        .map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    Ok(Json(json!({ "status": "pulling", "model": id })))
}

async fn api_load(
    State(state): State<SharedState>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    ensure_loaded(&state, &id).await?;
    Ok(Json(json!({ "status": "loaded", "model": id })))
}

async fn api_unload(State(state): State<SharedState>) -> Json<serde_json::Value> {
    state.engine.unload().await;
    Json(json!({ "status": "unloaded" }))
}

async fn api_delete(
    State(state): State<SharedState>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let cfg = state.config();
    let entry = registry::find(&cfg, &id)
        .ok_or_else(|| err(StatusCode::NOT_FOUND, format!("unknown model '{id}'")))?;
    if state.engine.status().loaded_model.as_deref() == Some(id.as_str()) {
        state.engine.unload().await;
    }
    let dir = cfg
        .models_dir()
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?;
    crate::download::delete_model(&entry, &dir)
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?;
    Ok(Json(json!({ "status": "deleted", "model": id })))
}

/// Resolve the model for a request and make sure it is loaded.
async fn ensure_loaded(state: &SharedState, requested: &str) -> Result<String, ApiError> {
    let cfg = state.config();
    let loaded = state.engine.status().loaded_model;

    // Pick: explicit request > currently loaded > configured default.
    let want = if !requested.is_empty() {
        requested.to_string()
    } else if let Some(l) = loaded.clone() {
        l
    } else if !cfg.models.default_model.is_empty() {
        cfg.models.default_model.clone()
    } else {
        return Err(err(
            StatusCode::BAD_REQUEST,
            "no model specified, none loaded, and models.default_model is unset",
        ));
    };

    if loaded.as_deref() == Some(want.as_str()) {
        return Ok(want);
    }
    if !cfg.server.auto_load_on_request {
        return Err(err(
            StatusCode::CONFLICT,
            format!("model '{want}' is not loaded and server.auto_load_on_request is off"),
        ));
    }

    let entry = registry::find(&cfg, &want)
        .ok_or_else(|| err(StatusCode::NOT_FOUND, format!("unknown model '{want}'")))?;
    let dir = cfg
        .models_dir()
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?;
    if !entry.is_downloaded(&dir) {
        return Err(err(
            StatusCode::NOT_FOUND,
            format!("model '{want}' is not downloaded — POST /api/models/{want}/pull first"),
        ));
    }
    state
        .engine
        .load(entry, dir, cfg.inference.context_length)
        .await
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(want)
}

fn check_queue(state: &SharedState) -> Result<(), ApiError> {
    let max = state.config().server.max_queue;
    if state.engine.queued() >= max {
        return Err(err(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("generation queue is full ({max})"),
        ));
    }
    Ok(())
}

async fn chat_completions(
    State(state): State<SharedState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    let model = ensure_loaded(&state, &req.model).await?;
    check_queue(&state)?;
    let cfg = state.config();

    let messages: Vec<Message> = req
        .messages
        .iter()
        .map(|m| Message { role: m.role.clone(), content: m.content.clone() })
        .collect();
    let params = engine::params_from(
        &cfg.inference,
        req.max_tokens.or(req.max_completion_tokens),
        req.temperature,
        req.top_p,
        req.stop.map(|s| s.into_vec()).unwrap_or_default(),
        req.seed,
    );

    let (tx, rx) = mpsc::unbounded_channel();
    state
        .engine
        .generate(GenJob {
            input: PromptInput::Messages(messages),
            params,
            default_system: cfg.inference.system_prompt.clone(),
            events: tx,
        })
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    if req.stream {
        Ok(sse_response(rx, model, true))
    } else {
        let (text, finish, pt, ct) = collect(rx).await?;
        Ok(Json(ChatCompletionResponse::new(&model, text, finish, pt, ct)).into_response())
    }
}

async fn completions(
    State(state): State<SharedState>,
    Json(req): Json<CompletionRequest>,
) -> Result<Response, ApiError> {
    let model = ensure_loaded(&state, &req.model).await?;
    check_queue(&state)?;
    let cfg = state.config();

    let params = engine::params_from(
        &cfg.inference,
        req.max_tokens,
        req.temperature,
        req.top_p,
        req.stop.map(|s| s.into_vec()).unwrap_or_default(),
        req.seed,
    );

    let (tx, rx) = mpsc::unbounded_channel();
    state
        .engine
        .generate(GenJob {
            input: PromptInput::Raw(req.prompt),
            params,
            default_system: String::new(),
            events: tx,
        })
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    if req.stream {
        Ok(sse_response(rx, model, false))
    } else {
        let (text, finish, pt, ct) = collect(rx).await?;
        Ok(Json(CompletionResponse {
            id: gen_id("cmpl"),
            object: "text_completion",
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            model,
            choices: vec![CompletionChoice { index: 0, text, finish_reason: finish }],
            usage: Usage {
                prompt_tokens: pt,
                completion_tokens: ct,
                total_tokens: pt + ct,
            },
        })
        .into_response())
    }
}

/// Drain the event channel into a full completion.
async fn collect(
    mut rx: mpsc::UnboundedReceiver<Event>,
) -> Result<(String, String, usize, usize), ApiError> {
    let mut text = String::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            Event::Token(t) => text.push_str(&t),
            Event::Done(stats) => {
                return Ok((
                    text,
                    stats.finish_reason,
                    stats.prompt_tokens,
                    stats.completion_tokens,
                ))
            }
            Event::Error(e) => return Err(err(StatusCode::INTERNAL_SERVER_ERROR, e)),
        }
    }
    Err(err(StatusCode::INTERNAL_SERVER_ERROR, "generation ended unexpectedly"))
}

enum SsePhase {
    Streaming { first: bool },
    SendDone,
    Finished,
}

/// Server-sent events stream in the OpenAI chunk format, ending with
/// `data: [DONE]`. If the client disconnects the receiver is dropped, the
/// engine's send fails, and generation cancels automatically.
fn sse_response(rx: mpsc::UnboundedReceiver<Event>, model: String, chat: bool) -> Response {
    let id = if chat { gen_id("chatcmpl") } else { gen_id("cmpl") };

    let stream = futures_util::stream::unfold(
        (rx, SsePhase::Streaming { first: true }, id, model),
        move |(mut rx, phase, id, model)| async move {
            match phase {
                SsePhase::Finished => None,
                SsePhase::SendDone => Some((
                    Ok::<_, std::convert::Infallible>(SseEvent::default().data("[DONE]")),
                    (rx, SsePhase::Finished, id, model),
                )),
                SsePhase::Streaming { first } => match rx.recv().await {
                    Some(Event::Token(t)) => {
                        let payload = if chat {
                            serde_json::to_string(&ChatChunk::delta(&id, &model, &t, first))
                        } else {
                            serde_json::to_string(&json!({
                                "id": id, "object": "text_completion",
                                "model": model,
                                "choices": [{"index": 0, "text": t, "finish_reason": null}],
                            }))
                        }
                        .unwrap_or_default();
                        Some((
                            Ok(SseEvent::default().data(payload)),
                            (rx, SsePhase::Streaming { first: false }, id, model),
                        ))
                    }
                    Some(Event::Done(stats)) => {
                        let payload = if chat {
                            serde_json::to_string(&ChatChunk::finish(
                                &id,
                                &model,
                                &stats.finish_reason,
                            ))
                        } else {
                            serde_json::to_string(&json!({
                                "id": id, "object": "text_completion",
                                "model": model,
                                "choices": [{"index": 0, "text": "", "finish_reason": stats.finish_reason}],
                            }))
                        }
                        .unwrap_or_default();
                        Some((
                            Ok(SseEvent::default().data(payload)),
                            (rx, SsePhase::SendDone, id, model),
                        ))
                    }
                    Some(Event::Error(e)) => {
                        let payload = serde_json::to_string(&json!({
                            "error": {"message": e, "type": "server_error"}
                        }))
                        .unwrap_or_default();
                        Some((
                            Ok(SseEvent::default().data(payload)),
                            (rx, SsePhase::SendDone, id, model),
                        ))
                    }
                    None => Some((
                        Ok(SseEvent::default().data("[DONE]")),
                        (rx, SsePhase::Finished, id, model),
                    )),
                },
            }
        },
    );

    Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
}
