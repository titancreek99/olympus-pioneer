//! GGUF model loading and token generation on top of candle.
//!
//! Runs fully on CPU by default with quantized weights, which is what keeps
//! the memory footprint small. The GGUF architecture field selects the
//! matching candle graph (llama-family or qwen2-family).

use crate::engine::template::Template;
use crate::engine::token_stream::TokenOutputStream;
use anyhow::{bail, Context, Result};
use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_transformers::generation::LogitsProcessor;
use std::path::Path;
use tokenizers::Tokenizer;

enum Arch {
    Llama(candle_transformers::models::quantized_llama::ModelWeights),
    Qwen2(candle_transformers::models::quantized_qwen2::ModelWeights),
}

impl Arch {
    fn forward(&mut self, input: &Tensor, index_pos: usize) -> Result<Tensor> {
        let out = match self {
            Arch::Llama(m) => m.forward(input, index_pos)?,
            Arch::Qwen2(m) => m.forward(input, index_pos)?,
        };
        Ok(out)
    }
}

pub struct LoadedModel {
    pub id: String,
    pub template: Template,
    pub n_ctx: usize,
    arch: Arch,
    tokenizer: Tokenizer,
    device: Device,
    eos_tokens: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct GenParams {
    pub max_tokens: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
    pub stop: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub tokens_per_sec: f64,
    pub finish_reason: String,
}

impl LoadedModel {
    pub fn load(
        id: &str,
        gguf_path: &Path,
        tokenizer_path: &Path,
        template: Template,
        ctx_override: usize,
    ) -> Result<Self> {
        let device = Device::Cpu;
        let mut file = std::fs::File::open(gguf_path)
            .with_context(|| format!("opening {}", gguf_path.display()))?;
        let content = gguf_file::Content::read(&mut file)
            .with_context(|| format!("reading GGUF {}", gguf_path.display()))?;

        let arch_name = match content.metadata.get("general.architecture") {
            Some(gguf_file::Value::String(s)) => s.clone(),
            _ => "llama".to_string(),
        };
        let native_ctx = content
            .metadata
            .get(&format!("{arch_name}.context_length"))
            .and_then(|v| match v {
                gguf_file::Value::U32(n) => Some(*n as usize),
                gguf_file::Value::U64(n) => Some(*n as usize),
                gguf_file::Value::I32(n) => Some(*n as usize),
                _ => None,
            })
            .unwrap_or(4096);
        let n_ctx = if ctx_override > 0 {
            ctx_override.min(native_ctx)
        } else {
            native_ctx
        };

        tracing::info!("loading {id}: arch={arch_name}, ctx={n_ctx}");
        let arch = match arch_name.as_str() {
            "qwen2" => Arch::Qwen2(
                candle_transformers::models::quantized_qwen2::ModelWeights::from_gguf(
                    content, &mut file, &device,
                )?,
            ),
            "llama" => Arch::Llama(
                candle_transformers::models::quantized_llama::ModelWeights::from_gguf(
                    content, &mut file, &device,
                )?,
            ),
            other => bail!(
                "unsupported GGUF architecture '{other}' (supported: llama, qwen2)"
            ),
        };

        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| anyhow::anyhow!("loading tokenizer: {e}"))?;

        // Collect every known end-of-turn token id present in this vocab.
        let eos_tokens: Vec<u32> = [
            "</s>",
            "<|im_end|>",
            "<|eot_id|>",
            "<|end_of_text|>",
            "<end_of_turn>",
            "<|endoftext|>",
            "<|end|>",
        ]
        .iter()
        .filter_map(|t| tokenizer.token_to_id(t))
        .collect();

        Ok(Self {
            id: id.to_string(),
            template,
            n_ctx,
            arch,
            tokenizer,
            device,
            eos_tokens,
        })
    }

    /// Generate a completion for `prompt`, invoking `on_token` for each text
    /// fragment. `on_token` returns false to cancel generation (e.g. the
    /// HTTP client went away).
    pub fn generate(
        &mut self,
        prompt: &str,
        params: &GenParams,
        mut on_token: impl FnMut(&str) -> bool,
    ) -> Result<GenStats> {
        let encoding = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| anyhow::anyhow!("tokenizing prompt: {e}"))?;
        let mut prompt_tokens: Vec<u32> = encoding.get_ids().to_vec();

        // Keep prompt + completion inside the context window, preserving the
        // most recent part of the prompt.
        let budget = self.n_ctx.saturating_sub(params.max_tokens.max(16));
        if prompt_tokens.len() > budget && budget > 0 {
            prompt_tokens = prompt_tokens[prompt_tokens.len() - budget..].to_vec();
        }
        let n_prompt = prompt_tokens.len();
        if n_prompt == 0 {
            bail!("prompt is empty after tokenization");
        }

        let seed = if params.seed == 0 {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(42)
        } else {
            params.seed
        };
        let temperature = if params.temperature <= 0.0 {
            None
        } else {
            Some(params.temperature)
        };
        let top_p = if params.top_p >= 1.0 { None } else { Some(params.top_p) };
        let mut logits_processor = LogitsProcessor::new(seed, temperature, top_p);

        // Prefill: run the whole prompt in one forward pass (index_pos 0
        // resets the model's internal KV cache).
        let start = std::time::Instant::now();
        let input = Tensor::new(prompt_tokens.as_slice(), &self.device)?.unsqueeze(0)?;
        let logits = self.arch.forward(&input, 0)?;
        let logits = logits.squeeze(0)?;
        let mut next = logits_processor.sample(&logits)?;

        let mut stream = TokenOutputStream::new(self.tokenizer.clone());
        let mut all_tokens: Vec<u32> = vec![next];
        let mut generated_text = String::new();
        let mut stats = GenStats {
            prompt_tokens: n_prompt,
            finish_reason: "length".into(),
            ..Default::default()
        };

        let max_new = params.max_tokens.max(1);
        for index in 0..max_new {
            if self.eos_tokens.contains(&next) {
                stats.finish_reason = "stop".into();
                break;
            }
            if let Some(text) = stream.next_token(next)? {
                generated_text.push_str(&text);
                if let Some(stop_at) = find_stop(&generated_text, &params.stop) {
                    // Emit only what precedes the stop string.
                    let already = generated_text.len() - text.len();
                    if stop_at > already {
                        if !on_token(&generated_text[already..stop_at]) {
                            stats.finish_reason = "cancelled".into();
                            break;
                        }
                    }
                    stats.finish_reason = "stop".into();
                    break;
                }
                if !on_token(&text) {
                    stats.finish_reason = "cancelled".into();
                    break;
                }
            }
            stats.completion_tokens = index + 1;
            if index + 1 == max_new {
                break;
            }

            let input = Tensor::new(&[next], &self.device)?.unsqueeze(0)?;
            let logits = self.arch.forward(&input, n_prompt + index)?;
            let logits = logits.squeeze(0)?;
            let logits = if params.repeat_penalty <= 1.0 {
                logits
            } else {
                let start_at = all_tokens.len().saturating_sub(params.repeat_last_n);
                candle_transformers::utils::apply_repeat_penalty(
                    &logits,
                    params.repeat_penalty,
                    &all_tokens[start_at..],
                )?
            };
            next = logits_processor.sample(&logits)?;
            all_tokens.push(next);
        }

        // Flush any buffered tail (unless we stopped on a stop-string).
        if stats.finish_reason != "stop" && stats.finish_reason != "cancelled" {
            if let Some(rest) = stream.decode_rest()? {
                if !rest.is_empty() {
                    on_token(&rest);
                }
            }
        }

        let elapsed = start.elapsed().as_secs_f64();
        if elapsed > 0.0 {
            stats.tokens_per_sec = stats.completion_tokens as f64 / elapsed;
        }
        Ok(stats)
    }
}

fn find_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
}
