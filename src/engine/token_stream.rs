//! Incremental UTF-8-safe detokenizer. BPE tokenizers can emit tokens that
//! are not valid UTF-8 on their own (split multi-byte chars), so we decode
//! the whole tail and diff against what we already emitted.

use anyhow::Result;
use tokenizers::Tokenizer;

pub struct TokenOutputStream {
    tokenizer: Tokenizer,
    tokens: Vec<u32>,
    prev_index: usize,
    current_index: usize,
}

impl TokenOutputStream {
    pub fn new(tokenizer: Tokenizer) -> Self {
        Self {
            tokenizer,
            tokens: Vec::new(),
            prev_index: 0,
            current_index: 0,
        }
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    fn decode(&self, tokens: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(tokens, true)
            .map_err(|e| anyhow::anyhow!("decode error: {e}"))
    }

    /// Push one generated token; returns any newly completed text.
    pub fn next_token(&mut self, token: u32) -> Result<Option<String>> {
        let prev_text = if self.tokens.is_empty() {
            String::new()
        } else {
            self.decode(&self.tokens[self.prev_index..self.current_index])?
        };
        self.tokens.push(token);
        let text = self.decode(&self.tokens[self.prev_index..])?;
        // Only flush when the tail ends in a complete character; a token that
        // splits a multi-byte char decodes to a trailing U+FFFD, which is
        // neither alphanumeric nor whitespace, so we hold it back.
        let complete = text
            .chars()
            .last()
            .is_some_and(|c| c.is_alphanumeric() || c.is_whitespace());
        if text.len() > prev_text.len() && complete {
            let out = text.split_at(prev_text.len()).1.to_string();
            self.prev_index = self.current_index;
            self.current_index = self.tokens.len();
            Ok(Some(out))
        } else {
            Ok(None)
        }
    }

    /// Flush any text still buffered after generation ends.
    pub fn decode_rest(&self) -> Result<Option<String>> {
        let prev_text = if self.tokens.is_empty() {
            String::new()
        } else {
            self.decode(&self.tokens[self.prev_index..self.current_index])?
        };
        let text = self.decode(&self.tokens[self.prev_index..])?;
        if text.len() > prev_text.len() {
            Ok(Some(text.split_at(prev_text.len()).1.to_string()))
        } else {
            Ok(None)
        }
    }
}
