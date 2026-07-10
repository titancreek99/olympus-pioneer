//! Chat prompt templates. Each template renders an OpenAI-style message list
//! into the prompt format a model family was trained on, and declares the
//! stop strings that terminate a turn.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Template {
    ChatMl,
    Llama2,
    Llama3,
    Mistral,
    Gemma,
    Zephyr,
    Plain,
}

impl Template {
    pub fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "chatml" => Self::ChatMl,
            "llama2" => Self::Llama2,
            "llama3" => Self::Llama3,
            "mistral" => Self::Mistral,
            "gemma" => Self::Gemma,
            "zephyr" | "tinyllama" => Self::Zephyr,
            _ => Self::Plain,
        }
    }

    /// Strings that end an assistant turn for this template.
    pub fn stop_strings(&self) -> Vec<String> {
        match self {
            Self::ChatMl => vec!["<|im_end|>".into()],
            Self::Llama2 | Self::Mistral => vec!["</s>".into(), "[INST]".into()],
            Self::Llama3 => vec!["<|eot_id|>".into(), "<|end_of_text|>".into()],
            Self::Gemma => vec!["<end_of_turn>".into()],
            Self::Zephyr => vec!["</s>".into(), "<|user|>".into()],
            Self::Plain => vec!["\nUser:".into()],
        }
    }
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
}

/// Render messages into a single prompt string ending where the assistant
/// should start writing. `default_system` is used when no system message is
/// present (pass "" to disable).
pub fn render(template: Template, messages: &[Message], default_system: &str) -> String {
    let mut msgs: Vec<Message> = Vec::new();
    if !messages.iter().any(|m| m.role == "system") && !default_system.is_empty() {
        msgs.push(Message {
            role: "system".into(),
            content: default_system.into(),
        });
    }
    msgs.extend(messages.iter().cloned());

    match template {
        Template::ChatMl => {
            let mut out = String::new();
            for m in &msgs {
                out.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content));
            }
            out.push_str("<|im_start|>assistant\n");
            out
        }
        Template::Llama3 => {
            let mut out = String::from("<|begin_of_text|>");
            for m in &msgs {
                out.push_str(&format!(
                    "<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>",
                    m.role, m.content
                ));
            }
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            out
        }
        Template::Llama2 => {
            // <s>[INST] <<SYS>>sys<</SYS>> user [/INST] answer </s><s>[INST] …
            let system = msgs
                .iter()
                .find(|m| m.role == "system")
                .map(|m| m.content.clone());
            let mut out = String::new();
            let mut sys_pending = system;
            let mut open = false;
            for m in msgs.iter().filter(|m| m.role != "system") {
                match m.role.as_str() {
                    "user" => {
                        out.push_str("<s>[INST] ");
                        if let Some(sys) = sys_pending.take() {
                            out.push_str(&format!("<<SYS>>\n{sys}\n<</SYS>>\n\n"));
                        }
                        out.push_str(&m.content);
                        out.push_str(" [/INST]");
                        open = true;
                    }
                    _ => {
                        out.push_str(&format!(" {} </s>", m.content));
                        open = false;
                    }
                }
            }
            if !open {
                out.push_str("<s>[INST] Continue. [/INST]");
            }
            out
        }
        Template::Mistral => {
            // Mistral has no system role: fold it into the first user turn.
            let system = msgs
                .iter()
                .find(|m| m.role == "system")
                .map(|m| m.content.clone());
            let mut out = String::from("<s>");
            let mut sys_pending = system;
            for m in msgs.iter().filter(|m| m.role != "system") {
                match m.role.as_str() {
                    "user" => {
                        let mut content = m.content.clone();
                        if let Some(sys) = sys_pending.take() {
                            content = format!("{sys}\n\n{content}");
                        }
                        out.push_str(&format!("[INST] {content} [/INST]"));
                    }
                    _ => out.push_str(&format!(" {}</s>", m.content)),
                }
            }
            out
        }
        Template::Gemma => {
            // Gemma also lacks a system role.
            let system = msgs
                .iter()
                .find(|m| m.role == "system")
                .map(|m| m.content.clone());
            let mut out = String::from("<bos>");
            let mut sys_pending = system;
            for m in msgs.iter().filter(|m| m.role != "system") {
                let role = if m.role == "assistant" { "model" } else { "user" };
                let mut content = m.content.clone();
                if role == "user" {
                    if let Some(sys) = sys_pending.take() {
                        content = format!("{sys}\n\n{content}");
                    }
                }
                out.push_str(&format!("<start_of_turn>{role}\n{content}<end_of_turn>\n"));
            }
            out.push_str("<start_of_turn>model\n");
            out
        }
        Template::Zephyr => {
            let mut out = String::new();
            for m in &msgs {
                let tag = match m.role.as_str() {
                    "system" => "<|system|>",
                    "assistant" => "<|assistant|>",
                    _ => "<|user|>",
                };
                out.push_str(&format!("{tag}\n{}</s>\n", m.content));
            }
            out.push_str("<|assistant|>\n");
            out
        }
        Template::Plain => {
            let mut out = String::new();
            for m in &msgs {
                match m.role.as_str() {
                    "system" => out.push_str(&format!("{}\n\n", m.content)),
                    "assistant" => out.push_str(&format!("Assistant: {}\n", m.content)),
                    _ => out.push_str(&format!("User: {}\n", m.content)),
                }
            }
            out.push_str("Assistant:");
            out
        }
    }
}
