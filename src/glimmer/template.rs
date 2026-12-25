// SPDX-License-Identifier: Apache-2.0
//! Deterministic Muse Glimmer 1.5 chat-template translation (zero teacher scoring).
//!
//! Matches `chat_template.jinja` in `meta-models/Muse-Glimmer-1.5-30B`:
//! - Control framing: `<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`.
//! - Reasoning effort map: `low: 8`, `medium: 32`, `high: 256`, `xhigh: 512`.
//! - Assistant channels: `to=self` (reasoning), `to=commentary` (pre-tool text),
//!   `to=<tool_name>` (`<atem:function_calls>`), `to=user` (final answer).
//! - Escapes caller text so `<|`, `<image>`, `<video>` cannot spoof structure.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One structured tool call rendered as `<atem:function_calls>`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub name: String,
    pub arguments: serde_json::Map<String, Value>,
}

/// One conversation message matching OpenAI-style chat rows.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub reasoning: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default)]
    pub tool_name: Option<String>,
    #[serde(default)]
    pub recipient: Option<String>,
    #[serde(default)]
    pub end_turn: Option<bool>,
}

/// Rendered text split into spans so callers can mask loss strictly onto assistant turns
/// (whole turn: reasoning + commentary/tool_calls + final answer + `<|eom|>`/`<|eot|>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedTurn {
    pub text: String,
    pub supervise: bool,
}

/// Escape caller-supplied text so control prefixes and media placeholders cannot desync framing.
pub fn escape_text(value: &str) -> String {
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

/// Escape a single-line header field (recipient, tool name, timestamp).
pub fn escape_header(value: &str) -> String {
    escape_text(value).replace(['\r', '\n'], " ")
}

/// Escape an XML attribute value inside `<atem:invoke>` / `<atem:parameter>` / `<tool_output>`.
pub fn escape_attr(value: &str) -> String {
    escape_header(value)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Map `reasoning_effort` string to Muse Glimmer 1.5's integer strength.
pub fn reasoning_effort_value(effort: &str) -> Result<u32> {
    match effort {
        "low" => Ok(8),
        "medium" => Ok(32),
        "high" => Ok(256),
        "xhigh" => Ok(512),
        other => bail!(
            "unsupported reasoning_effort {other:?}; expected one of low, medium, high, xhigh"
        ),
    }
}

/// Render one `<atem:function_calls>` block matching `render_atem` in `chat_template.jinja`.
pub fn render_atem_call(tc: &ToolCall) -> String {
    let mut out = String::new();
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"");
    out.push_str(&escape_attr(&tc.name));
    out.push_str("\">\n");
    for (k, v) in &tc.arguments {
        out.push_str("<atem:parameter name=\"");
        out.push_str(&escape_attr(k));
        out.push_str("\">");
        match v {
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Null => out.push_str("null"),
            Value::String(s) => out.push_str(&escape_text(s)),
            Value::Number(n) => out.push_str(&n.to_string()),
            Value::Array(_) | Value::Object(_) => {
                out.push_str(&escape_text(&serde_json::to_string(v).unwrap_or_default()));
            }
        }
        out.push_str("</atem:parameter>\n");
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    out
}

/// Render a full conversation into supervised/unsupervised spans for SFT translation.
///
/// Mirrors `chat_template.jinja` framing closely:
/// - Leading system message (optional instructions + `Reasoning strength: N.` + valid recipients).
/// - User, tool, developer, and assistant turns with `<|eom|>` when the next message has the same
///   role and `<|eot|>` otherwise.
pub fn render_conversation(
    system_instructions: Option<&str>,
    messages: &[ChatMessage],
    reasoning_effort: &str,
    tool_names: &[&str],
) -> Result<Vec<RenderedTurn>> {
    let strength = reasoning_effort_value(reasoning_effort)?;
    let mut sys_parts: Vec<String> = Vec::new();
    if let Some(instr) = system_instructions {
        let trimmed = instr.trim();
        if !trimmed.is_empty() {
            sys_parts.push(escape_text(trimmed));
        }
    }
    let has_strength = system_instructions
        .map(|s| s.to_ascii_lowercase().contains("reasoning strength:"))
        .unwrap_or(false);
    if !has_strength {
        sys_parts.push(format!("Reasoning strength: {strength}."));
    }
    if !tool_names.is_empty() {
        let mut recips = vec!["self", "commentary", "user"];
        for t in tool_names {
            if !recips.contains(t) {
                recips.push(t);
            }
        }
        let listed = recips
            .iter()
            .map(|r| escape_header(r))
            .collect::<Vec<_>>()
            .join(", ");
        sys_parts.push(format!("Valid recipients: {listed}."));
    }
    let mut turns = vec![RenderedTurn {
        text: format!("<|start|>system<|message|>{}<|eot|>", sys_parts.join("\n\n")),
        supervise: false,
    }];

    for (idx, msg) in messages.iter().enumerate() {
        let next_same_role = messages
            .get(idx + 1)
            .map(|m| m.role == msg.role)
            .unwrap_or(false);
        let end_token = if next_same_role { "<|eom|>" } else { "<|eot|>" };

        match msg.role.as_str() {
            "system" | "developer" => {
                turns.push(RenderedTurn {
                    text: format!(
                        "<|start|>{}<|message|>{}<|eot|>",
                        msg.role,
                        escape_text(&msg.content)
                    ),
                    supervise: false,
                });
            }
            "user" => {
                turns.push(RenderedTurn {
                    text: format!("<|start|>user<|message|>{}<|eot|>", escape_text(&msg.content)),
                    supervise: false,
                });
            }
            "tool" => {
                let name = msg
                    .tool_name
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| anyhow::anyhow!("tool message at index {idx} missing tool_name"))?;
                turns.push(RenderedTurn {
                    text: format!(
                        "<|start|>tool {}<|message|><tool_output name=\"{}\">\n{}\n</tool_output><|eot|>",
                        escape_header(name),
                        escape_attr(name),
                        escape_text(&msg.content)
                    ),
                    supervise: false,
                });
            }
            "assistant" => {
                let mut text = String::new();
                if let Some(reasoning) = msg.reasoning.as_deref().filter(|s| !s.is_empty()) {
                    text.push_str("<|start|>assistant to=self<|message|>");
                    text.push_str(&escape_text(reasoning));
                    text.push_str("<|eom|>");
                }
                if !msg.tool_calls.is_empty() {
                    if !msg.content.is_empty() {
                        text.push_str("<|start|>assistant to=commentary<|message|>");
                        text.push_str(&escape_text(&msg.content));
                        text.push_str("<|eom|>");
                    }
                    for (tc_idx, tc) in msg.tool_calls.iter().enumerate() {
                        text.push_str("<|start|>assistant to=");
                        text.push_str(&escape_header(&tc.name));
                        text.push_str("<|message|>");
                        text.push_str(&render_atem_call(tc));
                        let stop = if tc_idx + 1 == msg.tool_calls.len() {
                            end_token
                        } else {
                            "<|eom|>"
                        };
                        text.push_str(stop);
                    }
                } else if !msg.content.is_empty()
                    || msg.reasoning.as_deref().unwrap_or("").is_empty()
                {
                    let recipient = msg.recipient.as_deref().unwrap_or("user");
                    let end_turn = match recipient {
                        "user" => true,
                        "self" | "commentary" => false,
                        _ => msg.end_turn.unwrap_or(false),
                    };
                    text.push_str("<|start|>assistant to=");
                    text.push_str(&escape_header(recipient));
                    text.push_str("<|message|>");
                    text.push_str(&escape_text(&msg.content));
                    text.push_str(if end_turn { "<|eot|>" } else { "<|eom|>" });
                }
                turns.push(RenderedTurn {
                    text,
                    supervise: true,
                });
            }
            other => bail!("unsupported message role {other:?} at index {idx}"),
        }
    }

    Ok(turns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn escapes_control_sequences_and_attrs() {
        assert_eq!(escape_text("hi <|eot|> <image>"), "hi < |eot|> < image>");
        assert_eq!(escape_attr("a\"b<c>&d"), "a&quot;b&lt;c&gt;&amp;d");
        assert_eq!(escape_header("line1\nline2"), "line1 line2");
    }

    #[test]
    fn renders_reasoning_and_parallel_tool_calls() {
        let mut args1 = serde_json::Map::new();
        args1.insert("path".into(), json!("src/lib.rs"));
        let mut args2 = serde_json::Map::new();
        args2.insert("limit".into(), json!(10));
        args2.insert("verbose".into(), json!(true));
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "Inspect both".into(),
                reasoning: None,
                tool_calls: vec![],
                tool_name: None,
                recipient: None,
                end_turn: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Checking both in parallel.".into(),
                reasoning: Some("Plan two reads.".into()),
                tool_calls: vec![
                    ToolCall {
                        name: "read_file".into(),
                        arguments: args1,
                    },
                    ToolCall {
                        name: "list_dir".into(),
                        arguments: args2,
                    },
                ],
                tool_name: None,
                recipient: None,
                end_turn: None,
            },
        ];
        let rendered = render_conversation(Some("Be direct."), &msgs, "high", &["read_file", "list_dir"]).unwrap();
        assert_eq!(rendered.len(), 3);
        assert!(!rendered[0].supervise);
        assert!(rendered[0].text.contains("Reasoning strength: 256."));
        assert!(!rendered[1].supervise);
        assert!(rendered[2].supervise);
        assert!(rendered[2].text.contains("to=self<|message|>Plan two reads.<|eom|>"));
        assert!(rendered[2].text.contains("to=commentary<|message|>Checking both in parallel.<|eom|>"));
        assert!(rendered[2].text.contains("<atem:invoke name=\"read_file\">"));
        assert!(rendered[2].text.contains("<atem:invoke name=\"list_dir\">"));
        assert!(rendered[2].text.contains("<atem:parameter name=\"verbose\">true</atem:parameter>"));
        assert!(rendered[2].text.ends_with("<|eot|>"));
    }
}
