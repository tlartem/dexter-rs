//! Data-only Qwen byte BPE for ASCII and precomposed Cyrillic desktop labels.
//! Other scripts and combining marks fail closed; general Unicode NFC is not implemented.
//! No chat-template evaluation, special-token injection or external process.

use crate::{Result, require};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs::File, io::Read, path::Path};

#[derive(Deserialize)]
struct TokenizerFile {
    model: BpeModel,
    added_tokens: Vec<AddedToken>,
}
#[derive(Deserialize)]
struct BpeModel {
    #[serde(rename = "type")]
    kind: String,
    vocab: HashMap<String, i32>,
    merges: Vec<String>,
}
#[derive(Deserialize)]
struct AddedToken {
    id: i32,
    content: String,
}

pub struct Tokenizer {
    vocab: HashMap<String, i32>,
    ranks: HashMap<(String, String), usize>,
    vision_start: i32,
    vision_end: i32,
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let mut bytes = Vec::new();
        File::open(path)?.take(12_807_983).read_to_end(&mut bytes)?;
        require(bytes.len() == 12_807_982, "wrong pinned tokenizer size")?;
        require(
            format!("{:x}", Sha256::digest(&bytes))
                == "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
            "tokenizer SHA-256 mismatch",
        )?;
        let file: TokenizerFile = serde_json::from_slice(&bytes)?;
        require(file.model.kind == "BPE", "not a BPE tokenizer")?;
        let special = |text: &str| {
            file.added_tokens
                .iter()
                .find(|t| t.content == text)
                .map(|t| t.id)
                .ok_or_else(|| crate::Error::Invalid(format!("missing {text}")))
        };
        let vision_start = special("<|vision_start|>")?;
        let vision_end = special("<|vision_end|>")?;
        let mut ranks = HashMap::new();
        for (rank, merge) in file.model.merges.iter().enumerate() {
            let (left, right) = merge
                .split_once(' ')
                .ok_or_else(|| crate::Error::Invalid("invalid merge".into()))?;
            ranks.insert((left.into(), right.into()), rank);
        }
        Ok(Self {
            vocab: file.model.vocab,
            ranks,
            vision_start,
            vision_end,
        })
    }

    pub fn vision_ids(&self) -> [i32; 2] {
        [self.vision_start, self.vision_end]
    }

    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        require(text.len() <= 4096, "text exceeds tokenizer budget")?;
        let mut ids = Vec::new();
        for piece in text_pieces(text)? {
            let mut symbols: Vec<String> = piece
                .bytes()
                .map(|b| {
                    let code = match b {
                        33..=126 | 161..=172 | 174..=255 => b as u32,
                        0..=32 => 256 + b as u32,
                        127..=160 => 162 + b as u32,
                        173 => 323,
                    };
                    char::from_u32(code)
                        .expect("Qwen byte alphabet")
                        .to_string()
                })
                .collect();
            loop {
                let candidate = symbols
                    .windows(2)
                    .enumerate()
                    .filter_map(|(i, pair)| {
                        self.ranks
                            .get(&(pair[0].clone(), pair[1].clone()))
                            .map(|rank| (*rank, i))
                    })
                    .min();
                let Some((_, i)) = candidate else { break };
                let right = symbols.remove(i + 1);
                symbols[i].push_str(&right);
            }
            for symbol in symbols {
                ids.push(
                    *self
                        .vocab
                        .get(&symbol)
                        .ok_or_else(|| crate::Error::Invalid("unknown byte BPE symbol".into()))?,
                );
            }
        }
        Ok(ids)
    }
}

/// The pinned expression restricted to ASCII/precomposed Cyrillic, preserving
/// alternation order, digit splits, optional word prefixes and whitespace lookahead.
pub fn text_pieces(text: &str) -> Result<Vec<&str>> {
    require(
        text.chars()
            .all(|c| c.is_ascii() || matches!(c, '\u{400}'..='\u{481}' | '\u{48a}'..='\u{4ff}')),
        "tokenizer supports ASCII and precomposed Cyrillic only; combining marks and other scripts are unsupported",
    )?;
    let mut pieces = Vec::new();
    // Supported non-ASCII characters are all Letters. Classify them like 'A'
    // while slicing original UTF-8 bytes for BPE; never transliterate the input.
    let chars: Vec<_> = text.chars().collect();
    let offsets: Vec<_> = text
        .char_indices()
        .map(|(i, _)| i)
        .chain([text.len()])
        .collect();
    let bytes: Vec<_> = chars
        .iter()
        .map(|&c| if c.is_ascii() { c as u8 } else { b'A' })
        .collect();
    let mut i = 0;
    while i < bytes.len() {
        let tail = &text[offsets[i]..];
        let mut length = 0;
        for contraction in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
            if tail
                .get(..contraction.len())
                .is_some_and(|s| s.eq_ignore_ascii_case(contraction))
            {
                length = contraction.len();
                break;
            }
        }
        if length == 0 {
            let prefix = usize::from(
                !bytes[i].is_ascii_alphanumeric() && !matches!(bytes[i], b'\r' | b'\n'),
            );
            let start = i + prefix;
            if start < bytes.len() && bytes[start].is_ascii_alphabetic() {
                let mut end = start + 1;
                while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
                    end += 1;
                }
                length = end - i;
            }
        }
        if length == 0 && bytes[i].is_ascii_digit() {
            length = 1;
        }
        if length == 0 {
            let prefix = usize::from(bytes[i] == b' ');
            let start = i + prefix;
            let punctuation = |b: u8| !b.is_ascii_whitespace() && !b.is_ascii_alphanumeric();
            if start < bytes.len() && punctuation(bytes[start]) {
                let mut end = start + 1;
                while end < bytes.len() && punctuation(bytes[end]) {
                    end += 1;
                }
                while end < bytes.len() && matches!(bytes[end], b'\r' | b'\n') {
                    end += 1;
                }
                length = end - i;
            }
        }
        if length == 0 && bytes[i].is_ascii_whitespace() {
            let mut end = i;
            let mut last_newline = None;
            while end < bytes.len() && bytes[end].is_ascii_whitespace() {
                end += 1;
                if matches!(bytes[end - 1], b'\r' | b'\n') {
                    last_newline = Some(end);
                }
            }
            length = if let Some(last) = last_newline {
                last - i
            } else if end < bytes.len() && end - i > 1 {
                end - i - 1
            } else {
                end - i
            };
        }
        require(length != 0, "unsupported ASCII tokenizer input")?;
        pieces.push(&text[offsets[i]..offsets[i + length]]);
        i += length;
    }
    Ok(pieces)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_split_covers_prompt_contractions_numbers_and_whitespace() {
        for (text, expected) in [
            (
                "Screen: 2000x1300. Task: Click Wi-Fi.",
                vec![
                    "Screen", ":", " ", "2", "0", "0", "0", "x", "1", "3", "0", "0", ".", " Task",
                    ":", " Click", " Wi", "-Fi", ".",
                ],
            ),
            (
                "I'll  click\n\t Wi-Fi!",
                vec!["I", "'ll", " ", " click", "\n", "\t", " Wi", "-Fi", "!"],
            ),
            ("  end  ", vec![" ", " end", "  "]),
        ] {
            assert_eq!(text_pieces(text).unwrap(), expected, "{text:?}");
        }
        assert!(text_pieces("按钮").is_err());
    }

    #[test]
    fn cyrillic_labels_split_like_qwen_without_changing_ascii() {
        assert_eq!(
            text_pieces("Click the \"Журнал\" tab 1.2").unwrap(),
            [
                "Click",
                " the",
                " \"",
                "Журнал",
                "\"",
                " tab",
                " ",
                "1",
                ".",
                "2"
            ]
        );
        assert_eq!(text_pieces("витамин D\n").unwrap(), ["витамин", " D", "\n"]);
        // NFC/other scripts remain unsupported rather than being silently mis-tokenized.
        assert!(text_pieces("е\u{308}").is_err());
    }

    #[test]
    fn bpe_uses_rank_not_longest_vocabulary_match() {
        let tokenizer = Tokenizer {
            vocab: [
                ("a".into(), 1),
                ("b".into(), 2),
                ("c".into(), 3),
                ("bc".into(), 4),
                ("ab".into(), 5),
            ]
            .into(),
            ranks: [(("b".into(), "c".into()), 0), (("a".into(), "b".into()), 1)].into(),
            vision_start: 10,
            vision_end: 11,
        };
        assert_eq!(tokenizer.encode("abc").unwrap(), [1, 4]);
    }
}
