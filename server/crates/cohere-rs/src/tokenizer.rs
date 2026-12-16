//! The decoder's SentencePiece-BPE vocabulary (`tokenizer.ggml.*`): prompt construction,
//! detokenisation (control tokens dropped, `▁` -> space, `<0xNN>` byte fallback) and a BPE
//! encoder over the merge ranks.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::load::{byte_strings, find_key, int_array, strings};
use crate::model::ModelInfo;
use crate::{sys, Error, Result};

const SPACE: &str = "\u{2581}";
/// GGUF token type of control tokens; they are never BPE output.
const CONTROL: i64 = 3;

#[derive(Debug, Clone)]
pub struct Tokenizer {
    pieces: Vec<Vec<u8>>,
    ids: HashMap<Vec<u8>, i32>,
    /// Non-control pieces only (BPE output).
    bpe_ids: HashMap<Vec<u8>, i32>,
    merges: HashMap<(Vec<u8>, Vec<u8>), usize>,
}

impl Tokenizer {
    pub(crate) unsafe fn load(g: *const sys::gguf_context) -> Result<Self> {
        let pieces = byte_strings(g, "tokenizer.ggml.tokens")?;
        let types = if find_key(g, "tokenizer.ggml.token_type").is_some() {
            int_array(g, "tokenizer.ggml.token_type")?
        } else {
            Vec::new()
        };
        let merges = if find_key(g, "tokenizer.ggml.merges").is_some() {
            strings(g, "tokenizer.ggml.merges")?
        } else {
            Vec::new()
        };
        Self::from_parts(pieces, &types, &merges)
    }

    /// Builds a tokenizer from raw pieces, their GGUF token types and `"a b"` merge rules.
    pub fn from_parts(pieces: Vec<Vec<u8>>, types: &[i64], merges: &[String]) -> Result<Self> {
        if pieces.is_empty() {
            return Err(Error::InvalidMetadata {
                key: "tokenizer.ggml.tokens".into(),
                message: "empty vocabulary".into(),
            });
        }
        let mut ids = HashMap::with_capacity(pieces.len());
        let mut bpe_ids = HashMap::with_capacity(pieces.len());
        for (i, piece) in pieces.iter().enumerate() {
            ids.entry(piece.clone()).or_insert(i as i32);
            if types.get(i).copied() != Some(CONTROL) {
                bpe_ids.entry(piece.clone()).or_insert(i as i32);
            }
        }
        let merges = merges
            .iter()
            .enumerate()
            .filter_map(|(rank, rule)| {
                let (a, b) = rule.split_once(' ')?;
                Some(((a.as_bytes().to_vec(), b.as_bytes().to_vec()), rank))
            })
            .collect();
        Ok(Self {
            pieces,
            ids,
            bpe_ids,
            merges,
        })
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    pub fn id(&self, piece: &str) -> Option<i32> {
        self.ids.get(piece.as_bytes()).copied()
    }

    pub fn piece(&self, id: i32) -> Option<&[u8]> {
        usize::try_from(id).ok().and_then(|i| self.pieces.get(i)).map(Vec::as_slice)
    }

    /// The decoder prompt from the GGUF's template, e.g. `▁ <|startofcontext|> <|startoftranscript|>
    /// <|pnc|> <|verbatim|> <|en|>`; `language` "auto" uses the auto-language token (`<|unklang|>`).
    pub fn prompt(&self, info: &ModelInfo, language: &str) -> Result<Vec<i32>> {
        let language_token = if language.is_empty() || language == "auto" {
            info.auto_language_token.clone()
        } else if info.languages.iter().any(|l| l == language) {
            format!("<|{language}|>")
        } else {
            return Err(Error::UnsupportedLanguage(language.to_owned()));
        };
        let mode = info.transcript_modes.first().map(String::as_str).unwrap_or("verbatim");
        info.prompt_template
            .iter()
            .map(|piece| {
                let piece = match piece.as_str() {
                    "<|{language}|>" => language_token.clone(),
                    "<|{transcript_mode}|>" => format!("<|{mode}|>"),
                    other => other.to_owned(),
                };
                self.id(&piece).ok_or_else(|| Error::InvalidMetadata {
                    key: "cohere_transcribe_v2.prompt_template".into(),
                    message: format!("prompt token {piece:?} not in vocabulary"),
                })
            })
            .collect()
    }

    /// Text of `ids`: control tokens (`<|...|>`, `<unk>`, `<pad>`) dropped, `▁` -> space,
    /// `<0xNN>` byte fallback, invalid UTF-8 replaced, outer spaces trimmed.
    pub fn decode(&self, ids: &[i32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(piece) = self.piece(id) else { continue };
            if piece.len() >= 4 && piece.starts_with(b"<|") && piece.ends_with(b"|>") {
                continue;
            }
            if piece == b"<unk>" || piece == b"<pad>" {
                continue;
            }
            if let Some(byte) = byte_piece(piece) {
                bytes.push(byte);
                continue;
            }
            let text = String::from_utf8_lossy(piece).replace(SPACE, " ");
            bytes.extend_from_slice(text.as_bytes());
        }
        String::from_utf8_lossy(&bytes).trim_matches(' ').to_owned()
    }

    /// SentencePiece-style BPE: spaces become `▁` (one prepended), characters are merged by
    /// rank, and pieces outside the vocabulary fall back to `<0xNN>` bytes.
    pub fn encode(&self, text: &str) -> Vec<i32> {
        if text.is_empty() {
            return Vec::new();
        }
        let normalized = format!("{SPACE}{}", text.replace(' ', SPACE));
        let mut nodes: Vec<Option<Vec<u8>>> = normalized.chars().map(|c| Some(c.to_string().into_bytes())).collect();
        let n = nodes.len();
        let mut prev: Vec<isize> = (0..n as isize).map(|i| i - 1).collect();
        let mut next: Vec<isize> = (0..n as isize).map(|i| if i + 1 < n as isize { i + 1 } else { -1 }).collect();
        let mut heap = BinaryHeap::new();
        let rank_of = |nodes: &[Option<Vec<u8>>], i: usize, j: usize| -> Option<usize> {
            let (a, b) = (nodes[i].as_ref()?, nodes[j].as_ref()?);
            self.merges.get(&(a.clone(), b.clone())).copied()
        };
        for i in 0..n.saturating_sub(1) {
            if let Some(rank) = rank_of(&nodes, i, i + 1) {
                heap.push(Reverse((rank, i)));
            }
        }
        while let Some(Reverse((rank, left))) = heap.pop() {
            let right = next[left];
            if right < 0 || nodes[left].is_none() {
                continue;
            }
            let right = right as usize;
            if rank_of(&nodes, left, right) != Some(rank) {
                continue;
            }
            let merged = [nodes[left].take().unwrap(), nodes[right].take().unwrap()].concat();
            nodes[left] = Some(merged);
            next[left] = next[right];
            if next[right] >= 0 {
                prev[next[right] as usize] = left as isize;
            }
            if prev[left] >= 0 {
                let p = prev[left] as usize;
                if let Some(rank) = rank_of(&nodes, p, left) {
                    heap.push(Reverse((rank, p)));
                }
            }
            if next[left] >= 0 {
                if let Some(rank) = rank_of(&nodes, left, next[left] as usize) {
                    heap.push(Reverse((rank, left)));
                }
            }
        }
        let mut out = Vec::new();
        let mut i = 0isize;
        while i >= 0 {
            if let Some(piece) = &nodes[i as usize] {
                match self.bpe_ids.get(piece) {
                    Some(&id) => out.push(id),
                    None => out.extend(
                        piece
                            .iter()
                            .filter_map(|byte| self.bpe_ids.get(format!("<0x{byte:02X}>").as_bytes()).copied()),
                    ),
                }
            }
            i = next[i as usize];
        }
        out
    }
}

fn byte_piece(piece: &[u8]) -> Option<u8> {
    if piece.len() == 6 && piece.starts_with(b"<0x") && piece[5] == b'>' {
        u8::from_str_radix(std::str::from_utf8(&piece[3..5]).ok()?, 16).ok()
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer() -> Tokenizer {
        let mut pieces: Vec<Vec<u8>> = [
            "<unk>",
            "<|endoftext|>",
            "<|en|>",
            "\u{2581}",
            "h",
            "e",
            "l",
            "o",
            "\u{2581}h",
        ]
        .iter()
        .map(|p| p.as_bytes().to_vec())
        .collect();
        pieces.extend(
            ["he", "ll", "\u{2581}he", "\u{2581}hell", "\u{2581}hello", "lo", "\u{2581}w"].map(|p| p.as_bytes().to_vec()),
        );
        pieces.extend((0..=255u8).map(|b| format!("<0x{b:02X}>").into_bytes()));
        let mut types = vec![1i64; pieces.len()];
        types[1] = CONTROL;
        types[2] = CONTROL;
        let merges = [
            "\u{2581} h",
            "\u{2581}h e",
            "l l",
            "\u{2581}he ll",
            "\u{2581}hell o",
            "\u{2581} w",
        ]
        .map(String::from);
        Tokenizer::from_parts(pieces, &types, &merges).unwrap()
    }

    #[test]
    fn decodes_with_byte_fallback_and_drops_control_tokens() {
        let t = tokenizer();
        let id = |p: &str| t.id(p).unwrap();
        let ids = [
            id("<|en|>"),
            id("\u{2581}hello"),
            id("\u{2581}w"),
            id("<0xC3>"),
            id("<0xA9>"),
            id("<|endoftext|>"),
        ];
        assert_eq!(t.decode(&ids), "hello wé");
        // A lone continuation byte is replaced, never emitted as invalid UTF-8.
        assert_eq!(t.decode(&[id("\u{2581}h"), id("<0xA9>")]), "h\u{FFFD}");
    }

    #[test]
    fn encodes_by_merge_rank_with_byte_fallback() {
        let t = tokenizer();
        let ids = t.encode("hello é");
        let pieces: Vec<String> = ids
            .iter()
            .map(|&i| String::from_utf8_lossy(t.piece(i).unwrap()).into_owned())
            .collect();
        assert_eq!(pieces, ["\u{2581}hello", "\u{2581}", "<0xC3>", "<0xA9>"]);
        assert_eq!(t.decode(&ids), "hello é");
        // Control tokens are never produced by BPE, even if a piece spells one.
        assert!(!t.encode("<|en|>").contains(&t.id("<|en|>").unwrap()));
    }
}
