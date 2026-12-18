//! Byte-level BPE tokenizer that reads a Hugging Face `tokenizer.json`.
//!
//! Encoding runs in four stages, mirroring the `tokenizers` library:
//!
//! 1. **Added tokens** (for example `<|im_start|>`) are cut out of the input
//!    first, leftmost-longest, and map straight to their ids.
//! 2. **Pre-tokenisation** splits the remaining text into words, using the
//!    steps listed in the file (`Digits`, `ByteLevel`, or a `Sequence` of them).
//! 3. **Byte mapping** turns each word's UTF-8 bytes into printable characters
//!    with the GPT-2 table, so every possible input has a representation.
//! 4. **BPE** repeatedly merges the adjacent pair with the lowest merge rank.
//!
//! Configurations the code does not implement are rejected when the file is
//! loaded, so an unsupported tokenizer fails loudly instead of producing
//! slightly wrong ids.

pub mod pretokenize;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Mutex;

#[derive(Debug, Clone)]
enum PreStep {
    Digits {
        individual: bool,
    },
    ByteLevel {
        add_prefix_space: bool,
        use_regex: bool,
    },
}

#[derive(Debug, Clone)]
struct AddedToken {
    id: u32,
    content: String,
    special: bool,
}

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<Option<String>>,
    /// (left, right) -> (rank, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    ignore_merges: bool,
    unk_id: Option<u32>,
    added: Vec<AddedToken>,
    added_by_id: HashMap<u32, usize>,
    special_ids: HashSet<u32>,
    pre: Vec<PreStep>,
    byte_level: bool,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    prefix_ids: Vec<u32>,
    suffix_ids: Vec<u32>,
    cache: Mutex<HashMap<String, Vec<u32>>>,
}

impl Tokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let json: Value = serde_json::from_str(&text).context("parsing tokenizer.json")?;
        Self::from_json(&json)
    }

    pub fn from_json(json: &Value) -> Result<Self> {
        let model = &json["model"];
        if model["type"].as_str() != Some("BPE") {
            bail!(
                "only BPE tokenizer models are supported, found {}",
                model["type"]
            );
        }
        if model["byte_fallback"].as_bool() == Some(true) {
            bail!("byte_fallback BPE is not supported");
        }
        if model["continuing_subword_prefix"]
            .as_str()
            .is_some_and(|s| !s.is_empty())
            || model["end_of_word_suffix"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
        {
            bail!("subword prefixes/suffixes are not supported");
        }
        if !json["normalizer"].is_null() {
            bail!(
                "tokenizer normalizers are not supported: {}",
                json["normalizer"]
            );
        }

        let vocab_obj = model["vocab"]
            .as_object()
            .ok_or_else(|| anyhow!("model.vocab missing"))?;
        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        for (tok, id) in vocab_obj {
            let id = id.as_u64().ok_or_else(|| anyhow!("bad id for {tok}"))? as u32;
            vocab.insert(tok.clone(), id);
        }

        let mut merges = HashMap::new();
        for (rank, m) in model["merges"]
            .as_array()
            .unwrap_or(&Vec::new())
            .iter()
            .enumerate()
        {
            let (a, b) = match m {
                Value::String(s) => {
                    let (a, b) = s
                        .split_once(' ')
                        .ok_or_else(|| anyhow!("bad merge {s:?}"))?;
                    (a.to_string(), b.to_string())
                }
                Value::Array(p) if p.len() == 2 => (
                    p[0].as_str().unwrap_or_default().to_string(),
                    p[1].as_str().unwrap_or_default().to_string(),
                ),
                other => bail!("bad merge entry {other}"),
            };
            let ia = *vocab
                .get(&a)
                .ok_or_else(|| anyhow!("merge part {a:?} not in vocab"))?;
            let ib = *vocab
                .get(&b)
                .ok_or_else(|| anyhow!("merge part {b:?} not in vocab"))?;
            let merged = format!("{a}{b}");
            let im = *vocab
                .get(&merged)
                .ok_or_else(|| anyhow!("merge result {merged:?} not in vocab"))?;
            // The first occurrence of a pair has the lowest rank and wins.
            merges.entry((ia, ib)).or_insert((rank as u32, im));
        }

        let mut added = Vec::new();
        for t in json["added_tokens"].as_array().unwrap_or(&Vec::new()) {
            if t["lstrip"].as_bool() == Some(true)
                || t["rstrip"].as_bool() == Some(true)
                || t["single_word"].as_bool() == Some(true)
            {
                bail!("added token options lstrip/rstrip/single_word are not supported: {t}");
            }
            let content = t["content"].as_str().unwrap_or_default().to_string();
            let id = t["id"]
                .as_u64()
                .ok_or_else(|| anyhow!("added token without id"))? as u32;
            vocab.entry(content.clone()).or_insert(id);
            added.push(AddedToken {
                id,
                content,
                special: t["special"].as_bool().unwrap_or(false),
            });
        }

        let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
        let mut id_to_token = vec![None; max_id + 1];
        for (tok, &id) in &vocab {
            id_to_token[id as usize] = Some(tok.clone());
        }
        let added_by_id = added.iter().enumerate().map(|(i, t)| (t.id, i)).collect();
        let special_ids = added.iter().filter(|t| t.special).map(|t| t.id).collect();

        let mut pre = Vec::new();
        parse_pre_tokenizer(&json["pre_tokenizer"], &mut pre)?;
        let byte_level = pre.iter().any(|p| matches!(p, PreStep::ByteLevel { .. }));
        if !byte_level {
            bail!("only byte-level BPE tokenizers are supported");
        }
        match json["decoder"]["type"].as_str() {
            Some("ByteLevel") | None => {}
            Some(other) => bail!("unsupported decoder {other}"),
        }

        let (prefix_ids, suffix_ids) = parse_post_processor(&json["post_processor"])?;
        let unk_id = model["unk_token"]
            .as_str()
            .and_then(|u| vocab.get(u).copied());

        let byte_enc = pretokenize::bytes_to_unicode();
        let byte_dec = byte_enc
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();

        Ok(Tokenizer {
            vocab,
            id_to_token,
            merges,
            ignore_merges: model["ignore_merges"].as_bool().unwrap_or(false),
            unk_id,
            added,
            added_by_id,
            special_ids,
            pre,
            byte_level,
            byte_enc,
            byte_dec,
            prefix_ids,
            suffix_ids,
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }

    /// Encodes `text` into token ids. With `add_special_tokens`, the
    /// post-processor's template (for example a BOS token) is applied.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        if add_special_tokens {
            ids.extend_from_slice(&self.prefix_ids);
        }
        for (segment, added) in self.split_added(text) {
            match added {
                Some(id) => ids.push(id),
                None => self.encode_plain(segment, &mut ids)?,
            }
        }
        if add_special_tokens {
            ids.extend_from_slice(&self.suffix_ids);
        }
        Ok(ids)
    }

    /// Splits around added tokens. At each position the longest added token
    /// that starts there wins; earlier positions win over later ones.
    fn split_added<'a>(&self, text: &'a str) -> Vec<(&'a str, Option<u32>)> {
        let mut out = Vec::new();
        if self.added.is_empty() {
            out.push((text, None));
            return out;
        }
        let mut start = 0;
        let mut pos = 0;
        while pos < text.len() {
            let rest = &text[pos..];
            let best = self
                .added
                .iter()
                .filter(|t| !t.content.is_empty() && rest.starts_with(&t.content))
                .max_by_key(|t| t.content.len());
            if let Some(t) = best {
                if pos > start {
                    out.push((&text[start..pos], None));
                }
                out.push((&text[pos..pos + t.content.len()], Some(t.id)));
                pos += t.content.len();
                start = pos;
            } else {
                pos += rest.chars().next().map_or(1, char::len_utf8);
            }
        }
        if start < text.len() {
            out.push((&text[start..], None));
        }
        out
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        let mut pieces: Vec<String> = vec![text.to_string()];
        for step in &self.pre {
            let mut next = Vec::with_capacity(pieces.len());
            for piece in pieces {
                match *step {
                    PreStep::Digits { individual } => {
                        for (a, b) in pretokenize::split_digits(&piece, individual) {
                            next.push(piece[a..b].to_string());
                        }
                    }
                    PreStep::ByteLevel {
                        add_prefix_space,
                        use_regex,
                    } => {
                        let piece = if add_prefix_space && !piece.starts_with(' ') {
                            format!(" {piece}")
                        } else {
                            piece
                        };
                        if use_regex {
                            for (a, b) in pretokenize::split_gpt2(&piece) {
                                next.push(piece[a..b].to_string());
                            }
                        } else {
                            next.push(piece);
                        }
                    }
                }
            }
            pieces = next;
        }
        for piece in pieces.iter().filter(|p| !p.is_empty()) {
            let word: String = if self.byte_level {
                piece.bytes().map(|b| self.byte_enc[b as usize]).collect()
            } else {
                piece.clone()
            };
            self.bpe_word(&word, ids)?;
        }
        Ok(())
    }

    fn bpe_word(&self, word: &str, ids: &mut Vec<u32>) -> Result<()> {
        if let Some(hit) = self.cache.lock().unwrap().get(word) {
            ids.extend_from_slice(hit);
            return Ok(());
        }
        let result = self.bpe_word_uncached(word)?;
        ids.extend_from_slice(&result);
        let mut cache = self.cache.lock().unwrap();
        if cache.len() < 100_000 {
            cache.insert(word.to_string(), result);
        }
        Ok(())
    }

    fn bpe_word_uncached(&self, word: &str) -> Result<Vec<u32>> {
        if self.ignore_merges {
            if let Some(&id) = self.vocab.get(word) {
                return Ok(vec![id]);
            }
        }
        let mut symbols: Vec<u32> = Vec::with_capacity(word.len());
        let mut buf = [0u8; 4];
        for c in word.chars() {
            match self.vocab.get(c.encode_utf8(&mut buf) as &str) {
                Some(&id) => symbols.push(id),
                None => match self.unk_id {
                    Some(unk) => symbols.push(unk),
                    None => bail!("character {c:?} is not in the vocabulary"),
                },
            }
        }
        // Repeatedly merge the adjacent pair with the lowest rank (leftmost on
        // ties). Words are short, so a quadratic scan is fast enough.
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(symbols[i], symbols[i + 1])) {
                    if best.is_none_or(|(r, _, _)| rank < r) {
                        best = Some((rank, i, merged));
                    }
                }
            }
            match best {
                Some((_, i, merged)) => {
                    symbols[i] = merged;
                    symbols.remove(i + 1);
                }
                None => break,
            }
        }
        Ok(symbols)
    }

    /// Decodes ids back to text. Invalid UTF-8 (a multi-byte character split
    /// across tokens) is replaced with U+FFFD, as the reference library does.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, skip_special_tokens)).into_owned()
    }

    /// Decodes ids to raw bytes; useful for streaming, where a character may
    /// only be complete after the next token arrives.
    pub fn decode_bytes(&self, ids: &[u32], skip_special_tokens: bool) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            if skip_special_tokens && self.is_special(id) {
                continue;
            }
            if let Some(&i) = self.added_by_id.get(&id) {
                out.extend_from_slice(self.added[i].content.as_bytes());
                continue;
            }
            let Some(Some(tok)) = self.id_to_token.get(id as usize) else {
                continue;
            };
            if self.byte_level {
                for c in tok.chars() {
                    match self.byte_dec.get(&c) {
                        Some(&b) => out.push(b),
                        None => out.extend_from_slice(c.to_string().as_bytes()),
                    }
                }
            } else {
                out.extend_from_slice(tok.as_bytes());
            }
        }
        out
    }
}

fn parse_pre_tokenizer(v: &Value, out: &mut Vec<PreStep>) -> Result<()> {
    match v["type"].as_str() {
        None if v.is_null() => Ok(()),
        Some("Sequence") => {
            for p in v["pretokenizers"].as_array().unwrap_or(&Vec::new()) {
                parse_pre_tokenizer(p, out)?;
            }
            Ok(())
        }
        Some("ByteLevel") => {
            out.push(PreStep::ByteLevel {
                add_prefix_space: v["add_prefix_space"].as_bool().unwrap_or(true),
                use_regex: v["use_regex"].as_bool().unwrap_or(true),
            });
            Ok(())
        }
        Some("Digits") => {
            out.push(PreStep::Digits {
                individual: v["individual_digits"].as_bool().unwrap_or(false),
            });
            Ok(())
        }
        _ => bail!("unsupported pre-tokenizer {v}"),
    }
}

/// Returns the ids a `TemplateProcessing` post-processor adds before and after
/// a single sequence. Other processors used by byte-level models add nothing.
fn parse_post_processor(v: &Value) -> Result<(Vec<u32>, Vec<u32>)> {
    match v["type"].as_str() {
        None if v.is_null() => Ok((vec![], vec![])),
        Some("ByteLevel") => Ok((vec![], vec![])),
        Some("Sequence") => {
            let mut pre = Vec::new();
            let mut post = Vec::new();
            for p in v["processors"].as_array().unwrap_or(&Vec::new()) {
                let (a, b) = parse_post_processor(p)?;
                pre.extend(a);
                post.extend(b);
            }
            Ok((pre, post))
        }
        Some("TemplateProcessing") => {
            let specials = &v["special_tokens"];
            let mut pre = Vec::new();
            let mut post = Vec::new();
            let mut seen_seq = false;
            for item in v["single"].as_array().unwrap_or(&Vec::new()) {
                if item.get("Sequence").is_some() {
                    seen_seq = true;
                } else if let Some(st) = item.get("SpecialToken") {
                    let name = st["id"].as_str().unwrap_or_default();
                    let ids: Vec<u32> = specials[name]["ids"]
                        .as_array()
                        .ok_or_else(|| anyhow!("template token {name} has no ids"))?
                        .iter()
                        .filter_map(|x| x.as_u64().map(|x| x as u32))
                        .collect();
                    if seen_seq {
                        post.extend(ids);
                    } else {
                        pre.extend(ids);
                    }
                }
            }
            Ok((pre, post))
        }
        Some(other) => bail!("unsupported post-processor {other}"),
        None => bail!("unsupported post-processor {v}"),
    }
}
