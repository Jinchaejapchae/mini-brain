//! Pure-Rust GPT-2 Byte-Level BPE tokenizer loaded from GGUF metadata,
//! matching MiniBrain's `minibrain.bpe.gpt2_chunks` and `bytes_to_unicode` encoding.

use std::collections::HashMap;

use crate::gguf::GgufFile;

const TOK_NORMAL: i32 = 1;
const TOK_CONTROL: i32 = 3;
const TOK_UNUSED: i32 = 5;

fn build_bytes_to_unicode() -> ([String; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b as u32);
    }
    for b in 0xA1_u32..=0xAC {
        bs.push(b);
    }
    for b in 0xAE_u32..=0xFF {
        bs.push(b);
    }
    let mut cs = bs.clone();
    let mut extra = 0_u32;
    for b in 0_u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    let mut b2u: [String; 256] = std::array::from_fn(|_| String::new());
    let mut u2b = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).expect("valid GPT-2 unicode codepoint");
        b2u[b as usize] = ch.to_string();
        u2b.insert(ch, b as u8);
    }
    (b2u, u2b)
}

#[inline]
fn is_ws(ch: char) -> bool {
    matches!(
        ch as u32,
        0x09..=0x0D
            | 0x20
            | 0x85
            | 0xA0
            | 0x1680
            | 0x2000..=0x200A
            | 0x2028
            | 0x2029
            | 0x202F
            | 0x205F
            | 0x3000
    )
}

#[inline]
fn is_number(ch: char) -> bool {
    ch.is_numeric()
}

#[inline]
fn is_letter(ch: char) -> bool {
    ch.is_alphabetic() && !ch.is_numeric()
}

/// Exact pre-tokenization chunker matching `minibrain.bpe.gpt2_chunks`:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
pub fn gpt2_chunks(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut pos = 0_usize;
    let len = text.len();

    while pos < len {
        let rest = &text[pos..];
        if let Some(after_quote) = rest.strip_prefix('\'') {
            if let Some(next_ch) = after_quote.chars().next() {
                if matches!(next_ch, 's' | 't' | 'm' | 'd') {
                    out.push(&rest[..2]);
                    pos += 2;
                    continue;
                }
                if after_quote.starts_with("re")
                    || after_quote.starts_with("ve")
                    || after_quote.starts_with("ll")
                {
                    out.push(&rest[..3]);
                    pos += 3;
                    continue;
                }
            }
        }

        let start = pos;
        let q0 = if rest.starts_with(' ') && rest.len() > 1 {
            1
        } else {
            0
        };
        let c_opt = rest[q0..].chars().next();
        let q = match c_opt {
            Some(c) if is_letter(c) => {
                let mut q = q0 + c.len_utf8();
                while let Some(nc) = rest[q..].chars().next() {
                    if !is_letter(nc) {
                        break;
                    }
                    q += nc.len_utf8();
                }
                q
            }
            Some(c) if is_number(c) => {
                let mut q = q0 + c.len_utf8();
                while let Some(nc) = rest[q..].chars().next() {
                    if !is_number(nc) {
                        break;
                    }
                    q += nc.len_utf8();
                }
                q
            }
            Some(c) if !is_ws(c) => {
                let mut q = q0 + c.len_utf8();
                while let Some(nc) = rest[q..].chars().next() {
                    if is_ws(nc) || is_letter(nc) || is_number(nc) {
                        break;
                    }
                    q += nc.len_utf8();
                }
                q
            }
            _ => {
                let mut q = 0_usize;
                let mut prev_q = 0_usize;
                let mut ws_chars = 0_usize;
                while let Some(nc) = rest[q..].chars().next() {
                    if !is_ws(nc) {
                        break;
                    }
                    prev_q = q;
                    q += nc.len_utf8();
                    ws_chars += 1;
                }
                if ws_chars > 1 && q < rest.len() {
                    q = prev_q;
                }
                q
            }
        };

        out.push(&text[start..start + q]);
        pos = start + q;
    }

    out
}

pub struct Tokenizer {
    pub bos_id: u32,
    pub eos_id: u32,
    pub add_bos_default: bool,
    pub add_eos_default: bool,
    pub pre_name: String,
    byte_to_id: [u32; 256],
    token_bytes: Vec<Vec<u8>>,
    token_types: Vec<i32>,
    merge_ranks: HashMap<(u32, u32), (usize, u32)>,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let tokens = gguf.get_str_array("tokenizer.ggml.tokens")?;
        if tokens.is_empty() {
            return Err("tokenizer.ggml.tokens is empty".to_string());
        }
        let token_types = match gguf.get_i32_array("tokenizer.ggml.token_type") {
            Ok(ts) => {
                if ts.len() != tokens.len() {
                    return Err(format!(
                        "token_type length {} != tokens length {}",
                        ts.len(),
                        tokens.len()
                    ));
                }
                ts
            }
            Err(_) => vec![TOK_NORMAL; tokens.len()],
        };
        let merges = gguf
            .get_str_array("tokenizer.ggml.merges")
            .unwrap_or_default();
        let pre_name = gguf
            .get_str("tokenizer.ggml.pre")
            .unwrap_or("gpt-2")
            .to_string();
        let bos_id = gguf.get_u32("tokenizer.ggml.bos_token_id").unwrap_or(256);
        let eos_id = gguf
            .get_u32("tokenizer.ggml.eos_token_id")
            .unwrap_or(bos_id);
        let add_bos_default = gguf
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(true);
        let add_eos_default = gguf
            .get_bool("tokenizer.ggml.add_eos_token")
            .unwrap_or(false);

        let (b2u, u2b) = build_bytes_to_unicode();
        let mut token_bytes = vec![Vec::new(); tokens.len()];
        let mut str_to_id: HashMap<&str, u32> = HashMap::with_capacity(tokens.len());

        for (idx, (&tok_str, &ttype)) in tokens.iter().zip(token_types.iter()).enumerate() {
            let tid = idx as u32;
            if ttype == TOK_NORMAL {
                str_to_id.entry(tok_str).or_insert(tid);
                let mut raw = Vec::with_capacity(tok_str.len());
                let mut all_mapped = true;
                for ch in tok_str.chars() {
                    if let Some(&b) = u2b.get(&ch) {
                        raw.push(b);
                    } else {
                        all_mapped = false;
                        break;
                    }
                }
                if all_mapped {
                    token_bytes[idx] = raw;
                } else {
                    token_bytes[idx] = tok_str.as_bytes().to_vec();
                }
            }
        }

        let mut byte_to_id = [0_u32; 256];
        for b in 0..256 {
            let key = b2u[b].as_str();
            byte_to_id[b] = *str_to_id
                .get(key)
                .ok_or_else(|| format!("missing byte token for byte {b} ({key:?})"))?;
        }

        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, entry) in merges.iter().enumerate() {
            let (left, right) = entry
                .split_once(' ')
                .ok_or_else(|| format!("invalid BPE merge rule {entry:?}"))?;
            let a = *str_to_id
                .get(left)
                .ok_or_else(|| format!("merge rule {rank} unknown left token {left:?}"))?;
            let b = *str_to_id
                .get(right)
                .ok_or_else(|| format!("merge rule {rank} unknown right token {right:?}"))?;
            let combined = format!("{left}{right}");
            let nid = *str_to_id
                .get(combined.as_str())
                .ok_or_else(|| format!("merge rule {rank} unknown target token {combined:?}"))?;
            merge_ranks.insert((a, b), (rank, nid));
        }

        Ok(Self {
            bos_id,
            eos_id,
            add_bos_default,
            add_eos_default,
            pre_name,
            byte_to_id,
            token_bytes,
            token_types,
            merge_ranks,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.token_bytes.len()
    }

    fn encode_chunk(&self, chunk: &[u8]) -> Vec<u32> {
        let mut ids: Vec<u32> = chunk.iter().map(|&b| self.byte_to_id[b as usize]).collect();
        while ids.len() >= 2 {
            let mut best_pair: Option<(u32, u32)> = None;
            let mut best_rank = usize::MAX;
            let mut best_nid = 0_u32;
            for win in ids.windows(2) {
                let pair = (win[0], win[1]);
                if let Some(&(rank, nid)) = self.merge_ranks.get(&pair) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_nid = nid;
                        best_pair = Some(pair);
                    }
                }
            }
            let Some((pa, pb)) = best_pair else {
                break;
            };
            let mut next = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == pa && ids[i + 1] == pb {
                    next.push(best_nid);
                    i += 2;
                } else {
                    next.push(ids[i]);
                    i += 1;
                }
            }
            ids = next;
        }
        ids
    }

    pub fn encode(&self, text: &str, add_bos: Option<bool>, add_eos: Option<bool>) -> Vec<u32> {
        let use_bos = add_bos.unwrap_or(self.add_bos_default);
        let use_eos = add_eos.unwrap_or(self.add_eos_default);
        let mut ids = Vec::new();
        if use_bos {
            ids.push(self.bos_id);
        }
        for chunk in gpt2_chunks(text) {
            ids.extend(self.encode_chunk(chunk.as_bytes()));
        }
        if use_eos {
            ids.push(self.eos_id);
        }
        ids
    }

    pub fn token_raw_bytes(&self, id: u32) -> &[u8] {
        let idx = id as usize;
        if idx >= self.token_types.len() {
            return &[];
        }
        let tt = self.token_types[idx];
        if tt == TOK_CONTROL || tt == TOK_UNUSED {
            return &[];
        }
        &self.token_bytes[idx]
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw = Vec::new();
        for &id in ids {
            raw.extend_from_slice(self.token_raw_bytes(id));
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

/// Buffers incomplete trailing UTF-8 bytes across consecutive BPE tokens so multi-byte
/// characters (such as Korean Hangul) stream cleanly without premature U+FFFD artifacts.
#[derive(Default)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        while !self.pending.is_empty() {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let up_to = e.valid_up_to();
                    if up_to > 0 {
                        let valid = std::str::from_utf8(&self.pending[..up_to])
                            .expect("valid UTF-8 prefix");
                        out.push_str(valid);
                        self.pending.drain(..up_to);
                    }
                    match e.error_len() {
                        None => break,
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..bad_len);
                        }
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_chunker_matches_reference_cases() {
        assert_eq!(
            gpt2_chunks("Hello, world! It's tiny."),
            vec!["Hello", ",", " world", "!", " It", "'s", " tiny", "."]
        );
        assert_eq!(
            gpt2_chunks("I've you're we'll she'd he'm won't"),
            vec!["I", "'ve", " you", "'re", " we", "'ll", " she", "'d", " he", "'m", " won", "'t"]
        );
        assert_eq!(
            gpt2_chunks("안녕하세요 반갑습니다 1234!"),
            vec!["안녕하세요", " 반갑습니다", " 1234", "!"]
        );
        assert_eq!(gpt2_chunks("a   b  "), vec!["a", "  ", " b", "  "]);
    }

    #[test]
    fn utf8_stream_decoder_handles_split_hangul() {
        let text = "한글ABC";
        let bytes = text.as_bytes();
        let mut dec = Utf8StreamDecoder::new();
        assert_eq!(dec.push_bytes(&bytes[..1]), "");
        assert_eq!(dec.push_bytes(&bytes[1..2]), "");
        assert_eq!(dec.push_bytes(&bytes[2..4]), "한");
        assert_eq!(dec.push_bytes(&bytes[4..]), "글ABC");
        assert_eq!(dec.flush(), "");
    }
}
