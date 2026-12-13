//! Pure-Rust Byte-Level BPE trainer and fast token stream encoder,
//! bit-identical to `minibrain.bpe.ByteBPETokenizer` for both `legacy` and `gpt2` pre-tokenizers.

use std::collections::{BinaryHeap, HashMap, HashSet};
use std::io::Write;

use crate::tokenizer::gpt2_chunks;

pub const BOS_ID: u32 = 256;
pub const FIRST_MERGE_ID: u32 = 257;
const HEAP_REBUILD_SLACK: usize = 100_000;
const ENCODE_CACHE_MAX: usize = 1_000_000;

#[inline]
fn is_py_space(ch: char) -> bool {
    matches!(
        ch as u32,
        0x09..=0x0D
            | 0x1C..=0x1F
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

/// Exact port of Python's `CHUNK_RE = re.compile(r"\S+[ \t]*|[ \t]+|\n+")`.
pub fn legacy_chunks(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut pos = 0_usize;
    let len = text.len();

    while pos < len {
        let rest = &text[pos..];
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if !is_py_space(ch) {
            let mut q = ch.len_utf8();
            while let Some(nc) = rest[q..].chars().next() {
                if is_py_space(nc) {
                    break;
                }
                q += nc.len_utf8();
            }
            while let Some(nc) = rest[q..].chars().next() {
                if nc != ' ' && nc != '\t' {
                    break;
                }
                q += 1;
            }
            out.push(&rest[..q]);
            pos += q;
        } else if ch == ' ' || ch == '\t' {
            let mut q = 1_usize;
            while let Some(nc) = rest[q..].chars().next() {
                if nc != ' ' && nc != '\t' {
                    break;
                }
                q += 1;
            }
            out.push(&rest[..q]);
            pos += q;
        } else if ch == '\n' {
            let mut q = 1_usize;
            while rest.as_bytes().get(q) == Some(&b'\n') {
                q += 1;
            }
            out.push(&rest[..q]);
            pos += q;
        } else {
            // Standalone whitespace such as \r, \x0b, \x0c, \u{00a0} is skipped by CHUNK_RE.findall
            pos += ch.len_utf8();
        }
    }
    out
}

pub fn pretokenize<'a>(text: &'a str, pretok: &str) -> Result<Vec<&'a str>, String> {
    match pretok {
        "legacy" => Ok(legacy_chunks(text)),
        "gpt2" => Ok(gpt2_chunks(text)),
        other => Err(format!("pretok must be 'legacy' or 'gpt2', got {other:?}")),
    }
}

#[inline]
fn apply_merge_to_seq(seq: &[u32], pair: (u32, u32), new_id: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(seq.len());
    let mut i = 0;
    let n = seq.len();
    let (a, b) = pair;
    while i < n {
        if i + 1 < n && seq[i] == a && seq[i + 1] == b {
            out.push(new_id);
            i += 2;
        } else {
            out.push(seq[i]);
            i += 1;
        }
    }
    out
}

pub type MergeRule = (u32, u32, u32);

/// Train Byte-Level BPE merges bit-identically to `ByteBPETokenizer.train`.
pub fn train_bpe(
    text: &str,
    vocab_size: usize,
    min_freq: usize,
    pretok: &str,
) -> Result<Vec<MergeRule>, String> {
    if vocab_size < FIRST_MERGE_ID as usize {
        return Err(format!(
            "vocab_size must be >= {FIRST_MERGE_ID}, got {vocab_size}"
        ));
    }
    let target_merges = vocab_size - (FIRST_MERGE_ID as usize);
    let chunks = pretokenize(text, pretok)?;

    let mut chunk_counts: HashMap<&[u8], usize> = HashMap::new();
    for ch in chunks {
        let b = ch.as_bytes();
        if !b.is_empty() {
            *chunk_counts.entry(b).or_insert(0) += 1;
        }
    }

    let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(chunk_counts.len());
    let mut freqs: Vec<usize> = Vec::with_capacity(chunk_counts.len());
    for (bytes, cnt) in chunk_counts {
        seqs.push(bytes.iter().map(|&b| b as u32).collect());
        freqs.push(cnt);
    }

    let mut pair_counts: HashMap<(u32, u32), i64> = HashMap::new();
    let mut pair_to_seqs: HashMap<(u32, u32), HashSet<usize>> = HashMap::new();
    for (idx, seq) in seqs.iter().enumerate() {
        let w = freqs[idx] as i64;
        for win in seq.windows(2) {
            let pair = (win[0], win[1]);
            *pair_counts.entry(pair).or_insert(0) += w;
            pair_to_seqs.entry(pair).or_default().insert(idx);
        }
    }

    // Rust BinaryHeap is a max-heap: (cnt, a, b) picks highest count, ties broken by larger (a, b),
    // matching Python's min-heap on (-cnt, -a, -b) identically.
    let mut heap: BinaryHeap<(i64, u32, u32)> = pair_counts
        .iter()
        .filter(|(_, &cnt)| cnt > 0)
        .map(|(&(a, b), &cnt)| (cnt, a, b))
        .collect();

    let mut merges: Vec<MergeRule> = Vec::with_capacity(target_merges);
    let mut touched: HashSet<(u32, u32)> = HashSet::new();

    for step in 0..target_merges {
        let mut best: Option<((u32, u32), i64)> = None;
        while let Some(&(cnt, a, b)) = heap.peek() {
            let cand = (a, b);
            if pair_counts.get(&cand).copied().unwrap_or(0) == cnt {
                best = Some((cand, cnt));
                break;
            }
            heap.pop();
        }
        let Some((best_pair, best_freq)) = best else {
            break;
        };
        if best_freq < min_freq as i64 {
            break;
        }

        let new_id = FIRST_MERGE_ID + step as u32;
        merges.push((best_pair.0, best_pair.1, new_id));

        touched.clear();
        let affected: Vec<usize> = pair_to_seqs
            .get(&best_pair)
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();

        for idx in affected {
            let w = freqs[idx] as i64;
            {
                let old_seq = &seqs[idx];
                for win in old_seq.windows(2) {
                    let p = (win[0], win[1]);
                    if let Some(c) = pair_counts.get_mut(&p) {
                        *c -= w;
                    }
                    if let Some(set) = pair_to_seqs.get_mut(&p) {
                        set.remove(&idx);
                    }
                    touched.insert(p);
                }
            }
            let new_seq = apply_merge_to_seq(&seqs[idx], best_pair, new_id);
            for win in new_seq.windows(2) {
                let p = (win[0], win[1]);
                *pair_counts.entry(p).or_insert(0) += w;
                pair_to_seqs.entry(p).or_default().insert(idx);
                touched.insert(p);
            }
            seqs[idx] = new_seq;
        }

        for &p in &touched {
            let cnt = pair_counts.get(&p).copied().unwrap_or(0);
            if cnt > 0 {
                heap.push((cnt, p.0, p.1));
            } else {
                pair_counts.remove(&p);
                pair_to_seqs.remove(&p);
            }
        }
        if heap.len() > 2 * pair_counts.len() + HEAP_REBUILD_SLACK {
            heap = pair_counts
                .iter()
                .filter(|(_, &cnt)| cnt > 0)
                .map(|(&(a, b), &cnt)| (cnt, a, b))
                .collect();
        }
    }

    Ok(merges)
}

/// Format merges in the exact schema of `ByteBPETokenizer.to_dict()`.
pub fn format_bpe_json(merges: &[MergeRule], pretok: &str) -> String {
    let mut out = String::with_capacity(64 + merges.len() * 18);
    out.push_str("{\"bos_id\":256,\"merges\":[");
    for (i, &(a, b, nid)) in merges.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('[');
        out.push_str(&a.to_string());
        out.push(',');
        out.push_str(&b.to_string());
        out.push(',');
        out.push_str(&nid.to_string());
        out.push(']');
    }
    out.push(']');
    if pretok != "legacy" {
        out.push_str(",\"pretok\":\"");
        out.push_str(pretok);
        out.push('"');
    }
    out.push('}');
    out
}

/// Minimal zero-dependency parser for MiniBrain `bpe.json` files.
pub fn parse_bpe_json(json_str: &str) -> Result<(String, Vec<MergeRule>), String> {
    let pretok = if let Some(pos) = json_str.find("\"pretok\"") {
        let after = &json_str[pos + 8..];
        let colon = after
            .find(':')
            .ok_or_else(|| "malformed bpe.json: missing ':' after pretok".to_string())?;
        let rest = after[colon + 1..].trim_start();
        let rest = rest
            .strip_prefix('"')
            .ok_or_else(|| "malformed bpe.json: pretok value must be a string".to_string())?;
        let end = rest
            .find('"')
            .ok_or_else(|| "malformed bpe.json: unterminated pretok string".to_string())?;
        rest[..end].to_string()
    } else {
        "legacy".to_string()
    };

    if pretok != "legacy" && pretok != "gpt2" {
        return Err(format!("unsupported pretok in bpe.json: {pretok:?}"));
    }

    let mpos = json_str
        .find("\"merges\"")
        .ok_or_else(|| "malformed bpe.json: missing 'merges' key".to_string())?;
    let bytes = json_str.as_bytes();
    let mut i = mpos + 8;
    while i < bytes.len() && bytes[i] != b'[' {
        i += 1;
    }
    if i >= bytes.len() {
        return Err("malformed bpe.json: missing '[' for merges".to_string());
    }
    i += 1; // enter outer '['

    let mut merges = Vec::new();
    let skip_ws = |idx: &mut usize| {
        while *idx < bytes.len() && matches!(bytes[*idx], b' ' | b'\t' | b'\r' | b'\n') {
            *idx += 1;
        }
    };
    let read_u32 = |idx: &mut usize| -> Result<u32, String> {
        skip_ws(idx);
        let start = *idx;
        while *idx < bytes.len() && bytes[*idx].is_ascii_digit() {
            *idx += 1;
        }
        if *idx == start {
            return Err(format!(
                "malformed bpe.json: expected integer at byte {start}"
            ));
        }
        json_str[start..*idx]
            .parse::<u32>()
            .map_err(|e| format!("invalid integer in bpe.json: {e}"))
    };

    loop {
        skip_ws(&mut i);
        if i >= bytes.len() {
            return Err("malformed bpe.json: unterminated merges array".to_string());
        }
        if bytes[i] == b']' {
            break;
        }
        if bytes[i] == b',' {
            i += 1;
            continue;
        }
        if bytes[i] != b'[' {
            return Err(format!(
                "malformed bpe.json: expected '[' at byte {i}, got {:?}",
                bytes[i] as char
            ));
        }
        i += 1;
        let a = read_u32(&mut i)?;
        skip_ws(&mut i);
        if bytes.get(i) != Some(&b',') {
            return Err(format!("malformed bpe.json: expected ',' at byte {i}"));
        }
        i += 1;
        let b = read_u32(&mut i)?;
        skip_ws(&mut i);
        if bytes.get(i) != Some(&b',') {
            return Err(format!("malformed bpe.json: expected ',' at byte {i}"));
        }
        i += 1;
        let nid = read_u32(&mut i)?;
        skip_ws(&mut i);
        if bytes.get(i) != Some(&b']') {
            return Err(format!("malformed bpe.json: expected ']' at byte {i}"));
        }
        i += 1;
        merges.push((a, b, nid));
    }

    Ok((pretok, merges))
}

fn encode_chunk_with_ranks(
    chunk: &[u8],
    merge_ranks: &HashMap<(u32, u32), (usize, u32)>,
) -> Vec<u32> {
    let mut ids: Vec<u32> = chunk.iter().map(|&b| b as u32).collect();
    while ids.len() >= 2 {
        let mut best_pair: Option<(u32, u32)> = None;
        let mut best_rank = usize::MAX;
        let mut best_nid = 0_u32;
        for win in ids.windows(2) {
            let pair = (win[0], win[1]);
            if let Some(&(rank, nid)) = merge_ranks.get(&pair) {
                if rank < best_rank {
                    best_rank = rank;
                    best_nid = nid;
                    best_pair = Some(pair);
                }
            }
        }
        let Some(pair) = best_pair else {
            break;
        };
        ids = apply_merge_to_seq(&ids, pair, best_nid);
    }
    ids
}

pub struct BpeEncoder {
    pub pretok: String,
    merge_ranks: HashMap<(u32, u32), (usize, u32)>,
    token_lens: Vec<usize>,
    cache: HashMap<Vec<u8>, Vec<u32>>,
}

impl BpeEncoder {
    pub fn new(pretok: String, merges: &[(u32, u32, u32)]) -> Result<Self, String> {
        if pretok != "legacy" && pretok != "gpt2" {
            return Err(format!("unsupported pretok {pretok:?}"));
        }
        let max_id = merges
            .iter()
            .map(|&(_, _, nid)| nid as usize)
            .max()
            .unwrap_or(BOS_ID as usize)
            .max(BOS_ID as usize);
        let mut token_lens = vec![1_usize; max_id + 1];
        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, &(a, b, nid)) in merges.iter().enumerate() {
            let (ai, bi, ni) = (a as usize, b as usize, nid as usize);
            if ai >= token_lens.len() || bi >= token_lens.len() || ni >= token_lens.len() {
                return Err(format!("merge id out of bounds: ({a}, {b}) -> {nid}"));
            }
            token_lens[ni] = token_lens[ai] + token_lens[bi];
            merge_ranks.insert((a, b), (rank, nid));
        }
        Ok(Self {
            pretok,
            merge_ranks,
            token_lens,
            cache: HashMap::new(),
        })
    }

    #[inline]
    pub fn token_byte_len(&self, id: u32) -> usize {
        self.token_lens.get(id as usize).copied().unwrap_or(1)
    }

    pub fn encode_chunk_uncached(&self, chunk: &[u8]) -> Vec<u32> {
        encode_chunk_with_ranks(chunk, &self.merge_ranks)
    }

    pub fn encode_into_writer<W: Write>(
        &mut self,
        text: &str,
        add_bos: bool,
        add_eos: bool,
        writer: &mut W,
        first_token: &mut Option<u32>,
    ) -> Result<(usize, usize), String> {
        let mut n_tokens = 0_usize;
        let mut total_bytes = 0_usize;

        let token_lens = &self.token_lens;
        let pretok = &self.pretok;
        let merge_ranks = &self.merge_ranks;
        let cache = &mut self.cache;

        let mut emit = |tid: u32, w: &mut W| -> Result<(), String> {
            if first_token.is_none() {
                *first_token = Some(tid);
            }
            w.write_all(&tid.to_le_bytes())
                .map_err(|e| format!("failed writing token id: {e}"))?;
            n_tokens += 1;
            total_bytes += token_lens.get(tid as usize).copied().unwrap_or(1);
            Ok(())
        };

        if add_bos {
            emit(BOS_ID, writer)?;
        }

        let chunks = pretokenize(text, pretok)?;
        for ch in chunks {
            let cb = ch.as_bytes();
            if let Some(cached) = cache.get(cb) {
                for &tid in cached {
                    emit(tid, writer)?;
                }
            } else {
                let encoded = encode_chunk_with_ranks(cb, merge_ranks);
                for &tid in &encoded {
                    emit(tid, writer)?;
                }
                if cache.len() < ENCODE_CACHE_MAX {
                    cache.insert(cb.to_vec(), encoded);
                }
            }
        }

        if add_eos {
            emit(BOS_ID, writer)?;
        }

        Ok((n_tokens, total_bytes))
    }

    /// Encode length-prefixed `<u32 byte_len><utf8_bytes>` documents (BOS prepended per doc,
    /// matching `data_prep._encode_stream_compact`) directly into little-endian u32 token stream.
    pub fn encode_framed_docs<W: Write>(
        &mut self,
        framed: &[u8],
        writer: &mut W,
    ) -> Result<(usize, usize), String> {
        let mut pos = 0_usize;
        let mut total_tokens = 0_usize;
        let mut total_bytes = 0_usize;
        let mut first_token: Option<u32> = None;

        while pos < framed.len() {
            if pos + 4 > framed.len() {
                return Err("truncated document length prefix in framed docs".to_string());
            }
            let dlen = u32::from_le_bytes([
                framed[pos],
                framed[pos + 1],
                framed[pos + 2],
                framed[pos + 3],
            ]) as usize;
            pos += 4;
            if pos + dlen > framed.len() {
                return Err(format!(
                    "truncated document payload of {dlen} bytes at offset {pos}"
                ));
            }
            let doc = std::str::from_utf8(&framed[pos..pos + dlen])
                .map_err(|e| format!("invalid UTF-8 in framed doc at offset {pos}: {e}"))?;
            pos += dlen;
            let (nt, nb) = self.encode_into_writer(doc, true, false, writer, &mut first_token)?;
            total_tokens += nt;
            total_bytes += nb;
        }

        if let Some(ft) = first_token {
            total_bytes = total_bytes.saturating_sub(self.token_byte_len(ft));
        }

        Ok((total_tokens, total_bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_chunker_matches_python_regex() {
        assert_eq!(
            legacy_chunks("Hello, world!  \t\n\nNext line"),
            vec!["Hello, ", "world!  \t", "\n\n", "Next ", "line"]
        );
        assert_eq!(
            legacy_chunks("a\rb\x0bc\x0cd\u{00a0}e\u{3000}f"),
            vec!["a", "b", "c", "d", "e", "f"]
        );
        assert_eq!(legacy_chunks("\r\n\t  x"), vec!["\n", "\t  ", "x"]);
        assert_eq!(
            legacy_chunks("한글  테스트\t\t끝\n"),
            vec!["한글  ", "테스트\t\t", "끝", "\n"]
        );
    }

    #[test]
    fn bpe_train_json_roundtrip_and_framed_encode() {
        let corpus = "작은 모델이 손실을 줄인다. Tiny model lowers loss!\n".repeat(12);
        let merges = train_bpe(&corpus, 310, 2, "gpt2").unwrap();
        assert!(!merges.is_empty());
        let json = format_bpe_json(&merges, "gpt2");
        let (pretok, parsed) = parse_bpe_json(&json).unwrap();
        assert_eq!(pretok, "gpt2");
        assert_eq!(parsed, merges);

        let mut enc = BpeEncoder::new(pretok, &parsed).unwrap();
        let docs = ["작은 모델이", "Tiny model!"];
        let mut framed = Vec::new();
        for d in docs {
            framed.extend_from_slice(&(d.len() as u32).to_le_bytes());
            framed.extend_from_slice(d.as_bytes());
        }
        let mut out_bin = Vec::new();
        let (nt, target_bytes) = enc.encode_framed_docs(&framed, &mut out_bin).unwrap();
        assert_eq!(out_bin.len(), nt * 4);
        // target_bytes = (BOS + doc1 + BOS + doc2) - first BOS(1) = doc1.len + 1 + doc2.len
        assert_eq!(target_bytes, docs[0].len() + 1 + docs[1].len());
    }
}
