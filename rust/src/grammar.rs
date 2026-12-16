//! Zero-dependency GBNF (GGML BNF) parser and incremental UTF-8 token-masking engine.
//!
//! Supports the standard llama.cpp GBNF subset needed for structured JSON output:
//! - Rules: `name ::= expr` (entry rule is `root`)
//! - Alternatives `|`, sequences, grouping `( ... )`, and quantifiers `*`, `+`, `?`
//! - String literals `"..."` with escapes (`\"`, `\\`, `\n`, `\r`, `\t`, `\xNN`, `\uXXXX`)
//! - Character classes `[a-z0-9_]` and negated classes `[^"\\\x00-\x1F]`
//! - `# ...` line comments
//!
//! Matching tracks a deduplicated set of active PDA stacks with tail-call elimination
//! (so right-recursive quantifiers run in O(1) stack depth) and validates partial
//! multi-byte UTF-8 prefixes (RFC 3629) against reachable code-point ranges so BPE
//! tokens that split Korean/Unicode characters work cleanly.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::tokenizer::Tokenizer;

const MAX_UNICODE: u32 = 0x10_FFFF;
const MAX_STACKS: usize = 2048;

#[derive(Debug, Clone, PartialEq, Eq)]
struct CharClass {
    negated: bool,
    /// Sorted, merged, inclusive Unicode scalar ranges within `0..=MAX_UNICODE`.
    ranges: Vec<(u32, u32)>,
}

impl CharClass {
    fn from_ranges(negated: bool, mut raw: Vec<(u32, u32)>) -> Self {
        raw.sort_unstable_by_key(|&(lo, hi)| (lo, hi));
        let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(raw.len());
        for (lo, hi) in raw {
            let lo = lo.min(MAX_UNICODE);
            let hi = hi.min(MAX_UNICODE);
            if lo > hi {
                continue;
            }
            if let Some(last) = ranges.last_mut() {
                if lo <= last.1.saturating_add(1) {
                    last.1 = last.1.max(hi);
                    continue;
                }
            }
            ranges.push((lo, hi));
        }
        Self { negated, ranges }
    }

    fn single(cp: u32) -> Self {
        Self::from_ranges(false, vec![(cp, cp)])
    }

    fn matches(&self, cp: u32) -> bool {
        let hit = self
            .ranges
            .binary_search_by(|&(lo, hi)| {
                if cp < lo {
                    std::cmp::Ordering::Greater
                } else if cp > hi {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .is_ok();
        if self.negated {
            !hit
        } else {
            hit
        }
    }

    fn overlaps_range(&self, lo: u32, hi: u32) -> bool {
        if lo > hi {
            return false;
        }
        if !self.negated {
            return self.ranges.iter().any(|&(a, b)| a <= hi && b >= lo);
        }
        let mut cursor = lo;
        for &(a, b) in &self.ranges {
            if b < cursor {
                continue;
            }
            if a > cursor {
                return true;
            }
            if b >= hi {
                return false;
            }
            cursor = b + 1;
        }
        cursor <= hi
    }
}

#[derive(Debug, Clone)]
enum Atom {
    Char(CharClass),
    Rule(usize),
}

/// Compiled GBNF grammar ready to spawn incremental [`GrammarState`] trackers.
#[derive(Debug, Clone)]
pub struct Grammar {
    rules: Vec<Vec<Vec<Atom>>>,
    root_id: usize,
}

impl Grammar {
    /// Parse and validate a GBNF grammar string (must define a `root` rule with no left recursion).
    pub fn parse(src: &str) -> Result<Arc<Self>, String> {
        let mut p = Parser::new(src);
        p.parse_all()
    }

    /// Create an initial matcher state at the start of `root`.
    pub fn start(self: &Arc<Self>) -> GrammarState {
        let mut initial = Vec::new();
        for alt_id in 0..self.rules[self.root_id].len() {
            initial.push(vec![(self.root_id, alt_id, 0)]);
        }
        let stacks = expand_stacks(self, initial);
        GrammarState {
            grammar: Arc::clone(self),
            stacks,
            partial_utf8: Vec::new(),
        }
    }

    /// Convenience helper: return `true` if `text` is a complete match for `root`.
    pub fn matches_full(self: &Arc<Self>, text: &str) -> bool {
        let mut st = self.start();
        st.advance_bytes(text.as_bytes()).is_ok() && st.can_accept_eof()
    }
}

type Frame = (usize, usize, usize); // (rule_id, alt_id, atom_idx)

fn expand_stacks(grammar: &Grammar, seeds: Vec<Vec<Frame>>) -> Vec<Vec<Frame>> {
    let mut work = seeds;
    let mut out = Vec::new();
    let mut seen: HashSet<Vec<Frame>> = HashSet::new();
    while let Some(mut stack) = work.pop() {
        let Some(&(rule_id, alt_id, atom_idx)) = stack.last() else {
            if seen.insert(stack.clone()) {
                out.push(stack);
                if out.len() >= MAX_STACKS {
                    break;
                }
            }
            continue;
        };
        let alt = &grammar.rules[rule_id][alt_id];
        if atom_idx >= alt.len() {
            stack.pop();
            work.push(stack);
            continue;
        }
        match &alt[atom_idx] {
            Atom::Char(_) => {
                if seen.insert(stack.clone()) {
                    out.push(stack);
                    if out.len() >= MAX_STACKS {
                        break;
                    }
                }
            }
            Atom::Rule(callee) => {
                // Tail-call elimination: advance or drop caller before pushing callee.
                stack.pop();
                if atom_idx + 1 < alt.len() {
                    stack.push((rule_id, alt_id, atom_idx + 1));
                }
                for child_alt in 0..grammar.rules[*callee].len() {
                    let mut next = stack.clone();
                    next.push((*callee, child_alt, 0));
                    work.push(next);
                }
            }
        }
    }
    out
}

enum Utf8Step {
    Invalid,
    Incomplete(u32, u32),
    Complete(u32),
}

fn classify_utf8_prefix(buf: &[u8]) -> Utf8Step {
    match buf {
        [b0] => match *b0 {
            0x00..=0x7F => Utf8Step::Complete(*b0 as u32),
            0xC2..=0xDF => {
                let p = (*b0 & 0x1F) as u32;
                Utf8Step::Incomplete(p << 6, (p << 6) | 0x3F)
            }
            0xE0 => Utf8Step::Incomplete(0x0800, 0x0FFF),
            0xE1..=0xEC | 0xEE..=0xEF => {
                let p = (*b0 & 0x0F) as u32;
                Utf8Step::Incomplete(p << 12, (p << 12) | 0x0FFF)
            }
            0xED => Utf8Step::Incomplete(0xD000, 0xD7FF),
            0xF0 => Utf8Step::Incomplete(0x1_0000, 0x3_FFFF),
            0xF1..=0xF3 => {
                let p = (*b0 & 0x07) as u32;
                Utf8Step::Incomplete(p << 18, (p << 18) | 0x3_FFFF)
            }
            0xF4 => Utf8Step::Incomplete(0x10_0000, 0x10_FFFF),
            _ => Utf8Step::Invalid,
        },
        [b0, b1] => {
            if !matches!(*b1, 0x80..=0xBF)
                || (*b0 == 0xE0 && *b1 < 0xA0)
                || (*b0 == 0xED && *b1 > 0x9F)
                || (*b0 == 0xF0 && *b1 < 0x90)
                || (*b0 == 0xF4 && *b1 > 0x8F)
            {
                return Utf8Step::Invalid;
            }
            if *b0 <= 0xDF {
                Utf8Step::Complete((((*b0 & 0x1F) as u32) << 6) | ((*b1 & 0x3F) as u32))
            } else if *b0 <= 0xEF {
                let base = (((*b0 & 0x0F) as u32) << 12) | (((*b1 & 0x3F) as u32) << 6);
                Utf8Step::Incomplete(base, base | 0x3F)
            } else {
                let base = (((*b0 & 0x07) as u32) << 18) | (((*b1 & 0x3F) as u32) << 12);
                Utf8Step::Incomplete(base, base | 0x0FFF)
            }
        }
        [b0, b1, b2] => {
            if !matches!(*b2, 0x80..=0xBF) {
                return Utf8Step::Invalid;
            }
            if *b0 <= 0xEF {
                Utf8Step::Complete(
                    (((*b0 & 0x0F) as u32) << 12)
                        | (((*b1 & 0x3F) as u32) << 6)
                        | ((*b2 & 0x3F) as u32),
                )
            } else {
                let base = (((*b0 & 0x07) as u32) << 18)
                    | (((*b1 & 0x3F) as u32) << 12)
                    | (((*b2 & 0x3F) as u32) << 6);
                Utf8Step::Incomplete(base, base | 0x3F)
            }
        }
        [b0, b1, b2, b3] => {
            if !matches!(*b3, 0x80..=0xBF) {
                return Utf8Step::Invalid;
            }
            Utf8Step::Complete(
                (((*b0 & 0x07) as u32) << 18)
                    | (((*b1 & 0x3F) as u32) << 12)
                    | (((*b2 & 0x3F) as u32) << 6)
                    | ((*b3 & 0x3F) as u32),
            )
        }
        _ => Utf8Step::Invalid,
    }
}

/// Incremental state for matching a token stream against a compiled [`Grammar`].
#[derive(Debug, Clone)]
pub struct GrammarState {
    grammar: Arc<Grammar>,
    stacks: Vec<Vec<Frame>>,
    partial_utf8: Vec<u8>,
}

impl GrammarState {
    /// Returns `true` if `root` can validly terminate right here (EOS is permitted).
    pub fn can_accept_eof(&self) -> bool {
        self.partial_utf8.is_empty() && self.stacks.iter().any(Vec::is_empty)
    }

    /// Returns `true` if `root` is complete and no further bytes can match.
    pub fn is_done(&self) -> bool {
        self.partial_utf8.is_empty()
            && !self.stacks.is_empty()
            && self.stacks.iter().all(Vec::is_empty)
    }

    fn any_char_matches(&self, cp: u32) -> bool {
        self.stacks.iter().any(|st| {
            let Some(&(r, a, i)) = st.last() else {
                return false;
            };
            matches!(&self.grammar.rules[r][a][i], Atom::Char(cc) if cc.matches(cp))
        })
    }

    fn any_char_overlaps(&self, lo: u32, hi: u32) -> bool {
        self.stacks.iter().any(|st| {
            let Some(&(r, a, i)) = st.last() else {
                return false;
            };
            matches!(&self.grammar.rules[r][a][i], Atom::Char(cc) if cc.overlaps_range(lo, hi))
        })
    }

    fn step_codepoint(&mut self, cp: u32) -> bool {
        let mut next_seeds = Vec::new();
        for mut st in std::mem::take(&mut self.stacks) {
            let Some(&(r, a, i)) = st.last() else {
                continue;
            };
            let matched = matches!(&self.grammar.rules[r][a][i], Atom::Char(cc) if cc.matches(cp));
            if matched {
                st.pop();
                if i + 1 < self.grammar.rules[r][a].len() {
                    st.push((r, a, i + 1));
                }
                next_seeds.push(st);
            }
        }
        self.stacks = expand_stacks(&self.grammar, next_seeds);
        !self.stacks.is_empty()
    }

    fn try_push_byte(&mut self, byte: u8) -> bool {
        let mut buf = [0_u8; 4];
        let n = self.partial_utf8.len();
        if n >= 4 {
            return false;
        }
        buf[..n].copy_from_slice(&self.partial_utf8);
        buf[n] = byte;
        match classify_utf8_prefix(&buf[..=n]) {
            Utf8Step::Invalid => false,
            Utf8Step::Incomplete(lo, hi) => {
                if self.any_char_overlaps(lo, hi) {
                    self.partial_utf8.push(byte);
                    true
                } else {
                    false
                }
            }
            Utf8Step::Complete(cp) => {
                self.partial_utf8.clear();
                self.step_codepoint(cp)
            }
        }
    }

    /// Returns `true` if appending `bytes` keeps the grammar in a valid prefix/complete state.
    pub fn accepts_bytes(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let mut probe = self.clone();
        for &b in bytes {
            if !probe.try_push_byte(b) {
                return false;
            }
        }
        true
    }

    /// Advance the matcher state by `bytes`, returning `Err` if rejected.
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let mut next = self.clone();
        for &b in bytes {
            if !next.try_push_byte(b) {
                return Err(format!("grammar rejected byte 0x{b:02x}"));
            }
        }
        *self = next;
        Ok(())
    }

    fn allowed_first_bytes(&self) -> [bool; 256] {
        let mut allowed = [false; 256];
        let n = self.partial_utf8.len();
        if n >= 4 {
            return allowed;
        }
        let mut buf = [0_u8; 4];
        buf[..n].copy_from_slice(&self.partial_utf8);
        for (b, slot) in allowed.iter_mut().enumerate() {
            buf[n] = b as u8;
            *slot = match classify_utf8_prefix(&buf[..=n]) {
                Utf8Step::Invalid => false,
                Utf8Step::Incomplete(lo, hi) => self.any_char_overlaps(lo, hi),
                Utf8Step::Complete(cp) => self.any_char_matches(cp),
            };
        }
        allowed
    }

    /// Set disallowed token logits to `-inf`. Returns `Err` if no token remains valid.
    pub fn mask_logits(
        &self,
        logits: &mut [f32],
        tok: &Tokenizer,
        eos_id: Option<u32>,
    ) -> Result<(), String> {
        let allow_eof = self.can_accept_eof();
        let first_ok = self.allowed_first_bytes();
        let vocab = logits.len().min(tok.vocab_size());
        let mut allowed_count = 0_usize;

        for (idx, logit) in logits.iter_mut().enumerate().take(vocab) {
            let id = idx as u32;
            if Some(id) == eos_id {
                if allow_eof {
                    allowed_count += 1;
                } else {
                    *logit = f32::NEG_INFINITY;
                }
                continue;
            }
            if !logit.is_finite() {
                *logit = f32::NEG_INFINITY;
                continue;
            }
            let bytes = tok.token_raw_bytes(id);
            let ok = if let Some(&b0) = bytes.first() {
                if !first_ok[b0 as usize] {
                    false
                } else if bytes.len() == 1 {
                    true
                } else {
                    self.accepts_bytes(bytes)
                }
            } else {
                false
            };
            if ok {
                allowed_count += 1;
            } else {
                *logit = f32::NEG_INFINITY;
            }
        }
        for logit in logits.iter_mut().skip(vocab) {
            *logit = f32::NEG_INFINITY;
        }

        if allowed_count == 0 {
            Err("grammar rejected every token in vocabulary".to_string())
        } else {
            Ok(())
        }
    }
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    names: HashMap<String, usize>,
    rules: Vec<Option<Vec<Vec<Atom>>>>,
    rule_names: Vec<String>,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            names: HashMap::new(),
            rules: Vec::new(),
            rule_names: Vec::new(),
        }
    }

    fn intern_rule(&mut self, name: &str) -> usize {
        if let Some(&id) = self.names.get(name) {
            return id;
        }
        let id = self.rules.len();
        self.names.insert(name.to_string(), id);
        self.rules.push(None);
        self.rule_names.push(name.to_string());
        id
    }

    fn alloc_aux(&mut self, alts: Vec<Vec<Atom>>) -> usize {
        let id = self.rules.len();
        self.rules.push(Some(alts));
        self.rule_names.push(format!("__aux_{id}"));
        id
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else if b == b'#' {
                while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn is_ident_byte(b: u8) -> bool {
        b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
    }

    fn peek_rule_header(&self) -> bool {
        let mut i = self.pos;
        if i >= self.bytes.len() || !Self::is_ident_byte(self.bytes[i]) {
            return false;
        }
        while i < self.bytes.len() && Self::is_ident_byte(self.bytes[i]) {
            i += 1;
        }
        while i < self.bytes.len() && matches!(self.bytes[i], b' ' | b'\t') {
            i += 1;
        }
        self.bytes.get(i..i + 3) == Some(b"::=")
    }

    fn parse_ident(&mut self) -> Result<String, String> {
        let start = self.pos;
        while self.pos < self.bytes.len() && Self::is_ident_byte(self.bytes[self.pos]) {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(format!("expected rule identifier at byte {}", self.pos));
        }
        Ok(self.src[start..self.pos].to_string())
    }

    fn next_char(&mut self) -> Option<char> {
        let ch = self.src[self.pos..].chars().next()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn parse_hex(&mut self, digits: usize) -> Result<u32, String> {
        if self.pos + digits > self.bytes.len() {
            return Err(format!("truncated hex escape at byte {}", self.pos));
        }
        let s = &self.src[self.pos..self.pos + digits];
        let val = u32::from_str_radix(s, 16)
            .map_err(|_| format!("invalid hex escape '{s}' at byte {}", self.pos))?;
        self.pos += digits;
        if val > MAX_UNICODE {
            return Err(format!("code point 0x{val:X} out of Unicode range"));
        }
        Ok(val)
    }

    fn parse_escaped(&mut self) -> Result<u32, String> {
        let ch = self
            .next_char()
            .ok_or_else(|| "unexpected EOF in escape sequence".to_string())?;
        match ch {
            'n' => Ok(b'\n' as u32),
            'r' => Ok(b'\r' as u32),
            't' => Ok(b'\t' as u32),
            'x' => self.parse_hex(2),
            'u' => self.parse_hex(4),
            '\\' | '"' | '\'' | ']' | '[' | '-' => Ok(ch as u32),
            other => Ok(other as u32),
        }
    }

    fn parse_string(&mut self) -> Result<Vec<Atom>, String> {
        self.pos += 1; // opening '"'
        let mut atoms = Vec::new();
        while let Some(ch) = self.next_char() {
            match ch {
                '"' => return Ok(atoms),
                '\\' => atoms.push(Atom::Char(CharClass::single(self.parse_escaped()?))),
                other => atoms.push(Atom::Char(CharClass::single(other as u32))),
            }
        }
        Err("unterminated string literal in grammar".to_string())
    }

    fn parse_class_cp(&mut self) -> Result<u32, String> {
        let ch = self
            .next_char()
            .ok_or_else(|| "unterminated character class in grammar".to_string())?;
        if ch == '\\' {
            self.parse_escaped()
        } else {
            Ok(ch as u32)
        }
    }

    fn parse_char_class(&mut self) -> Result<Atom, String> {
        self.pos += 1; // opening '['
        let negated = if self.bytes.get(self.pos) == Some(&b'^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut ranges = Vec::new();
        while self.pos < self.bytes.len() {
            if self.bytes[self.pos] == b']' && !ranges.is_empty() {
                self.pos += 1;
                return Ok(Atom::Char(CharClass::from_ranges(negated, ranges)));
            }
            let lo = self.parse_class_cp()?;
            if self.bytes.get(self.pos) == Some(&b'-')
                && self.bytes.get(self.pos + 1) != Some(&b']')
            {
                self.pos += 1;
                let hi = self.parse_class_cp()?;
                if hi < lo {
                    return Err(format!("inverted char range 0x{lo:X}-0x{hi:X}"));
                }
                ranges.push((lo, hi));
            } else {
                ranges.push((lo, lo));
            }
        }
        Err("unterminated character class in grammar".to_string())
    }

    fn parse_expr(&mut self, in_group: bool) -> Result<Vec<Vec<Atom>>, String> {
        let mut alts = Vec::new();
        alts.push(self.parse_seq(in_group)?);
        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) == Some(&b'|') {
                self.pos += 1;
                alts.push(self.parse_seq(in_group)?);
            } else {
                break;
            }
        }
        Ok(alts)
    }

    fn parse_seq(&mut self, in_group: bool) -> Result<Vec<Atom>, String> {
        let mut seq = Vec::new();
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                break;
            }
            let b = self.bytes[self.pos];
            if b == b'|' || (in_group && b == b')') {
                break;
            }
            if !in_group && self.peek_rule_header() {
                break;
            }
            let mut unit: Vec<Atom> = match b {
                b'"' => self.parse_string()?,
                b'[' => vec![self.parse_char_class()?],
                b'(' => {
                    self.pos += 1;
                    let inner = self.parse_expr(true)?;
                    self.skip_ws();
                    if self.bytes.get(self.pos) != Some(&b')') {
                        return Err(format!("expected ')' at byte {}", self.pos));
                    }
                    self.pos += 1;
                    if inner.len() == 1 {
                        inner.into_iter().next().unwrap_or_default()
                    } else {
                        vec![Atom::Rule(self.alloc_aux(inner))]
                    }
                }
                _ if Self::is_ident_byte(b) => {
                    let name = self.parse_ident()?;
                    vec![Atom::Rule(self.intern_rule(&name))]
                }
                _ => {
                    return Err(format!(
                        "unexpected character {:?} at byte {}",
                        self.src[self.pos..].chars().next(),
                        self.pos
                    ));
                }
            };
            while let Some(&q) = self.bytes.get(self.pos) {
                match q {
                    b'?' => {
                        self.pos += 1;
                        let id = self.alloc_aux(vec![unit, Vec::new()]);
                        unit = vec![Atom::Rule(id)];
                    }
                    b'*' => {
                        self.pos += 1;
                        let id = self.rules.len();
                        self.rules.push(None);
                        self.rule_names.push(format!("__star_{id}"));
                        let mut rec = unit;
                        rec.push(Atom::Rule(id));
                        self.rules[id] = Some(vec![rec, Vec::new()]);
                        unit = vec![Atom::Rule(id)];
                    }
                    b'+' => {
                        self.pos += 1;
                        let id = self.rules.len();
                        self.rules.push(None);
                        self.rule_names.push(format!("__plus_{id}"));
                        let mut rec = unit.clone();
                        rec.push(Atom::Rule(id));
                        self.rules[id] = Some(vec![rec, unit]);
                        unit = vec![Atom::Rule(id)];
                    }
                    _ => break,
                }
            }
            seq.extend(unit);
        }
        Ok(seq)
    }

    fn parse_all(&mut self) -> Result<Arc<Grammar>, String> {
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                break;
            }
            let name = self.parse_ident()?;
            while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\t') {
                self.pos += 1;
            }
            if self.bytes.get(self.pos..self.pos + 3) != Some(b"::=") {
                return Err(format!(
                    "expected '::=' after rule '{name}' at byte {}",
                    self.pos
                ));
            }
            self.pos += 3;
            let alts = self.parse_expr(false)?;
            let id = self.intern_rule(&name);
            if self.rules[id].is_some() {
                return Err(format!("duplicate rule definition '{name}'"));
            }
            self.rules[id] = Some(alts);
        }

        let Some(&root_id) = self.names.get("root") else {
            return Err("grammar must define a 'root' rule".to_string());
        };
        let mut compiled = Vec::with_capacity(self.rules.len());
        for (id, body) in self.rules.iter().enumerate() {
            let Some(alts) = body else {
                return Err(format!("undefined rule '{}'", self.rule_names[id]));
            };
            compiled.push(alts.clone());
        }
        check_no_left_recursion(&compiled, &self.rule_names)?;
        Ok(Arc::new(Grammar {
            rules: compiled,
            root_id,
        }))
    }
}

fn check_no_left_recursion(rules: &[Vec<Vec<Atom>>], names: &[String]) -> Result<(), String> {
    let n = rules.len();
    let mut nullable = vec![false; n];
    loop {
        let mut changed = false;
        for r in 0..n {
            if nullable[r] {
                continue;
            }
            let is_null = rules[r].iter().any(|alt| {
                alt.iter()
                    .all(|a| matches!(a, Atom::Rule(c) if nullable[*c]))
            });
            if is_null {
                nullable[r] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n];
    for r in 0..n {
        for alt in &rules[r] {
            for atom in alt {
                match atom {
                    Atom::Char(_) => break,
                    Atom::Rule(c) => {
                        edges[r].push(*c);
                        if !nullable[*c] {
                            break;
                        }
                    }
                }
            }
        }
    }

    fn dfs(
        u: usize,
        edges: &[Vec<usize>],
        color: &mut [u8],
        names: &[String],
    ) -> Result<(), String> {
        color[u] = 1;
        for &v in &edges[u] {
            if color[v] == 1 {
                return Err(format!("left-recursive grammar rule '{}'", names[v]));
            }
            if color[v] == 0 {
                dfs(v, edges, color, names)?;
            }
        }
        color[u] = 2;
        Ok(())
    }

    let mut color = vec![0_u8; n];
    for r in 0..n {
        if color[r] == 0 {
            dfs(r, &edges, &mut color, names)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_matches_json_with_split_korean_utf8_bytes() {
        let g = Grammar::parse(
            r#"
            # simple JSON object
            root ::= "{" "\"msg\":" string ",\"ok\":" bool "}"
            bool ::= "true" | "false"
            string ::= "\"" char+ "\""
            char ::= [^"\\\x00-\x1F] | "\\" ["\\/bfnrt]
            "#,
        )
        .unwrap();

        let sample = "{\"msg\":\"한글 계획 \\\"1번\\\"\",\"ok\":true}";
        assert!(g.matches_full(sample));
        assert!(!g.matches_full("{\"msg\":\"\",\"ok\":true}"));
        assert!(!g.matches_full("{\"msg\":\"ok\",\"ok\":maybe}"));
        assert!(!g.matches_full("{\"msg\":\"ok\",\"ok\":true}extra"));

        // Feed one raw UTF-8 byte at a time (simulating split BPE tokens).
        let mut st = g.start();
        for (idx, &b) in sample.as_bytes().iter().enumerate() {
            assert!(!st.can_accept_eof(), "unexpected eof at byte {idx}");
            assert!(st.accepts_bytes(&[b]), "rejected byte {idx} (0x{b:02x})");
            st.advance_bytes(&[b]).unwrap();
        }
        assert!(st.can_accept_eof());
        assert!(st.is_done());

        // Stray Hangul lead byte must be rejected where only '{' is allowed.
        let fresh = g.start();
        assert!(!fresh.accepts_bytes(&[0xED]));
        assert!(fresh.accepts_bytes(b"{"));
        // Invalid surrogate / overlong bytes must be rejected inside a string.
        let mut in_str = g.start();
        in_str.advance_bytes(b"{\"msg\":\"").unwrap();
        assert!(in_str.accepts_bytes(&[0xED]));
        assert!(in_str.accepts_bytes(&[0xED, 0x95, 0x9C])); // '한'
        assert!(!in_str.accepts_bytes(&[0xED, 0xA0, 0x80])); // UTF-16 surrogate
        assert!(!in_str.accepts_bytes(&[0xC0, 0xAF])); // overlong
        assert!(!in_str.accepts_bytes(&[0x80])); // stray continuation
    }

    #[test]
    fn rejects_invalid_missing_root_and_left_recursive_grammars() {
        assert!(Grammar::parse("a ::= \"x\"").is_err());
        assert!(Grammar::parse("root ::= missing").is_err());
        assert!(Grammar::parse("root ::= root \"a\" | \"a\"").is_err());
        assert!(Grammar::parse("root ::= \"a\"\nroot ::= \"b\"").is_err());
        assert!(Grammar::parse("root ::= \"unterminated").is_err());
    }

    #[test]
    fn accepts_multibyte_and_multiline_rules_with_tail_call_depth() {
        let g = Grammar::parse(
            r#"
            root ::=
                "[" items "]"
            items ::=
                [a-z]+ ("," [a-z]+)*
            "#,
        )
        .unwrap();
        let long = format!("[{}]", vec!["abc"; 500].join(","));
        assert!(g.matches_full(&long));
        assert!(!g.matches_full("[]"));
    }
}
