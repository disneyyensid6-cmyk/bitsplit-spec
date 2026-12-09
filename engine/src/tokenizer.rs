#![allow(dead_code)]
// Zero-dependency Qwen2.5 Byte-Level BPE tokenizer reading HuggingFace tokenizer.json directly.
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub struct BpeTokenizer {
    vocab: HashMap<String, i32>,
    id_to_token: Vec<String>,
    special_tokens: Vec<(String, i32)>,
    special_set: HashMap<i32, String>,
    merge_ranks: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

fn build_byte_unicode_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    for b in 33u32..=126 { bs.push(b); }
    for b in 161u32..=172 { bs.push(b); }
    for b in 174u32..=255 { bs.push(b); }
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b as u8);
    }
    (b2c, c2b)
}

struct JsonCursor<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(s: &'a str) -> Self { Self { b: s.as_bytes(), i: 0 } }
    fn skip_ws(&mut self) {
        while self.i < self.b.len() {
            match self.b[self.i] {
                b' ' | b'\t' | b'\r' | b'\n' => self.i += 1,
                _ => break,
            }
        }
    }
    fn peek(&mut self) -> Option<u8> { self.skip_ws(); self.b.get(self.i).copied() }
    fn expect(&mut self, ch: u8) {
        self.skip_ws();
        assert_eq!(self.b.get(self.i).copied(), Some(ch), "JSON expected '{}' at byte {}", ch as char, self.i);
        self.i += 1;
    }
    fn parse_string(&mut self) -> String {
        self.expect(b'"');
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' { return out; }
            if c == b'\\' {
                let esc = self.b[self.i];
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).unwrap();
                        let code = u16::from_str_radix(hex, 16).unwrap();
                        self.i += 4;
                        if (0xD800..=0xDBFF).contains(&code) && self.i + 6 <= self.b.len() && &self.b[self.i..self.i + 2] == b"\\u" {
                            self.i += 2;
                            let hex2 = std::str::from_utf8(&self.b[self.i..self.i + 4]).unwrap();
                            let lo = u16::from_str_radix(hex2, 16).unwrap();
                            self.i += 4;
                            let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                            out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                        } else {
                            out.push(char::from_u32(code as u32).unwrap_or('\u{FFFD}'));
                        }
                    }
                    other => out.push(other as char),
                }
            } else if c < 0x80 {
                out.push(c as char);
            } else {
                // Multi-byte UTF-8 sequence starting at self.i - 1
                let start = self.i - 1;
                let len = if (c & 0xE0) == 0xC0 { 2 } else if (c & 0xF0) == 0xE0 { 3 } else { 4 };
                self.i = start + len;
                let s = std::str::from_utf8(&self.b[start..self.i]).unwrap();
                out.push_str(s);
            }
        }
        panic!("Unterminated JSON string");
    }
    fn parse_i64(&mut self) -> i64 {
        self.skip_ws();
        let start = self.i;
        if self.b.get(self.i) == Some(&b'-') { self.i += 1; }
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() { self.i += 1; }
        std::str::from_utf8(&self.b[start..self.i]).unwrap().parse::<i64>().unwrap()
    }
    fn skip_value(&mut self) {
        match self.peek().expect("unexpected EOF") {
            b'"' => { let _ = self.parse_string(); }
            b'{' => {
                self.i += 1;
                if self.peek() == Some(b'}') { self.i += 1; return; }
                loop {
                    let _ = self.parse_string();
                    self.expect(b':');
                    self.skip_value();
                    match self.peek() {
                        Some(b',') => { self.i += 1; }
                        Some(b'}') => { self.i += 1; break; }
                        other => panic!("Unexpected {:?} in object", other),
                    }
                }
            }
            b'[' => {
                self.i += 1;
                if self.peek() == Some(b']') { self.i += 1; return; }
                loop {
                    self.skip_value();
                    match self.peek() {
                        Some(b',') => { self.i += 1; }
                        Some(b']') => { self.i += 1; break; }
                        other => panic!("Unexpected {:?} in array", other),
                    }
                }
            }
            _ => {
                while self.i < self.b.len() {
                    match self.b[self.i] {
                        b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n' => break,
                        _ => self.i += 1,
                    }
                }
            }
        }
    }
}

impl BpeTokenizer {
    pub fn from_file(path: &Path) -> Self {
        let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("Failed to read tokenizer {:?}: {}", path, e));
        let mut cur = JsonCursor::new(&text);
        let mut vocab: HashMap<String, i32> = HashMap::with_capacity(160_000);
        let mut special_tokens: Vec<(String, i32)> = Vec::new();
        let mut special_set: HashMap<i32, String> = HashMap::new();
        let mut merge_ranks: HashMap<(String, String), usize> = HashMap::with_capacity(160_000);

        cur.expect(b'{');
        if cur.peek() != Some(b'}') {
            loop {
                let key = cur.parse_string();
                cur.expect(b':');
                if key == "added_tokens" {
                    cur.expect(b'[');
                    if cur.peek() != Some(b']') {
                        loop {
                            cur.expect(b'{');
                            let mut id: i32 = -1;
                            let mut content = String::new();
                            if cur.peek() != Some(b'}') {
                                loop {
                                    let k2 = cur.parse_string();
                                    cur.expect(b':');
                                    if k2 == "id" { id = cur.parse_i64() as i32; }
                                    else if k2 == "content" { content = cur.parse_string(); }
                                    else { cur.skip_value(); }
                                    match cur.peek() {
                                        Some(b',') => { cur.i += 1; }
                                        Some(b'}') => { cur.i += 1; break; }
                                        _ => panic!("bad added_tokens obj"),
                                    }
                                }
                            } else { cur.i += 1; }
                            if id >= 0 && !content.is_empty() {
                                vocab.insert(content.clone(), id);
                                special_set.insert(id, content.clone());
                                special_tokens.push((content, id));
                            }
                            match cur.peek() {
                                Some(b',') => { cur.i += 1; }
                                Some(b']') => { cur.i += 1; break; }
                                _ => panic!("bad added_tokens arr"),
                            }
                        }
                    } else { cur.i += 1; }
                } else if key == "model" {
                    cur.expect(b'{');
                    if cur.peek() != Some(b'}') {
                        loop {
                            let mk = cur.parse_string();
                            cur.expect(b':');
                            if mk == "vocab" {
                                cur.expect(b'{');
                                if cur.peek() != Some(b'}') {
                                    loop {
                                        let tok = cur.parse_string();
                                        cur.expect(b':');
                                        let id = cur.parse_i64() as i32;
                                        vocab.insert(tok, id);
                                        match cur.peek() {
                                            Some(b',') => { cur.i += 1; }
                                            Some(b'}') => { cur.i += 1; break; }
                                            _ => panic!("bad vocab obj"),
                                        }
                                    }
                                } else { cur.i += 1; }
                            } else if mk == "merges" {
                                cur.expect(b'[');
                                let mut rank = 0usize;
                                if cur.peek() != Some(b']') {
                                    loop {
                                        if cur.peek() == Some(b'"') {
                                            let pair = cur.parse_string();
                                            if let Some(sp) = pair.find(' ') {
                                                merge_ranks.insert((pair[..sp].to_string(), pair[sp + 1..].to_string()), rank);
                                            }
                                        } else {
                                            cur.expect(b'[');
                                            let a = cur.parse_string();
                                            cur.expect(b',');
                                            let b = cur.parse_string();
                                            cur.expect(b']');
                                            merge_ranks.insert((a, b), rank);
                                        }
                                        rank += 1;
                                        match cur.peek() {
                                            Some(b',') => { cur.i += 1; }
                                            Some(b']') => { cur.i += 1; break; }
                                            _ => panic!("bad merges arr"),
                                        }
                                    }
                                } else { cur.i += 1; }
                            } else {
                                cur.skip_value();
                            }
                            match cur.peek() {
                                Some(b',') => { cur.i += 1; }
                                Some(b'}') => { cur.i += 1; break; }
                                _ => panic!("bad model obj"),
                            }
                        }
                    } else { cur.i += 1; }
                } else {
                    cur.skip_value();
                }
                match cur.peek() {
                    Some(b',') => { cur.i += 1; }
                    Some(b'}') => { break; }
                    _ => panic!("bad root obj"),
                }
            }
        }

        // Longest special tokens first for greedy matching
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
        let mut id_to_token = vec![String::new(); max_id + 1];
        for (tok, &id) in &vocab {
            if id >= 0 { id_to_token[id as usize] = tok.clone(); }
        }
        let (byte_to_char, char_to_byte) = build_byte_unicode_maps();
        Self { vocab, id_to_token, special_tokens, special_set, merge_ranks, byte_to_char, char_to_byte }
    }

    fn bpe_word(&self, chunk: &str, out: &mut Vec<i32>) {
        if chunk.is_empty() { return; }
        let mut syms: Vec<String> = chunk.as_bytes().iter().map(|&b| self.byte_to_char[b as usize].to_string()).collect();
        while syms.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..syms.len() - 1 {
                if let Some(&r) = self.merge_ranks.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX { break; }
            let merged = format!("{}{}", syms[best_idx], syms[best_idx + 1]);
            syms[best_idx] = merged;
            syms.remove(best_idx + 1);
        }
        for s in syms {
            if let Some(&id) = self.vocab.get(&s) {
                out.push(id);
            }
        }
    }

    fn pretokenize_and_encode(&self, text: &str, out: &mut Vec<i32>) {
        // Lightweight Qwen2.5-compatible pre-tokenizer: groups optional leading single space + letters,
        // single digits, punctuation runs, or newlines.
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0usize;
        while i < chars.len() {
            let c = chars[i];
            if c == '\n' || c == '\r' {
                let start = i;
                while i < chars.len() && (chars[i] == '\n' || chars[i] == '\r') { i += 1; }
                let s: String = chars[start..i].iter().collect();
                self.bpe_word(&s, out);
            } else if c.is_ascii_digit() {
                let s = c.to_string();
                self.bpe_word(&s, out);
                i += 1;
            } else if c == ' ' && i + 1 < chars.len() && chars[i + 1].is_alphabetic() {
                let start = i;
                i += 1;
                while i < chars.len() && chars[i].is_alphabetic() { i += 1; }
                let s: String = chars[start..i].iter().collect();
                self.bpe_word(&s, out);
            } else if c.is_alphabetic() {
                let start = i;
                while i < chars.len() && chars[i].is_alphabetic() { i += 1; }
                let s: String = chars[start..i].iter().collect();
                self.bpe_word(&s, out);
            } else if c == ' ' && i + 1 < chars.len() && !chars[i + 1].is_whitespace() && !chars[i + 1].is_ascii_digit() {
                let start = i;
                i += 1;
                while i < chars.len() && !chars[i].is_whitespace() && !chars[i].is_alphabetic() && !chars[i].is_ascii_digit() { i += 1; }
                let s: String = chars[start..i].iter().collect();
                self.bpe_word(&s, out);
            } else if c.is_whitespace() {
                let start = i;
                while i < chars.len() && chars[i].is_whitespace() && chars[i] != '\n' && chars[i] != '\r' { i += 1; }
                let s: String = chars[start..i].iter().collect();
                self.bpe_word(&s, out);
            } else {
                let start = i;
                while i < chars.len() && !chars[i].is_whitespace() && !chars[i].is_alphabetic() && !chars[i].is_ascii_digit() { i += 1; }
                let s: String = chars[start..i].iter().collect();
                self.bpe_word(&s, out);
            }
        }
    }

    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        let mut rem = text;
        while !rem.is_empty() {
            let mut earliest: Option<(usize, usize, i32)> = None;
            for (sp, id) in &self.special_tokens {
                if let Some(pos) = rem.find(sp.as_str()) {
                    if earliest.map_or(true, |(ep, el, _)| pos < ep || (pos == ep && sp.len() > el)) {
                        earliest = Some((pos, sp.len(), *id));
                    }
                }
            }
            match earliest {
                Some((pos, len, id)) => {
                    if pos > 0 { self.pretokenize_and_encode(&rem[..pos], &mut out); }
                    out.push(id);
                    rem = &rem[pos + len..];
                }
                None => {
                    self.pretokenize_and_encode(rem, &mut out);
                    break;
                }
            }
        }
        out
    }

    pub fn decode_bytes(&self, ids: &[i32]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(sp) = self.special_set.get(&id) {
                bytes.extend_from_slice(sp.as_bytes());
                continue;
            }
            if id >= 0 && (id as usize) < self.id_to_token.len() {
                for ch in self.id_to_token[id as usize].chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut tmp = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                }
            }
        }
        bytes
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }
}
