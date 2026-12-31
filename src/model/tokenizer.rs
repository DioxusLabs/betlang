use super::{
    constants::{BRACKET_FLAG, INDENT_FLAG, MAX_UNITS, NUM_FLAG, PUNCT_FLAG, WORD_MASK},
    window::TokenWindow,
};

const HASH_PRIME: u32 = 2_654_435_761;

#[cfg(test)]
pub(crate) fn hash_unit_bytes(bytes: &[u8]) -> u32 {
    let mut h = 0u32;
    for &b in bytes {
        h = h.wrapping_mul(HASH_PRIME).wrapping_add(b as u32);
    }
    h
}

#[inline(always)]
fn push_unit(out: &mut [i32; MAX_UNITS], len: &mut usize, val: i32) {
    if *len < MAX_UNITS {
        out[*len] = val;
        *len += 1;
    }
}

#[inline(always)]
fn push_indent_unit(out: &mut [i32; MAX_UNITS], len: &mut usize, indent: u32) {
    if indent > 0 {
        push_unit(out, len, (indent.min(63) | INDENT_FLAG) as i32);
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum TokenKind {
    #[default]
    Empty,
    Word,
    Number,
    Punct,
}

#[derive(Default)]
struct TokenBuffer {
    kind: TokenKind,
    hash: u32,
}

impl TokenBuffer {
    #[inline(always)]
    fn is_number(&self) -> bool {
        self.kind == TokenKind::Number
    }

    #[inline(always)]
    fn flush(&mut self, out: &mut [i32; MAX_UNITS], len: &mut usize) {
        let flag = match self.kind {
            TokenKind::Empty => return,
            TokenKind::Word => 0,
            TokenKind::Number => NUM_FLAG,
            TokenKind::Punct => PUNCT_FLAG,
        };
        push_unit(out, len, ((self.hash & WORD_MASK) | flag) as i32);
        self.hash = 0;
        self.kind = TokenKind::Empty;
    }

    #[inline(always)]
    fn push(&mut self, kind: TokenKind, value: u8, out: &mut [i32; MAX_UNITS], len: &mut usize) {
        if self.kind != kind {
            self.flush(out, len);
            self.kind = kind;
        }
        self.hash = self
            .hash
            .wrapping_mul(HASH_PRIME)
            .wrapping_add(value as u32);
    }
}

/// Production word-unit tokenizer version 3 (zero heap allocations).
///
/// Case-folds word hashes and emits unambiguous brackets as BRACKET_FLAG tokens.
pub(crate) fn tokenize_into(window: &TokenWindow<'_>, out: &mut [i32; MAX_UNITS]) -> usize {
    let bytes = window.bytes();
    let mut len = 0usize;
    let mut current = TokenBuffer::default();
    let mut at_line_start = true;
    let mut indent_units: u32 = 0;

    for &raw_value in bytes {
        if len >= MAX_UNITS {
            break;
        }
        let value = raw_value.to_ascii_lowercase();
        let is_letter = value.is_ascii_lowercase() || value == b'_';
        let is_digit = value.is_ascii_digit();

        if is_letter {
            if at_line_start {
                push_indent_unit(out, &mut len, indent_units);
            }
            at_line_start = false;
            indent_units = 0;
            current.push(TokenKind::Word, value, out, &mut len);
            continue;
        }
        if is_digit || value == b'.' {
            if value == b'.' && !current.is_number() {
                if at_line_start {
                    push_indent_unit(out, &mut len, indent_units);
                }
                at_line_start = false;
                indent_units = 0;
                current.flush(out, &mut len);
                current.push(TokenKind::Punct, value, out, &mut len);
                continue;
            }
            if at_line_start {
                push_indent_unit(out, &mut len, indent_units);
            }
            at_line_start = false;
            indent_units = 0;
            current.push(TokenKind::Number, value, out, &mut len);
            continue;
        }
        if value == b'\n' {
            current.flush(out, &mut len);
            if at_line_start {
                push_indent_unit(out, &mut len, indent_units);
            }
            push_unit(out, &mut len, ((b'\n' as u32) | PUNCT_FLAG) as i32);
            at_line_start = true;
            indent_units = 0;
            continue;
        }
        if value == b'\r' {
            current.flush(out, &mut len);
            continue;
        }
        let is_space = value == b' ' || value == b'\t';
        if at_line_start && is_space {
            indent_units += if value == b' ' { 1 } else { 4 };
            continue;
        }
        if at_line_start {
            push_indent_unit(out, &mut len, indent_units);
        }
        at_line_start = false;
        indent_units = 0;
        if is_space {
            current.flush(out, &mut len);
            let space_token = ((b' ' as u32) | PUNCT_FLAG) as i32;
            if len == 0 || out[len - 1] != space_token {
                push_unit(out, &mut len, space_token);
            }
            continue;
        }
        if matches!(value, b'(' | b')' | b'[' | b']' | b'{' | b'}') {
            current.flush(out, &mut len);
            push_unit(out, &mut len, ((value as u32) | BRACKET_FLAG) as i32);
            continue;
        }
        current.push(TokenKind::Punct, value, out, &mut len);
    }

    current.flush(out, &mut len);
    len
}

#[cfg(test)]
pub(crate) fn tokenize(window: &TokenWindow<'_>) -> Vec<i32> {
    let mut buf = [0i32; MAX_UNITS];
    let len = tokenize_into(window, &mut buf);
    buf[..len].to_vec()
}
