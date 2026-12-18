//! Pre-tokenisation: splitting text into words before BPE runs on each word.
//!
//! Byte-level BPE tokenizers (GPT-2 and its descendants) split text with this
//! regular expression:
//!
//! ```text
//! 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//! ```
//!
//! Rust's `regex` crate has no look-ahead, so [`split_gpt2`] implements the
//! same leftmost-first alternation as a hand-written scanner. It is checked
//! against Python's `regex` module by `scripts/check_tokenizer.py`.

use unicode_general_category::{get_general_category, GeneralCategory as Gc};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Letter,
    Number,
    Space,
    Other,
}

fn is_letter(c: char) -> bool {
    matches!(
        get_general_category(c),
        Gc::UppercaseLetter
            | Gc::LowercaseLetter
            | Gc::TitlecaseLetter
            | Gc::ModifierLetter
            | Gc::OtherLetter
    )
}

/// `\p{N}`: decimal digits, letter-like numbers and other numbers.
pub fn is_number(c: char) -> bool {
    matches!(
        get_general_category(c),
        Gc::DecimalNumber | Gc::LetterNumber | Gc::OtherNumber
    )
}

fn class(c: char) -> Class {
    if c.is_whitespace() {
        Class::Space
    } else if is_letter(c) {
        Class::Letter
    } else if is_number(c) {
        Class::Number
    } else {
        Class::Other
    }
}

/// Splits `text` the way the GPT-2 pre-tokenisation regex does, returning
/// byte ranges into `text`.
pub fn split_gpt2(text: &str) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte_at = |i: usize| if i < n { chars[i].0 } else { text.len() };
    let cls = |i: usize| class(chars[i].1);
    // Length of the run of characters of class `c` starting at `i`.
    let run = |i: usize, c: Class| {
        let mut j = i;
        while j < n && cls(j) == c {
            j += 1;
        }
        j - i
    };

    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = chars[i].1;
        let len = 'm: {
            // 's 't 're 've 'm 'll 'd
            if c == '\'' && i + 1 < n {
                let a = chars[i + 1].1;
                if matches!(a, 's' | 't' | 'm' | 'd') {
                    break 'm 2;
                }
                if i + 2 < n {
                    let b = chars[i + 2].1;
                    if matches!((a, b), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                        break 'm 3;
                    }
                }
            }
            // ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`
            let (start, prefix) = if c == ' ' && i + 1 < n && cls(i + 1) != Class::Space {
                (i + 1, 1)
            } else {
                (i, 0)
            };
            let k = cls(start);
            if k != Class::Space {
                break 'm prefix + run(start, k);
            }
            // `\s+(?!\S)` then `\s+`
            let ws = run(i, Class::Space);
            if i + ws == n || ws == 1 {
                break 'm ws;
            }
            ws - 1
        };
        out.push((byte_at(i), byte_at(i + len)));
        i += len;
    }
    out
}

/// Splits so that every `\p{N}` character becomes its own piece, matching the
/// `Digits { individual_digits: true }` pre-tokenizer. With
/// `individual = false`, runs of digits stay together.
pub fn split_digits(text: &str, individual: bool) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut in_digits = false;
    for (pos, c) in text.char_indices() {
        let d = c.is_numeric();
        if d && individual {
            if pos > start {
                out.push((start, pos));
            }
            out.push((pos, pos + c.len_utf8()));
            start = pos + c.len_utf8();
            in_digits = false;
            continue;
        }
        if d != in_digits && pos > start {
            out.push((start, pos));
            start = pos;
        }
        in_digits = d;
    }
    if start < text.len() {
        out.push((start, text.len()));
    }
    out
}

/// The GPT-2 reversible mapping from bytes to printable Unicode characters.
pub fn bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0..256u32 {
        let printable = (b'!' as u32..=b'~' as u32).contains(&b)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b);
        table[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            extra += 1;
            char::from_u32(255 + extra).unwrap()
        };
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces<'a>(text: &'a str, spans: &[(usize, usize)]) -> Vec<&'a str> {
        spans.iter().map(|&(a, b)| &text[a..b]).collect()
    }

    #[test]
    fn gpt2_split_basic() {
        let t = "Hello world, it's 2024!  Spaces\n\nend ";
        assert_eq!(
            pieces(t, &split_gpt2(t)),
            vec![
                "Hello", " world", ",", " it", "'s", " 2024", "!", " ", " Spaces", "\n", "\n",
                "end", " "
            ]
        );
    }

    #[test]
    fn gpt2_split_whitespace_lookahead() {
        // Three spaces before a word: two stand alone, one joins the word.
        let t = "a   b";
        assert_eq!(pieces(t, &split_gpt2(t)), vec!["a", "  ", " b"]);
        // A single newline before a word is its own piece.
        let t = "a\nb";
        assert_eq!(pieces(t, &split_gpt2(t)), vec!["a", "\n", "b"]);
    }

    #[test]
    fn digits_split() {
        let t = "abc123 4";
        assert_eq!(
            pieces(t, &split_digits(t, true)),
            vec!["abc", "1", "2", "3", " ", "4"]
        );
        assert_eq!(
            pieces(t, &split_digits(t, false)),
            vec!["abc", "123", " ", "4"]
        );
    }

    #[test]
    fn byte_table_is_a_bijection() {
        let t = bytes_to_unicode();
        let mut seen = std::collections::HashSet::new();
        for c in t {
            assert!(seen.insert(c));
        }
        assert_eq!(t[b' ' as usize], 'Ġ');
        assert_eq!(t[b'\n' as usize], 'Ċ');
    }
}
