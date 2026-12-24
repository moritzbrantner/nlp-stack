//! Tokens, Unicode words and graphemes.

use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

use crate::normalize::normalize_text;
use crate::span::{span_for, TextSpan};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for text boundary options.
pub struct TextBoundaryOptions {
    /// The lowercase value.
    pub lowercase: bool,
    /// The normalize unicode value.
    pub normalize_unicode: bool,
    /// The include numbers value.
    pub include_numbers: bool,
    /// The include punctuation value.
    pub include_punctuation: bool,
    /// The min chars value.
    pub min_chars: usize,
}

impl Default for TextBoundaryOptions {
    fn default() -> Self {
        Self {
            lowercase: true,
            normalize_unicode: true,
            include_numbers: true,
            include_punctuation: false,
            min_chars: 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for word segment.
pub struct WordSegment {
    /// Text content for this value.
    pub text: String,
    /// The normalized value.
    pub normalized: String,
    /// The span value.
    pub span: TextSpan,
    /// The kind value.
    pub kind: TokenKind,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for grapheme span.
pub struct GraphemeSpan {
    /// Text content for this value.
    pub text: String,
    /// The span value.
    pub span: TextSpan,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for token.
pub struct Token {
    /// Text content for this value.
    pub text: String,
    /// The normalized value.
    pub normalized: String,
    /// The span value.
    pub span: TextSpan,
    /// The kind value.
    pub kind: TokenKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
/// Variants describing token kind.
pub enum TokenKind {
    /// The word variant.
    Word,
    /// The number variant.
    Number,
    /// The URL variant.
    Url,
    /// The email variant.
    Email,
    /// The mention variant.
    Mention,
    /// The hashtag variant.
    Hashtag,
    /// The punctuation variant.
    Punctuation,
    /// The other variant.
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for text processing options.
pub struct TextProcessingOptions {
    /// Language tag for this value.
    pub language: Option<String>,
    /// The lowercase value.
    pub lowercase: bool,
    /// The normalize unicode value.
    pub normalize_unicode: bool,
    /// The keep apostrophes value.
    pub keep_apostrophes: bool,
    /// The include punctuation value.
    pub include_punctuation: bool,
}

impl Default for TextProcessingOptions {
    fn default() -> Self {
        Self {
            language: None,
            lowercase: true,
            normalize_unicode: true,
            keep_apostrophes: true,
            include_punctuation: false,
        }
    }
}

/// Returns tokenize words.
pub fn tokenize_words(text: &str) -> Vec<String> {
    let options = TextProcessingOptions::default();
    tokenize(text, &options)
        .into_iter()
        .filter(|token| {
            matches!(
                token.kind,
                TokenKind::Word
                    | TokenKind::Number
                    | TokenKind::Url
                    | TokenKind::Email
                    | TokenKind::Mention
                    | TokenKind::Hashtag
            )
        })
        .map(|token| token.normalized)
        .collect()
}

/// Returns segment words.
pub fn segment_words(text: &str, options: &TextBoundaryOptions) -> Vec<WordSegment> {
    let processing = TextProcessingOptions {
        lowercase: options.lowercase,
        normalize_unicode: options.normalize_unicode,
        include_punctuation: options.include_punctuation,
        ..TextProcessingOptions::default()
    };
    let mut segments = Vec::<WordSegment>::new();
    for (byte_start, segment) in UnicodeSegmentation::split_word_bound_indices(text) {
        if segment.chars().all(char::is_whitespace) {
            continue;
        }
        let kind = classify_word_segment(segment);
        let keep = match kind {
            TokenKind::Word
            | TokenKind::Url
            | TokenKind::Email
            | TokenKind::Mention
            | TokenKind::Hashtag => true,
            TokenKind::Number => options.include_numbers,
            TokenKind::Punctuation => options.include_punctuation,
            TokenKind::Other => segment.chars().any(char::is_alphanumeric),
        };
        if !keep || segment.chars().count() < options.min_chars {
            continue;
        }
        let byte_end = byte_start + segment.len();
        let current = WordSegment {
            text: segment.to_string(),
            normalized: normalize_text(segment, &processing),
            span: span_for(text, byte_start, byte_end),
            kind,
        };
        if let Some(previous) = segments.last_mut() {
            if previous.kind == TokenKind::Word
                && current.kind == TokenKind::Word
                && previous.span.byte_end == current.span.byte_start
            {
                previous.text.push_str(&current.text);
                previous.normalized = normalize_text(&previous.text, &processing);
                previous.span.byte_end = current.span.byte_end;
                continue;
            }
        }
        segments.push(current);
    }
    segments
}

/// Returns segment graphemes.
pub fn segment_graphemes(text: &str) -> Vec<GraphemeSpan> {
    UnicodeSegmentation::grapheme_indices(text, true)
        .map(|(byte_start, grapheme)| {
            let byte_end = byte_start + grapheme.len();
            GraphemeSpan {
                text: grapheme.to_string(),
                span: span_for(text, byte_start, byte_end),
            }
        })
        .collect()
}

/// Returns tokenize.
pub fn tokenize(text: &str, options: &TextProcessingOptions) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut byte_index = 0;

    while byte_index < text.len() {
        let ch = next_char(text, byte_index);
        if ch.is_whitespace() {
            byte_index += ch.len_utf8();
            continue;
        }

        let (byte_end, kind) = if starts_url(text, byte_index) {
            (consume_until_whitespace(text, byte_index), TokenKind::Url)
        } else if ch == '@' {
            let end = consume_prefixed_word(text, byte_index);
            if end > byte_index + ch.len_utf8() {
                (end, TokenKind::Mention)
            } else {
                (byte_index + ch.len_utf8(), TokenKind::Other)
            }
        } else if ch == '#' {
            let end = consume_prefixed_word(text, byte_index);
            if end > byte_index + ch.len_utf8() {
                (end, TokenKind::Hashtag)
            } else {
                (byte_index + ch.len_utf8(), TokenKind::Other)
            }
        } else if ch.is_ascii_digit() {
            (consume_number(text, byte_index), TokenKind::Number)
        } else if is_word_char(ch, options.keep_apostrophes) {
            let mut end = consume_word_like(text, byte_index, options.keep_apostrophes);
            let candidate_end =
                trim_trailing_token_punctuation(text, byte_index, end, TokenKind::Email);
            let candidate = &text[byte_index..candidate_end];
            let kind = if is_email(candidate) {
                end = candidate_end;
                TokenKind::Email
            } else {
                end = consume_plain_word(text, byte_index, options.keep_apostrophes);
                TokenKind::Word
            };
            (end, kind)
        } else if is_sentence_or_symbol_punctuation(ch) {
            (byte_index + ch.len_utf8(), TokenKind::Punctuation)
        } else {
            (byte_index + ch.len_utf8(), TokenKind::Other)
        };

        let byte_end = trim_trailing_token_punctuation(text, byte_index, byte_end, kind);
        if byte_end == byte_index {
            byte_index += ch.len_utf8();
            continue;
        }
        if kind != TokenKind::Punctuation || options.include_punctuation {
            let raw = &text[byte_index..byte_end];
            tokens.push(Token {
                text: raw.to_string(),
                normalized: normalize_text(raw, options),
                span: span_for(text, byte_index, byte_end),
                kind,
            });
        }
        byte_index = byte_end;
    }

    tokens
}

fn next_char(text: &str, byte_index: usize) -> char {
    text[byte_index..]
        .chars()
        .next()
        .expect("byte_index must be inside text")
}

fn starts_url(text: &str, byte_index: usize) -> bool {
    let tail = &text[byte_index..];
    tail.starts_with("http://") || tail.starts_with("https://") || tail.starts_with("www.")
}

fn classify_word_segment(segment: &str) -> TokenKind {
    if starts_url(segment, 0) {
        TokenKind::Url
    } else if is_email(segment) {
        TokenKind::Email
    } else if segment.starts_with('@') && segment[1..].chars().any(char::is_alphanumeric) {
        TokenKind::Mention
    } else if segment.starts_with('#') && segment[1..].chars().any(char::is_alphanumeric) {
        TokenKind::Hashtag
    } else if segment
        .chars()
        .all(|ch| ch.is_numeric() || matches!(ch, '.' | ',' | ':' | '/' | '-'))
    {
        TokenKind::Number
    } else if segment.chars().all(is_sentence_or_symbol_punctuation) {
        TokenKind::Punctuation
    } else if segment.chars().any(char::is_alphanumeric) {
        TokenKind::Word
    } else {
        TokenKind::Other
    }
}

fn consume_until_whitespace(text: &str, byte_start: usize) -> usize {
    let mut end = byte_start;
    for (offset, ch) in text[byte_start..].char_indices() {
        if ch.is_whitespace() {
            break;
        }
        end = byte_start + offset + ch.len_utf8();
    }
    end
}

fn consume_prefixed_word(text: &str, byte_start: usize) -> usize {
    let base = byte_start + next_char(text, byte_start).len_utf8();
    let mut end = base;
    for (offset, ch) in text[base..].char_indices() {
        if ch.is_alphanumeric() || ch == '_' || ch == '-' {
            end = base + offset + ch.len_utf8();
        } else {
            break;
        }
    }
    end
}

fn consume_number(text: &str, byte_start: usize) -> usize {
    let mut end = byte_start;
    for (offset, ch) in text[byte_start..].char_indices() {
        if ch.is_ascii_digit() || matches!(ch, '.' | ',' | ':' | '/' | '-') {
            end = byte_start + offset + ch.len_utf8();
        } else {
            break;
        }
    }
    end
}

fn consume_word_like(text: &str, byte_start: usize, keep_apostrophes: bool) -> usize {
    let mut end = byte_start;
    for (offset, ch) in text[byte_start..].char_indices() {
        if is_word_char(ch, keep_apostrophes) || matches!(ch, '@' | '.' | '_' | '-' | '+') {
            end = byte_start + offset + ch.len_utf8();
        } else {
            break;
        }
    }
    end
}

fn consume_plain_word(text: &str, byte_start: usize, keep_apostrophes: bool) -> usize {
    let mut end = byte_start;
    for (offset, ch) in text[byte_start..].char_indices() {
        if is_word_char(ch, keep_apostrophes) {
            end = byte_start + offset + ch.len_utf8();
        } else {
            break;
        }
    }
    end
}

fn is_word_char(ch: char, keep_apostrophes: bool) -> bool {
    ch.is_alphanumeric() || (keep_apostrophes && is_apostrophe(ch))
}

fn is_apostrophe(ch: char) -> bool {
    matches!(ch, '\'' | '’')
}

fn is_email(candidate: &str) -> bool {
    let Some((local, domain)) = candidate.split_once('@') else {
        return false;
    };
    !local.is_empty() && domain.contains('.') && !domain.starts_with('.') && !domain.ends_with('.')
}

pub(crate) fn is_sentence_or_symbol_punctuation(ch: char) -> bool {
    ch.is_ascii_punctuation()
        || matches!(
            ch,
            '…' | '。' | '！' | '？' | '،' | '؛' | '¿' | '¡' | '«' | '»'
        )
}

fn trim_trailing_token_punctuation(
    text: &str,
    byte_start: usize,
    mut byte_end: usize,
    kind: TokenKind,
) -> usize {
    if !matches!(kind, TokenKind::Url | TokenKind::Email | TokenKind::Number) {
        return byte_end;
    }
    while byte_end > byte_start {
        let Some(ch) = text[..byte_end].chars().next_back() else {
            break;
        };
        if matches!(ch, '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '}') {
            byte_end -= ch.len_utf8();
        } else {
            break;
        }
    }
    byte_end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizes_unicode_words_with_offsets() {
        let tokens = tokenize("Hi café 東京", &TextProcessingOptions::default());
        assert_eq!(tokens[1].text, "café");
        assert_eq!(tokens[1].span.byte_start, 3);
        assert_eq!(tokens[2].text, "東京");
    }

    #[test]
    fn classifies_common_token_patterns() {
        let tokens = tokenize(
            "Mail a@b.com. #rust @team https://example.com 3.14",
            &TextProcessingOptions::default(),
        );
        assert!(tokens.iter().any(|token| token.kind == TokenKind::Email));
        assert!(tokens.iter().any(|token| token.kind == TokenKind::Hashtag));
        assert!(tokens.iter().any(|token| token.kind == TokenKind::Mention));
        assert!(tokens.iter().any(|token| token.kind == TokenKind::Url));
        assert!(tokens.iter().any(|token| token.kind == TokenKind::Number));
    }

    #[test]
    fn apostrophe_behavior_is_configurable() {
        let keep = TextProcessingOptions::default();
        assert_eq!(tokenize_words("Don't stop"), vec!["don't", "stop"]);

        let split = TextProcessingOptions {
            keep_apostrophes: false,
            ..TextProcessingOptions::default()
        };
        let tokens = tokenize("Don't", &split)
            .into_iter()
            .map(|token| token.normalized)
            .collect::<Vec<_>>();
        assert_eq!(tokens, vec!["don", "t"]);
        assert_eq!(tokenize("Don't", &keep)[0].normalized, "don't");
    }

    #[test]
    fn segments_graphemes_with_byte_spans() {
        let graphemes = segment_graphemes("e\u{301}👍🏽a");
        assert_eq!(graphemes.len(), 3);
        assert_eq!(graphemes[0].text, "e\u{301}");
        assert_eq!(
            (graphemes[0].span.byte_start, graphemes[0].span.byte_end),
            (0, 3)
        );
        assert_eq!(graphemes[1].text, "👍🏽");
        assert_eq!(
            (graphemes[1].span.byte_start, graphemes[1].span.byte_end),
            (3, 11)
        );
    }

    #[test]
    fn segments_words_with_unicode_boundaries() {
        let segments = segment_words("Café 東京 42!", &TextBoundaryOptions::default());
        let texts = segments
            .into_iter()
            .map(|segment| segment.normalized)
            .collect::<Vec<_>>();
        assert_eq!(texts, vec!["café", "東京", "42"]);
    }
}
