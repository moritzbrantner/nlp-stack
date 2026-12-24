//! Sentence and paragraph boundaries.

use serde::{Deserialize, Serialize};
use unicode_casefold::UnicodeCaseFold;
use unicode_normalization::UnicodeNormalization;

use crate::normalize::normalize_whitespace;
use crate::span::{span_for, TextSpan};
use crate::{tokenize, TextProcessingOptions};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for sentence.
pub struct Sentence {
    /// Text content for this value.
    pub text: String,
    /// The span value.
    pub span: TextSpan,
    /// The token count value.
    pub token_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for paragraph.
pub struct Paragraph {
    /// Text content for this value.
    pub text: String,
    /// The span value.
    pub span: TextSpan,
    /// The sentence count value.
    pub sentence_count: usize,
}

/// Returns split sentences.
pub fn split_sentences(text: &str) -> Vec<String> {
    split_sentence_spans(text, &TextProcessingOptions::default())
        .into_iter()
        .map(|sentence| normalize_whitespace(&sentence.text))
        .collect()
}

/// Returns sentence spans using the built-in abbreviation rules.
pub fn split_sentence_spans(text: &str, options: &TextProcessingOptions) -> Vec<Sentence> {
    split_sentence_spans_with_abbreviations(text, options, &[])
}

/// Returns sentence spans using the built-in rules plus caller-supplied abbreviations.
///
/// Abbreviations are compared case-insensitively and may be provided with or
/// without a trailing period.
pub fn split_sentence_spans_with_abbreviations(
    text: &str,
    options: &TextProcessingOptions,
    abbreviations: &[&str],
) -> Vec<Sentence> {
    let mut sentences = Vec::new();
    let mut start = 0;
    let chars = text.char_indices().collect::<Vec<_>>();

    for (position, (byte_index, ch)) in chars.iter().copied().enumerate() {
        if !is_sentence_terminator(ch) {
            continue;
        }
        if ch == '.' && is_abbreviation_boundary(text, byte_index, abbreviations) {
            continue;
        }
        if ch == '.'
            && previous_char(&chars, position).is_some_and(|value| value.is_ascii_digit())
            && next_char_from_indices(&chars, position).is_some_and(|value| value.is_ascii_digit())
        {
            continue;
        }
        if next_char_from_indices(&chars, position).is_some_and(is_sentence_terminator) {
            continue;
        }

        let end = byte_index + ch.len_utf8();
        push_sentence(text, start, end, options, &mut sentences);
        start = end;
    }

    push_sentence(text, start, text.len(), options, &mut sentences);
    sentences
}

/// Returns split paragraphs.
pub fn split_paragraphs(text: &str) -> Vec<Paragraph> {
    let mut paragraphs = Vec::new();
    let mut paragraph_start = None;
    let mut last_non_blank_end = 0;
    let mut line_start = 0;

    for line in text.split_inclusive('\n') {
        let line_end = line_start + line.len();
        let line_without_newline = line.trim_end_matches(['\r', '\n']);
        if line_without_newline.trim().is_empty() {
            if let Some(start) = paragraph_start.take() {
                push_paragraph(text, start, last_non_blank_end, &mut paragraphs);
            }
        } else {
            let content_start =
                line_start + (line_without_newline.len() - line_without_newline.trim_start().len());
            paragraph_start.get_or_insert(content_start);
            last_non_blank_end = line_start + line_without_newline.trim_end().len();
        }
        line_start = line_end;
    }

    if let Some(start) = paragraph_start {
        push_paragraph(text, start, last_non_blank_end, &mut paragraphs);
    }

    paragraphs
}

fn is_sentence_terminator(ch: char) -> bool {
    matches!(ch, '.' | '?' | '!' | '…' | '。' | '！' | '？')
}

fn is_abbreviation_boundary(text: &str, period_byte_index: usize, abbreviations: &[&str]) -> bool {
    let token_start = text[..period_byte_index]
        .char_indices()
        .rev()
        .find_map(|(index, ch)| {
            (!(ch.is_alphabetic() || ch == '.')).then_some(index + ch.len_utf8())
        })
        .unwrap_or(0);
    let token_end = text[period_byte_index..]
        .char_indices()
        .find_map(|(offset, ch)| {
            (!(ch.is_alphabetic() || ch == '.')).then_some(period_byte_index + offset)
        })
        .unwrap_or(text.len());
    let token = &text[token_start..token_end];
    let normalized = normalize_abbreviation(token);
    if normalized.is_empty() {
        return false;
    }

    let configured = abbreviations.iter().any(|abbreviation| {
        let abbreviation = normalize_abbreviation(abbreviation);
        !abbreviation.is_empty() && abbreviation == normalized
    });
    let built_in = matches!(
        normalized.as_str(),
        "mr" | "mrs"
            | "ms"
            | "dr"
            | "prof"
            | "sr"
            | "jr"
            | "st"
            | "vs"
            | "etc"
            | "e.g"
            | "i.e"
            | "u.s"
            | "u.k"
    );
    let word = token.trim_end_matches('.');
    built_in
        || configured
        || (word.chars().count() == 1
            && word
                .chars()
                .next()
                .is_some_and(|ch| ch.is_ascii_uppercase()))
}

fn normalize_abbreviation(value: &str) -> String {
    let normalized = value
        .trim()
        .trim_end_matches('.')
        .nfkc()
        .collect::<String>();
    normalized.as_str().case_fold().collect()
}

fn previous_char(chars: &[(usize, char)], position: usize) -> Option<char> {
    position
        .checked_sub(1)
        .and_then(|index| chars.get(index).map(|(_, ch)| *ch))
}

fn next_char_from_indices(chars: &[(usize, char)], position: usize) -> Option<char> {
    chars.get(position + 1).map(|(_, ch)| *ch)
}

fn push_sentence(
    text: &str,
    byte_start: usize,
    byte_end: usize,
    options: &TextProcessingOptions,
    sentences: &mut Vec<Sentence>,
) {
    if byte_start >= byte_end {
        return;
    }
    let raw = &text[byte_start..byte_end];
    let leading = raw.len() - raw.trim_start().len();
    let trailing = raw.trim_end().len();
    let start = byte_start + leading;
    let end = byte_start + trailing;
    if start >= end {
        return;
    }
    let sentence_text = text[start..end].to_string();
    let token_count = tokenize(&sentence_text, options).len();
    sentences.push(Sentence {
        text: sentence_text,
        span: span_for(text, start, end),
        token_count,
    });
}

fn push_paragraph(text: &str, byte_start: usize, byte_end: usize, paragraphs: &mut Vec<Paragraph>) {
    if byte_start >= byte_end {
        return;
    }
    let paragraph_text = text[byte_start..byte_end].to_string();
    paragraphs.push(Paragraph {
        sentence_count: split_sentence_spans(&paragraph_text, &TextProcessingOptions::default())
            .len(),
        text: paragraph_text,
        span: span_for(text, byte_start, byte_end),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_sentences_with_decimals_ellipses_and_multilingual_marks() {
        let sentences = split_sentences("Dr. Smith wrote pi is 3.14. Wait... Really？ Yes!");
        assert_eq!(
            sentences,
            vec!["Dr. Smith wrote pi is 3.14.", "Wait...", "Really？", "Yes!"]
        );
    }

    #[test]
    fn caller_abbreviations_preserve_sentence_boundaries_and_offsets() {
        let text =
            "Aristotle argues in Phys. III that change is actuality. Knowledge concerns truth.";
        let options = TextProcessingOptions::default();
        let sentences = split_sentence_spans_with_abbreviations(text, &options, &["Phys."]);

        assert_eq!(
            sentences
                .iter()
                .map(|sentence| sentence.text.as_str())
                .collect::<Vec<_>>(),
            vec![
                "Aristotle argues in Phys. III that change is actuality.",
                "Knowledge concerns truth.",
            ]
        );
        for sentence in sentences {
            assert_eq!(
                &text[sentence.span.byte_start..sentence.span.byte_end],
                sentence.text
            );
        }
    }

    #[test]
    fn caller_abbreviations_match_internal_periods() {
        let text = "She earned a Ph.D. in ethics. E.G. this degree matters. Next.";
        let options = TextProcessingOptions::default();
        let sentences = split_sentence_spans_with_abbreviations(text, &options, &["Ph.D.", "e.g."]);

        assert_eq!(
            sentences
                .iter()
                .map(|sentence| sentence.text.as_str())
                .collect::<Vec<_>>(),
            vec![
                "She earned a Ph.D. in ethics.",
                "E.G. this degree matters.",
                "Next.",
            ]
        );
    }

    #[test]
    fn caller_abbreviations_use_unicode_case_folding() {
        let text = "Ул. Ленина is cited. STRASSE. is equivalent here. Next.";
        let options = TextProcessingOptions::default();
        let sentences =
            split_sentence_spans_with_abbreviations(text, &options, &["ул.", "straße."]);

        assert_eq!(
            sentences
                .iter()
                .map(|sentence| sentence.text.as_str())
                .collect::<Vec<_>>(),
            vec![
                "Ул. Ленина is cited.",
                "STRASSE. is equivalent here.",
                "Next.",
            ]
        );
    }

    #[test]
    fn splits_paragraphs_on_blank_lines() {
        let paragraphs = split_paragraphs("First paragraph.\nStill first.\n\nSecond.");
        assert_eq!(paragraphs.len(), 2);
        assert_eq!(paragraphs[0].sentence_count, 2);
        assert_eq!(paragraphs[1].text, "Second.");
    }
}
