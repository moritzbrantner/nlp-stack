//! Counts, reading statistics and script profiles.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::tokenize::is_sentence_or_symbol_punctuation;
use crate::{
    split_paragraphs, split_sentences, tokenize, tokenize_words, TextProcessingOptions, TokenKind,
};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
/// Data type for text stats.
pub struct TextStats {
    /// The bytes value.
    pub bytes: usize,
    /// The chars value.
    pub chars: usize,
    /// The words value.
    pub words: usize,
    /// The lines value.
    pub lines: usize,
    /// The sentences value.
    pub sentences: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for script profile.
pub struct ScriptProfile {
    /// The scripts value.
    pub scripts: BTreeMap<String, usize>,
    /// The digits value.
    pub digits: usize,
    /// The whitespace value.
    pub whitespace: usize,
    /// The punctuation value.
    pub punctuation: usize,
    /// The other value.
    pub other: usize,
    /// The dominant script value.
    pub dominant_script: Option<String>,
    /// The is mixed value.
    pub is_mixed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
/// Data type for detailed text stats.
pub struct DetailedTextStats {
    /// The basic value.
    pub basic: TextStats,
    /// The paragraphs value.
    pub paragraphs: usize,
    /// The tokens value.
    pub tokens: usize,
    /// The unique tokens value.
    pub unique_tokens: usize,
    /// The average words per sentence value.
    pub average_words_per_sentence: f32,
    /// The average chars per word value.
    pub average_chars_per_word: f32,
}

/// Returns text stats.
pub fn text_stats(text: &str) -> TextStats {
    TextStats {
        bytes: text.len(),
        chars: text.chars().count(),
        words: tokenize_words(text).len(),
        lines: text.lines().count(),
        sentences: split_sentences(text).len(),
    }
}

/// Returns word counts.
pub fn word_counts(text: &str) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for token in tokenize_words(text) {
        *counts.entry(token).or_insert(0) += 1;
    }
    counts
}

/// Returns detect script profile.
pub fn detect_script_profile(text: &str) -> ScriptProfile {
    let mut scripts = BTreeMap::<String, usize>::new();
    let mut digits = 0;
    let mut whitespace = 0;
    let mut punctuation = 0;
    let mut other = 0;

    for ch in text.chars() {
        if ch.is_whitespace() {
            whitespace += 1;
        } else if ch.is_numeric() {
            digits += 1;
        } else if is_sentence_or_symbol_punctuation(ch) || ch.is_ascii_punctuation() {
            punctuation += 1;
        } else if let Some(script) = script_name(ch) {
            *scripts.entry(script.to_string()).or_insert(0) += 1;
        } else {
            other += 1;
        }
    }

    let dominant_script = scripts
        .iter()
        .max_by(|left, right| left.1.cmp(right.1).then_with(|| right.0.cmp(left.0)))
        .map(|(script, _)| script.clone());
    let is_mixed = scripts.len() > 1;

    ScriptProfile {
        scripts,
        digits,
        whitespace,
        punctuation,
        other,
        dominant_script,
        is_mixed,
    }
}

/// Returns detailed text stats.
pub fn detailed_text_stats(text: &str, options: &TextProcessingOptions) -> DetailedTextStats {
    let basic = text_stats(text);
    let paragraphs = split_paragraphs(text).len();
    let tokens = tokenize(text, options);
    let unique_tokens = tokens
        .iter()
        .filter(|token| token.kind != TokenKind::Punctuation)
        .map(|token| token.normalized.clone())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let chars_in_words = tokens
        .iter()
        .filter(|token| matches!(token.kind, TokenKind::Word | TokenKind::Number))
        .map(|token| token.text.chars().count())
        .sum::<usize>();
    DetailedTextStats {
        basic,
        paragraphs,
        tokens: tokens.len(),
        unique_tokens,
        average_words_per_sentence: if basic.sentences == 0 {
            0.0
        } else {
            basic.words as f32 / basic.sentences as f32
        },
        average_chars_per_word: if basic.words == 0 {
            0.0
        } else {
            chars_in_words as f32 / basic.words as f32
        },
    }
}

fn script_name(ch: char) -> Option<&'static str> {
    let value = ch as u32;
    match value {
        0x0041..=0x007A | 0x00C0..=0x024F | 0x1E00..=0x1EFF => Some("Latin"),
        0x0370..=0x03FF | 0x1F00..=0x1FFF => Some("Greek"),
        0x0400..=0x052F | 0x2DE0..=0x2DFF | 0xA640..=0xA69F => Some("Cyrillic"),
        0x0590..=0x05FF => Some("Hebrew"),
        0x0600..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08FF => Some("Arabic"),
        0x0900..=0x097F => Some("Devanagari"),
        0x3040..=0x309F => Some("Hiragana"),
        0x30A0..=0x30FF | 0x31F0..=0x31FF => Some("Katakana"),
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF => Some("Han"),
        0xAC00..=0xD7AF | 0x1100..=0x11FF | 0x3130..=0x318F => Some("Hangul"),
        _ if ch.is_alphabetic() => Some("Other"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizes_and_counts_words() {
        let counts = word_counts("Hello, hello world.");
        assert_eq!(counts.get("hello"), Some(&2));
        assert_eq!(counts.get("world"), Some(&1));
    }

    #[test]
    fn computes_text_stats() {
        let stats = text_stats("One sentence. Two words!");
        assert_eq!(stats.sentences, 2);
        assert_eq!(stats.words, 4);
    }

    #[test]
    fn profiles_scripts() {
        let profile = detect_script_profile("Hello 東京 123!");
        assert_eq!(profile.scripts.get("Latin"), Some(&5));
        assert_eq!(profile.scripts.get("Han"), Some(&2));
        assert_eq!(profile.digits, 3);
        assert_eq!(profile.dominant_script.as_deref(), Some("Latin"));
        assert!(profile.is_mixed);
    }

    #[test]
    fn detailed_stats_include_derived_counts() {
        let stats = detailed_text_stats("One sentence.\n\nTwo words here.", &Default::default());
        assert_eq!(stats.paragraphs, 2);
        assert_eq!(stats.basic.sentences, 2);
        assert!(stats.average_words_per_sentence > 0.0);
    }
}
