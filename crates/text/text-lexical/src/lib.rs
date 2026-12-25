#![doc = include_str!("../README.md")]

mod corpus;
pub mod surface;

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use text_core::{
    detailed_text_stats, split_sentence_spans, text_stats, tokenize, tokenize_words, word_counts,
    TextProcessingOptions, TextSpan, TextStats, TokenKind,
};
use text_core::{DetectError, Result};

pub use corpus::*;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for term frequency.
pub struct TermFrequency {
    /// The term value.
    pub term: String,
    /// Number of items represented by this value.
    pub count: usize,
    /// The frequency value.
    pub frequency: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for text feature summary.
pub struct TextFeatureSummary {
    /// The stats value.
    pub stats: TextStats,
    /// The unique terms value.
    pub unique_terms: usize,
    /// The lexical diversity value.
    pub lexical_diversity: f32,
    /// The top terms value.
    pub top_terms: Vec<TermFrequency>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for stop words.
pub struct StopWords {
    /// Language tag for this value.
    pub language: Option<String>,
    /// The terms value.
    pub terms: BTreeSet<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for keyword options.
pub struct KeywordOptions {
    /// The max terms value.
    pub max_terms: usize,
    /// The min term len value.
    pub min_term_len: usize,
    /// The stop words value.
    pub stop_words: StopWords,
}

impl Default for KeywordOptions {
    fn default() -> Self {
        Self {
            max_terms: 10,
            min_term_len: 3,
            stop_words: english_stop_words(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for keyword.
pub struct Keyword {
    /// Text content for this value.
    pub text: String,
    /// Score assigned to this value.
    pub score: f32,
    /// Number of items represented by this value.
    pub count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for ngram frequency.
pub struct NgramFrequency {
    /// The terms value.
    pub terms: Vec<String>,
    /// Number of items represented by this value.
    pub count: usize,
    /// The frequency value.
    pub frequency: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for shingle similarity.
pub struct ShingleSimilarity {
    /// The left count value.
    pub left_count: usize,
    /// The right count value.
    pub right_count: usize,
    /// The intersection count value.
    pub intersection_count: usize,
    /// The union count value.
    pub union_count: usize,
    /// The jaccard value.
    pub jaccard: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for readability summary.
pub struct ReadabilitySummary {
    /// The sentence count value.
    pub sentence_count: usize,
    /// The word count value.
    pub word_count: usize,
    /// The average sentence words value.
    pub average_sentence_words: f32,
    /// The average word chars value.
    pub average_word_chars: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Data type for stem options.
pub struct StemOptions {
    /// The min term len value.
    pub min_term_len: usize,
    /// The stop words value.
    pub stop_words: StopWords,
}

impl Default for StemOptions {
    fn default() -> Self {
        Self {
            min_term_len: 1,
            stop_words: StopWords {
                language: Some("en".to_string()),
                terms: BTreeSet::new(),
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for extractive summary options.
pub struct ExtractiveSummaryOptions {
    /// The max sentences value.
    pub max_sentences: usize,
    /// The min sentence words value.
    pub min_sentence_words: usize,
    /// The stop words value.
    pub stop_words: StopWords,
}

impl Default for ExtractiveSummaryOptions {
    fn default() -> Self {
        Self {
            max_sentences: 3,
            min_sentence_words: 3,
            stop_words: english_stop_words(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for summary sentence.
pub struct SummarySentence {
    /// The index value.
    pub index: usize,
    /// Text content for this value.
    pub text: String,
    /// The span value.
    pub span: TextSpan,
    /// Score assigned to this value.
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for phrase keyword options.
pub struct PhraseKeywordOptions {
    /// Maximum phrases to return.
    pub max_phrases: usize,
    /// Minimum token count per phrase.
    pub min_phrase_terms: usize,
    /// Minimum term length.
    pub min_term_len: usize,
    /// Stop words.
    pub stop_words: StopWords,
}

impl Default for PhraseKeywordOptions {
    fn default() -> Self {
        Self {
            max_phrases: 10,
            min_phrase_terms: 1,
            min_term_len: 3,
            stop_words: english_stop_words(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for text analysis options.
pub struct TextAnalysisOptions {
    /// The processing value.
    pub processing: TextProcessingOptions,
    /// The keywords value.
    pub keywords: KeywordOptions,
    /// The emit top terms value.
    pub emit_top_terms: usize,
    /// The emit patterns value.
    pub emit_patterns: bool,
}

impl Default for TextAnalysisOptions {
    fn default() -> Self {
        Self {
            processing: TextProcessingOptions::default(),
            keywords: KeywordOptions::default(),
            emit_top_terms: 5,
            emit_patterns: true,
        }
    }
}

/// Returns summarize text.
pub fn summarize_text(text: &str, max_terms: usize) -> TextFeatureSummary {
    let stats = text_stats(text);
    let stop_words = english_stop_words();
    let top_terms = top_terms(text, max_terms, &stop_words.terms);
    let unique_terms = word_counts(text).len();
    let lexical_diversity = if stats.words == 0 {
        0.0
    } else {
        unique_terms as f32 / stats.words as f32
    };
    TextFeatureSummary {
        stats,
        unique_terms,
        lexical_diversity,
        top_terms,
    }
}

/// Returns term frequencies.
pub fn term_frequencies(text: &str) -> Vec<TermFrequency> {
    let counts = word_counts(text);
    let total = counts.values().sum::<usize>().max(1) as f32;
    let mut terms = counts
        .into_iter()
        .map(|(term, count)| TermFrequency {
            term,
            count,
            frequency: count as f32 / total,
        })
        .collect::<Vec<_>>();
    terms.sort_by(|left, right| {
        right
            .count
            .cmp(&left.count)
            .then_with(|| left.term.cmp(&right.term))
    });
    terms
}

/// Returns top terms.
pub fn top_terms(text: &str, limit: usize, stop_words: &BTreeSet<String>) -> Vec<TermFrequency> {
    term_frequencies(text)
        .into_iter()
        .filter(|term| !stop_words.contains(&term.term))
        .take(limit)
        .collect()
}

/// Returns english stop words.
pub fn english_stop_words() -> StopWords {
    let terms = [
        "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at", "be",
        "because", "been", "but", "by", "can", "do", "for", "from", "had", "has", "have", "he",
        "her", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "more",
        "my", "no", "not", "of", "on", "or", "our", "out", "she", "so", "some", "than", "that",
        "the", "their", "them", "then", "there", "these", "they", "this", "to", "up", "us", "was",
        "we", "were", "what", "when", "which", "who", "will", "with", "would", "you", "your",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    StopWords {
        language: Some("en".to_string()),
        terms,
    }
}

/// Returns stop words for a supported language tag.
pub fn stop_words_for_language(language: &str) -> StopWords {
    match language
        .split(['-', '_'])
        .next()
        .unwrap_or(language)
        .to_ascii_lowercase()
        .as_str()
    {
        "de" => stop_words_from_terms(
            "de",
            [
                "aber", "als", "am", "an", "auch", "auf", "aus", "bei", "das", "dem", "den", "der",
                "des", "die", "ein", "eine", "einem", "einen", "einer", "es", "für", "hat", "ich",
                "im", "in", "ist", "mit", "nicht", "oder", "sich", "sie", "und", "von", "war",
                "wie", "wir", "zu",
            ],
        ),
        "fr" => stop_words_from_terms(
            "fr",
            [
                "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du", "elle", "en", "est",
                "et", "eux", "il", "ils", "je", "la", "le", "les", "leur", "mais", "nous", "ou",
                "par", "pas", "pour", "que", "qui", "sur", "un", "une", "vous",
            ],
        ),
        "es" => stop_words_from_terms(
            "es",
            [
                "a", "al", "como", "con", "de", "del", "el", "ella", "en", "es", "esa", "ese",
                "esta", "este", "la", "las", "lo", "los", "mas", "no", "nos", "o", "para", "pero",
                "por", "que", "se", "sin", "su", "sus", "un", "una", "y", "yo",
            ],
        ),
        _ => english_stop_words(),
    }
}

fn stop_words_from_terms<const N: usize>(language: &str, terms: [&str; N]) -> StopWords {
    StopWords {
        language: Some(language.to_string()),
        terms: terms.into_iter().map(String::from).collect(),
    }
}

/// Returns keywords.
pub fn keywords(text: &str, options: &KeywordOptions) -> Vec<Keyword> {
    let processing = TextProcessingOptions::default();
    let mut counts = BTreeMap::<String, usize>::new();
    for token in tokenize(text, &processing) {
        if !matches!(
            token.kind,
            TokenKind::Word | TokenKind::Number | TokenKind::Email | TokenKind::Url
        ) {
            continue;
        }
        if token.normalized.chars().count() < options.min_term_len {
            continue;
        }
        if options.stop_words.terms.contains(&token.normalized) {
            continue;
        }
        *counts.entry(token.normalized).or_insert(0) += 1;
    }

    let total = counts.values().sum::<usize>().max(1) as f32;
    let mut terms = counts
        .into_iter()
        .map(|(text, count)| Keyword {
            text,
            score: count as f32 / total,
            count,
        })
        .collect::<Vec<_>>();
    terms.sort_by(|left, right| {
        right
            .count
            .cmp(&left.count)
            .then_with(|| right.score.total_cmp(&left.score))
            .then_with(|| left.text.cmp(&right.text))
    });
    terms.truncate(options.max_terms);
    terms
}

/// Extracts RAKE-like phrase keywords from contiguous non-stop-word terms.
pub fn phrase_keywords(text: &str, options: &PhraseKeywordOptions) -> Vec<Keyword> {
    let mut phrases = Vec::<Vec<String>>::new();
    let mut current = Vec::<String>::new();
    for token in tokenize(text, &TextProcessingOptions::default()) {
        if !matches!(token.kind, TokenKind::Word | TokenKind::Number) {
            if !current.is_empty() {
                phrases.push(std::mem::take(&mut current));
            }
            continue;
        }
        if token.normalized.chars().count() < options.min_term_len
            || options.stop_words.terms.contains(&token.normalized)
        {
            if !current.is_empty() {
                phrases.push(std::mem::take(&mut current));
            }
            continue;
        }
        current.push(token.normalized);
    }
    if !current.is_empty() {
        phrases.push(current);
    }

    let mut term_frequency = BTreeMap::<String, usize>::new();
    let mut term_degree = BTreeMap::<String, usize>::new();
    for phrase in &phrases {
        let degree = phrase.len().saturating_sub(1);
        for term in phrase {
            *term_frequency.entry(term.clone()).or_insert(0) += 1;
            *term_degree.entry(term.clone()).or_insert(0) += degree;
        }
    }
    let term_scores = term_frequency
        .iter()
        .map(|(term, frequency)| {
            let degree = term_degree.get(term).copied().unwrap_or(0) + frequency;
            (term.clone(), degree as f32 / (*frequency).max(1) as f32)
        })
        .collect::<BTreeMap<_, _>>();

    let mut scored = phrases
        .into_iter()
        .filter(|phrase| phrase.len() >= options.min_phrase_terms)
        .map(|phrase| {
            let score = phrase
                .iter()
                .map(|term| term_scores.get(term).copied().unwrap_or(0.0))
                .sum::<f32>();
            Keyword {
                text: phrase.join(" "),
                count: phrase.len(),
                score,
            }
        })
        .collect::<Vec<_>>();
    scored.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.text.cmp(&right.text))
    });
    scored.truncate(options.max_phrases);
    scored
}

/// Returns character ngrams.
pub fn character_ngrams(text: &str, n: usize) -> Result<Vec<String>> {
    if n == 0 {
        return Err(DetectError::InvalidArgument(
            "ngram size must be greater than zero".to_string(),
        ));
    }
    let chars = text.chars().collect::<Vec<_>>();
    if chars.len() < n {
        return Ok(Vec::new());
    }
    Ok(chars
        .windows(n)
        .map(|window| window.iter().collect::<String>())
        .collect())
}

/// Returns character ngram frequencies.
pub fn character_ngram_frequencies(text: &str, n: usize) -> Result<Vec<NgramFrequency>> {
    if n == 0 {
        return Err(DetectError::InvalidArgument(
            "ngram size must be greater than zero".to_string(),
        ));
    }
    let chars: Vec<_> = text.chars().collect();
    Ok(ngram_frequencies(&chars, n, |window| {
        vec![window.iter().collect()]
    }))
}

/// Returns token ngrams.
pub fn token_ngrams(text: &str, n: usize) -> Result<Vec<Vec<String>>> {
    if n == 0 {
        return Err(DetectError::InvalidArgument(
            "ngram size must be greater than zero".to_string(),
        ));
    }
    let tokens = tokenize_words(text);
    if tokens.len() < n {
        return Ok(Vec::new());
    }
    Ok(tokens.windows(n).map(|window| window.to_vec()).collect())
}

/// Returns token ngram frequencies.
pub fn token_ngram_frequencies(
    text: &str,
    n: usize,
    options: &TextProcessingOptions,
) -> Result<Vec<NgramFrequency>> {
    if n == 0 {
        return Err(DetectError::InvalidArgument(
            "ngram size must be greater than zero".to_string(),
        ));
    }
    let tokens = tokenize(text, options)
        .into_iter()
        .filter(|token| token.kind != TokenKind::Punctuation)
        .map(|token| token.normalized)
        .collect::<Vec<_>>();
    Ok(ngram_frequencies(&tokens, n, <[String]>::to_vec))
}

/// Returns character shingles.
pub fn character_shingles(text: &str, n: usize) -> Result<BTreeSet<String>> {
    Ok(character_ngrams(text, n)?.into_iter().collect())
}

/// Returns token shingles.
pub fn token_shingles(
    text: &str,
    n: usize,
    options: &TextProcessingOptions,
) -> Result<BTreeSet<Vec<String>>> {
    if n == 0 {
        return Err(DetectError::InvalidArgument(
            "shingle size must be greater than zero".to_string(),
        ));
    }
    let tokens = tokenize(text, options)
        .into_iter()
        .filter(|token| token.kind != TokenKind::Punctuation)
        .map(|token| token.normalized)
        .collect::<Vec<_>>();
    if tokens.len() < n {
        return Ok(BTreeSet::new());
    }
    Ok(tokens.windows(n).map(|window| window.to_vec()).collect())
}

/// Returns shingle jaccard similarity.
pub fn shingle_jaccard_similarity<T>(left: &BTreeSet<T>, right: &BTreeSet<T>) -> ShingleSimilarity
where
    T: Ord,
{
    let intersection_count = left.intersection(right).count();
    let union_count = left.len() - intersection_count + right.len();
    let jaccard = if union_count == 0 {
        1.0
    } else {
        intersection_count as f32 / union_count as f32
    };
    ShingleSimilarity {
        left_count: left.len(),
        right_count: right.len(),
        intersection_count,
        union_count,
        jaccard,
    }
}

/// Returns character shingle similarity.
pub fn character_shingle_similarity(
    text: &str,
    other: &str,
    n: usize,
) -> Result<ShingleSimilarity> {
    let left = character_shingles(text, n)?;
    let right = character_shingles(other, n)?;
    Ok(shingle_jaccard_similarity(&left, &right))
}

/// Returns token shingle similarity.
pub fn token_shingle_similarity(
    text: &str,
    other: &str,
    n: usize,
    options: &TextProcessingOptions,
) -> Result<ShingleSimilarity> {
    let left = token_shingles(text, n, options)?;
    let right = token_shingles(other, n, options)?;
    Ok(shingle_jaccard_similarity(&left, &right))
}

/// Returns readability summary.
pub fn readability_summary(text: &str, options: &TextProcessingOptions) -> ReadabilitySummary {
    let stats = detailed_text_stats(text, options);
    ReadabilitySummary {
        sentence_count: stats.basic.sentences,
        word_count: stats.basic.words,
        average_sentence_words: stats.average_words_per_sentence,
        average_word_chars: stats.average_chars_per_word,
    }
}

/// Returns stem terms.
pub fn stem_terms(text: &str, options: &StemOptions) -> Vec<String> {
    tokenize_words(text)
        .into_iter()
        .filter(|term| term.chars().count() >= options.min_term_len)
        .filter(|term| !options.stop_words.terms.contains(term))
        .map(|term| stem_english(&term))
        .filter(|term| !term.is_empty())
        .collect()
}

/// Returns extractive summary.
pub fn extractive_summary(
    text: &str,
    options: &ExtractiveSummaryOptions,
) -> Result<Vec<SummarySentence>> {
    if options.max_sentences == 0 {
        return Err(invalid_argument(
            "summary max_sentences must be greater than zero",
        ));
    }
    let sentences = split_sentence_spans(text, &TextProcessingOptions::default());
    if sentences.is_empty() {
        return Ok(Vec::new());
    }

    let mut document_counts = BTreeMap::<String, usize>::new();
    let mut sentence_terms = Vec::with_capacity(sentences.len());
    for sentence in &sentences {
        let terms = tokenize_words(&sentence.text)
            .into_iter()
            .filter(|term| term.chars().count() >= 3)
            .filter(|term| !options.stop_words.terms.contains(term))
            .collect::<Vec<_>>();
        for term in &terms {
            *document_counts.entry(term.clone()).or_insert(0) += 1;
        }
        sentence_terms.push(terms);
    }

    let mut ranked = sentences
        .into_iter()
        .enumerate()
        .filter_map(|(index, sentence)| {
            let terms = &sentence_terms[index];
            if sentence.token_count < options.min_sentence_words || terms.is_empty() {
                return None;
            }
            let raw_score = terms
                .iter()
                .map(|term| document_counts.get(term).copied().unwrap_or(0) as f32)
                .sum::<f32>();
            Some(SummarySentence {
                index,
                text: sentence.text,
                span: sentence.span,
                score: raw_score / terms.len() as f32,
            })
        })
        .collect::<Vec<_>>();

    ranked.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.index.cmp(&right.index))
    });
    ranked.truncate(options.max_sentences);
    ranked.sort_by_key(|sentence| sentence.index);
    Ok(ranked)
}

/// Returns an extractive summary with a simple MMR diversity penalty.
pub fn diverse_extractive_summary(
    text: &str,
    options: &ExtractiveSummaryOptions,
    diversity_weight: f32,
) -> Result<Vec<SummarySentence>> {
    let candidates = extractive_summary(
        text,
        &ExtractiveSummaryOptions {
            max_sentences: options
                .max_sentences
                .saturating_mul(4)
                .max(options.max_sentences),
            ..options.clone()
        },
    )?;
    if candidates.len() <= options.max_sentences {
        return Ok(candidates);
    }
    let diversity_weight = diversity_weight.clamp(0.0, 1.0);
    let processing = TextProcessingOptions::default();
    let mut remaining = candidates
        .into_iter()
        .map(|sentence| {
            let shingles = if options.max_sentences > 1 {
                token_shingles(&sentence.text, 2, &processing)?
            } else {
                BTreeSet::new()
            };
            Ok((sentence, shingles, 0.0_f32))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut selected = Vec::with_capacity(options.max_sentences);
    while selected.len() < options.max_sentences {
        let best_index = remaining
            .iter()
            .enumerate()
            .map(|(index, (sentence, _, redundancy))| {
                let score =
                    (1.0 - diversity_weight) * sentence.score - diversity_weight * redundancy;
                (index, score, sentence.index)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.2.cmp(&a.2)))
            .map(|(index, _, _)| index)
            .unwrap_or(0);
        let (sentence, shingles, _) = remaining.swap_remove(best_index);
        selected.push(sentence);
        if selected.len() < options.max_sentences {
            // Previous choices are already represented by the running maximum.
            for (_, other, redundancy) in &mut remaining {
                *redundancy = redundancy.max(shingle_jaccard_similarity(other, &shingles).jaccard);
            }
        }
    }
    selected.sort_by_key(|sentence| sentence.index);
    Ok(selected)
}

fn ngram_frequencies<T: Ord>(
    input: &[T],
    n: usize,
    terms: impl Fn(&[T]) -> Vec<String>,
) -> Vec<NgramFrequency> {
    // All windows borrow one input. Only distinct output terms need ownership.
    let windows = input.windows(n);
    let total = windows.len().max(1) as f32;
    let mut counts = BTreeMap::new();
    for window in windows {
        *counts.entry(window).or_insert(0) += 1;
    }
    let mut frequencies = counts
        .into_iter()
        .map(|(window, count)| NgramFrequency {
            terms: terms(window),
            count,
            frequency: count as f32 / total,
        })
        .collect::<Vec<_>>();
    frequencies.sort_by(|left, right| {
        right
            .count
            .cmp(&left.count)
            .then_with(|| left.terms.cmp(&right.terms))
    });
    frequencies
}

fn stem_english(term: &str) -> String {
    let mut stem = term.to_lowercase();
    if stem.len() <= 3 {
        return stem;
    }
    for (suffix, replacement) in [
        ("ization", "ize"),
        ("ational", "ate"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("iveness", "ive"),
        ("tional", "tion"),
        ("biliti", "ble"),
        ("ing", ""),
        ("edly", ""),
        ("edly", ""),
        ("ed", ""),
        ("ies", "y"),
        ("sses", "ss"),
        ("s", ""),
    ] {
        if stem.ends_with(suffix) && stem.len() > suffix.len() + 2 {
            stem.truncate(stem.len() - suffix.len());
            stem.push_str(replacement);
            break;
        }
    }
    if stem.ends_with("nn") || stem.ends_with("tt") || stem.ends_with("pp") {
        stem.pop();
    }
    stem
}

fn invalid_argument(message: impl Into<String>) -> DetectError {
    DetectError::InvalidArgument(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_terms_by_count() {
        let terms = term_frequencies("red blue red green blue red");
        assert_eq!(terms[0].term, "red");
        assert_eq!(terms[0].count, 3);
    }

    #[test]
    fn builds_token_ngrams() {
        let ngrams = token_ngrams("a b c", 2).unwrap();
        assert_eq!(
            ngrams,
            vec![
                vec!["a".to_string(), "b".to_string()],
                vec!["b".to_string(), "c".to_string()]
            ]
        );
    }

    #[test]
    fn filters_english_stop_words_for_keywords() {
        let terms = keywords(
            "the rust code and the rust tests",
            &KeywordOptions::default(),
        );
        assert_eq!(terms[0].text, "rust");
        assert!(!terms.iter().any(|term| term.text == "the"));
    }

    #[test]
    fn selects_language_stop_words() {
        let german = stop_words_for_language("de-DE");
        assert_eq!(german.language.as_deref(), Some("de"));
        assert!(german.terms.contains("und"));
    }

    #[test]
    fn extracts_phrase_keywords() {
        let phrases = phrase_keywords(
            "Fast video analysis, reliable transcript analysis, and semantic search.",
            &PhraseKeywordOptions::default(),
        );
        assert!(phrases
            .iter()
            .any(|phrase| phrase.text.contains("video analysis")));
    }

    #[test]
    fn diverse_summary_matches_recomputing_every_selected_pair() {
        let text = "Blue red green. Blue red green. Yellow red blue. Yellow green blue. Red blue green. Green yellow red. Blue yellow green.";
        for limit in [1, 2, 4] {
            let options = ExtractiveSummaryOptions {
                max_sentences: limit,
                ..Default::default()
            };
            for weight in [0.0, 0.4, 1.0] {
                let mut candidates = extractive_summary(
                    text,
                    &ExtractiveSummaryOptions {
                        max_sentences: limit * 4,
                        ..options.clone()
                    },
                )
                .unwrap();
                let mut expected = Vec::<SummarySentence>::new();
                while expected.len() < limit {
                    let score = |candidate: &SummarySentence| {
                        let penalty = expected
                            .iter()
                            .map(|chosen| {
                                token_shingle_similarity(
                                    &candidate.text,
                                    &chosen.text,
                                    2,
                                    &Default::default(),
                                )
                                .unwrap()
                                .jaccard
                            })
                            .fold(0.0_f32, f32::max);
                        (1.0 - weight) * candidate.score - weight * penalty
                    };
                    let (best, _) = candidates
                        .iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| {
                            score(a)
                                .total_cmp(&score(b))
                                .then_with(|| b.index.cmp(&a.index))
                        })
                        .unwrap();
                    expected.push(candidates.remove(best));
                }
                expected.sort_by_key(|sentence| sentence.index);
                assert_eq!(
                    diverse_extractive_summary(text, &options, weight).unwrap(),
                    expected
                );
            }
        }
    }

    #[test]
    fn materializes_terms_once_per_distinct_window() {
        let calls = std::cell::Cell::new(0);
        let result = ngram_frequencies(&['é', '猫', 'é', '猫', 'é'], 2, |window| {
            calls.set(calls.get() + 1);
            vec![window.iter().collect()]
        });
        assert_eq!(calls.get(), 2);
        assert_eq!(result, character_ngram_frequencies("é猫é猫é", 2).unwrap());
        assert_eq!(result[0].terms, ["é猫"]);
        assert_eq!(result[1].frequency, 0.5);
        assert!(character_ngram_frequencies("猫", 2).unwrap().is_empty());
        assert!(character_ngram_frequencies("", 0).is_err());
        assert!(token_ngram_frequencies("a", 2, &Default::default())
            .unwrap()
            .is_empty());
    }

    #[test]
    fn counts_token_ngram_frequencies() {
        let ngrams =
            token_ngram_frequencies("red blue red blue green", 2, &Default::default()).unwrap();
        assert_eq!(ngrams[0].terms, vec!["red", "blue"]);
        assert_eq!(ngrams[0].count, 2);
    }

    #[test]
    fn counts_character_ngram_frequencies() {
        let ngrams = character_ngram_frequencies("ababa", 2).unwrap();
        assert_eq!(ngrams[0].terms, vec!["ab"]);
        assert_eq!(ngrams[0].count, 2);
    }

    #[test]
    fn builds_unique_token_shingles_from_normalized_tokens() {
        let shingles = token_shingles(
            "Rust, cargo, rust tests",
            2,
            &TextProcessingOptions::default(),
        )
        .unwrap();
        assert_eq!(shingles.len(), 3);
        assert!(shingles.contains(&vec!["rust".to_string(), "cargo".to_string()]));
        assert!(shingles.contains(&vec!["cargo".to_string(), "rust".to_string()]));
        assert!(shingles.contains(&vec!["rust".to_string(), "tests".to_string()]));
    }

    #[test]
    fn computes_token_shingle_jaccard_similarity() {
        let similarity = token_shingle_similarity(
            "rust cargo builds crates",
            "rust cargo runs tests",
            2,
            &TextProcessingOptions::default(),
        )
        .unwrap();
        assert_eq!(similarity.left_count, 3);
        assert_eq!(similarity.right_count, 3);
        assert_eq!(similarity.intersection_count, 1);
        assert_eq!(similarity.union_count, 5);
        assert!((similarity.jaccard - 0.2).abs() < 0.001);
    }

    #[test]
    fn computes_character_shingle_jaccard_similarity() {
        let similarity = character_shingle_similarity("banana", "bandana", 2).unwrap();
        assert_eq!(similarity.intersection_count, 3);
        assert_eq!(similarity.union_count, 5);
        assert!((similarity.jaccard - 0.6).abs() < 0.001);
    }

    #[test]
    fn computes_readability_summary() {
        let summary = readability_summary("One sentence. Two words here.", &Default::default());
        assert_eq!(summary.sentence_count, 2);
        assert_eq!(summary.word_count, 5);
    }

    #[test]
    fn stems_terms_after_stop_word_filtering() {
        let mut options = StemOptions {
            min_term_len: 3,
            ..StemOptions::default()
        };
        options.stop_words.terms.insert("running".to_string());
        let stems = stem_terms("running tested tests cities", &options);
        assert_eq!(stems, vec!["test", "test", "city"]);
    }

    #[test]
    fn ranks_extractive_summary_sentences() {
        let summary = extractive_summary(
            "Rust builds reliable tools. Bananas are yellow. Rust tools ship reliable crates.",
            &ExtractiveSummaryOptions {
                max_sentences: 1,
                min_sentence_words: 3,
                ..ExtractiveSummaryOptions::default()
            },
        )
        .unwrap();
        assert_eq!(summary.len(), 1);
        assert!(summary[0].text.contains("Rust"));
        assert!(summary[0].score > 1.0);
    }

    #[test]
    fn diversity_summary_limits_redundant_sentences() {
        let summary = diverse_extractive_summary(
            "Rust video analysis finds scenes. Rust video analysis finds motion. Audio cues help reports.",
            &ExtractiveSummaryOptions {
                max_sentences: 2,
                min_sentence_words: 3,
                ..ExtractiveSummaryOptions::default()
            },
            0.7,
        )
        .unwrap();
        assert_eq!(summary.len(), 2);
    }

    #[test]
    fn tfidf_and_bm25_share_token_processing() {
        let options = CorpusOptions::default();
        let mut tfidf = TfIdfCorpus::new(options.clone());
        let mut bm25 = Bm25Corpus::new(Bm25Options {
            min_term_len: options.min_term_len,
            stop_words: options.stop_words.clone(),
            ..Bm25Options::default()
        });

        tfidf
            .add_document("doc-1", "Rust, rust! Cargo builds.")
            .unwrap();
        bm25.add_document("doc-1", "Rust, rust! Cargo builds.")
            .unwrap();

        assert_eq!(tfidf.documents()[0].term_counts["rust"], 2);
        assert_eq!(bm25.documents()[0].term_counts["rust"], 2);
    }
}
