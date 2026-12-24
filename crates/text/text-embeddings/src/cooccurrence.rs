//! Co-occurrence term statistics. Counting only, no embedding model.

use std::collections::BTreeMap;

use text_core::{tokenize_words, Result};

use crate::invalid_argument;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Data type for cooccurrence config.
pub struct CooccurrenceConfig {
    /// The window size value.
    pub window_size: usize,
    /// The min term len value.
    pub min_term_len: usize,
}

impl Default for CooccurrenceConfig {
    fn default() -> Self {
        Self {
            window_size: 4,
            min_term_len: 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for related term.
pub struct RelatedTerm {
    /// The term value.
    pub term: String,
    /// Number of items represented by this value.
    pub count: usize,
    /// Score assigned to this value.
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for cooccurrence graph.
pub struct CooccurrenceGraph {
    /// The config value.
    pub config: CooccurrenceConfig,
    term_counts: BTreeMap<String, usize>,
    pair_counts: BTreeMap<(String, String), usize>,
}

impl Default for CooccurrenceGraph {
    fn default() -> Self {
        Self::new(CooccurrenceConfig::default()).expect("default cooccurrence config is valid")
    }
}

impl CooccurrenceGraph {
    /// Creates a new value.
    pub fn new(config: CooccurrenceConfig) -> Result<Self> {
        if config.window_size == 0 {
            return Err(invalid_argument(
                "cooccurrence window size must be greater than zero",
            ));
        }
        Ok(Self {
            config,
            term_counts: BTreeMap::new(),
            pair_counts: BTreeMap::new(),
        })
    }

    /// Returns term counts.
    pub fn term_counts(&self) -> &BTreeMap<String, usize> {
        &self.term_counts
    }

    /// Returns pair counts.
    pub fn pair_counts(&self) -> &BTreeMap<(String, String), usize> {
        &self.pair_counts
    }

    /// Returns train text.
    pub fn train_text(&mut self, text: &str) {
        let tokens = tokenize_words(text)
            .into_iter()
            .filter(|term| term.chars().count() >= self.config.min_term_len)
            .collect::<Vec<_>>();
        self.train_tokens(&tokens);
    }

    /// Returns train tokens.
    pub fn train_tokens(&mut self, tokens: &[String]) {
        for token in tokens {
            *self.term_counts.entry(token.clone()).or_insert(0) += 1;
        }
        for start in 0..tokens.len() {
            let end = (start + self.config.window_size + 1).min(tokens.len());
            for right in start + 1..end {
                if tokens[start] == tokens[right] {
                    continue;
                }
                let pair = ordered_pair(&tokens[start], &tokens[right]);
                *self.pair_counts.entry(pair).or_insert(0) += 1;
            }
        }
    }

    /// Returns related terms.
    pub fn related_terms(&self, term: &str, limit: usize) -> Vec<RelatedTerm> {
        let normalized = term.to_lowercase();
        let base_count = self
            .term_counts
            .get(&normalized)
            .copied()
            .unwrap_or(0)
            .max(1) as f32;
        let mut related = Vec::new();
        for ((left, right), count) in &self.pair_counts {
            let other = if left == &normalized {
                Some(right)
            } else if right == &normalized {
                Some(left)
            } else {
                None
            };
            if let Some(other) = other {
                let other_count = self.term_counts.get(other).copied().unwrap_or(0).max(1) as f32;
                related.push(RelatedTerm {
                    term: other.clone(),
                    count: *count,
                    score: *count as f32 / (base_count * other_count).sqrt(),
                });
            }
        }
        related.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| right.count.cmp(&left.count))
                .then_with(|| left.term.cmp(&right.term))
        });
        if limit > 0 {
            related.truncate(limit);
        }
        related
    }
}

fn ordered_pair(left: &str, right: &str) -> (String, String) {
    if left <= right {
        (left.to_string(), right.to_string())
    } else {
        (right.to_string(), left.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_related_terms_from_context_windows() {
        let mut graph = CooccurrenceGraph::default();
        graph.train_text("rust cargo build rust cargo test rust ownership");

        let related = graph.related_terms("rust", 2);
        assert_eq!(related[0].term, "cargo");
    }

    #[test]
    fn cooccurrence_graph_filters_short_terms_and_validates_window() {
        assert!(CooccurrenceGraph::new(CooccurrenceConfig {
            window_size: 0,
            min_term_len: 1,
        })
        .is_err());

        let mut graph = CooccurrenceGraph::new(CooccurrenceConfig {
            window_size: 1,
            min_term_len: 4,
        })
        .unwrap();
        graph.train_text("AI rust ML cargo rust");

        assert_eq!(graph.term_counts().get("ai"), None);
        assert_eq!(graph.term_counts().get("ml"), None);
        assert_eq!(
            graph
                .pair_counts()
                .get(&("cargo".to_string(), "rust".to_string())),
            Some(&2)
        );
    }
}
