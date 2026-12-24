//! Annotation identity, confidence and provenance, and the token/sentence/paragraph graph.

use serde::{Deserialize, Serialize};

use crate::span::span_is_inside;
use crate::{
    split_paragraphs, split_sentence_spans, tokenize, Paragraph, Sentence, TextProcessingOptions,
    TextSpan, Token, TokenKind,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
/// Data type for annotation identifier.
pub struct AnnotationId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
/// Confidence score normalized into the inclusive range `0.0..=1.0`.
pub struct AnnotationConfidence(f32);

impl AnnotationConfidence {
    /// Creates a clamped confidence score; non-finite inputs become `0.0`.
    pub fn new(value: f32) -> Self {
        let value = if value.is_finite() {
            value.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self(value)
    }

    /// Returns the normalized confidence value.
    pub fn get(self) -> f32 {
        self.0
    }
}

impl Default for AnnotationConfidence {
    fn default() -> Self {
        Self(1.0)
    }
}

impl From<f32> for AnnotationConfidence {
    fn from(value: f32) -> Self {
        Self::new(value)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
/// Semantic origin of an annotation.
///
/// Concrete runtime or backend facts (ONNX, Candle, CUDA, tokenizer bundles,
/// external services) belong to the producing capability's execution
/// metadata, not to this enum.
pub enum AnnotationProvenance {
    /// Directly observed in the source data without interpretation.
    Observed,
    /// Produced by fixed, deterministic rules (tokenization, segmentation, exact
    /// pattern matching), not a learned model. Serialized `RuleBased`; the pre-#186
    /// name `Heuristic` still deserializes.
    #[serde(alias = "Heuristic")]
    RuleBased,
    /// Produced by a learned model (including model tokenizers).
    Model,
    /// Computed from other annotations or values.
    Derived,
    /// Supplied from outside the process and taken over as-is.
    Imported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for text span ref.
pub struct TextSpanRef {
    /// Identifier for this value.
    pub id: AnnotationId,
    /// The span value.
    pub span: TextSpan,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for canonical token.
pub struct CanonicalToken {
    /// Identifier for this value.
    pub id: AnnotationId,
    /// The span value.
    pub span: TextSpanRef,
    /// Text content for this value.
    pub text: String,
    /// The normalized value.
    pub normalized: String,
    /// The kind value.
    pub kind: TokenKind,
    /// The sentence identifier value.
    pub sentence_id: AnnotationId,
    /// The paragraph identifier value.
    pub paragraph_id: Option<AnnotationId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for annotated sentence.
pub struct AnnotatedSentence {
    /// Identifier for this value.
    pub id: AnnotationId,
    /// The span value.
    pub span: TextSpanRef,
    /// Text content for this value.
    pub text: String,
    /// The token start value.
    pub token_start: usize,
    /// The token end value.
    pub token_end: usize,
    /// The token identifiers value.
    pub token_ids: Vec<AnnotationId>,
    /// The paragraph identifier value.
    pub paragraph_id: Option<AnnotationId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for annotated paragraph.
pub struct AnnotatedParagraph {
    /// Identifier for this value.
    pub id: AnnotationId,
    /// The span value.
    pub span: TextSpanRef,
    /// Text content for this value.
    pub text: String,
    /// The sentence start value.
    pub sentence_start: usize,
    /// The sentence end value.
    pub sentence_end: usize,
    /// The sentence identifiers value.
    pub sentence_ids: Vec<AnnotationId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for text annotation graph.
pub struct TextAnnotationGraph {
    /// Text content for this value.
    pub text: String,
    /// The provenance value.
    pub provenance: AnnotationProvenance,
    /// Confidence score for this value.
    pub confidence: AnnotationConfidence,
    /// The tokens value.
    pub tokens: Vec<CanonicalToken>,
    /// The sentences value.
    pub sentences: Vec<AnnotatedSentence>,
    /// The paragraphs value.
    pub paragraphs: Vec<AnnotatedParagraph>,
}

impl TextAnnotationGraph {
    /// Returns token.
    pub fn token(&self, id: AnnotationId) -> Option<&CanonicalToken> {
        self.tokens.iter().find(|token| token.id == id)
    }

    /// Returns sentence.
    pub fn sentence(&self, id: AnnotationId) -> Option<&AnnotatedSentence> {
        self.sentences.iter().find(|sentence| sentence.id == id)
    }

    /// Returns paragraph.
    pub fn paragraph(&self, id: AnnotationId) -> Option<&AnnotatedParagraph> {
        self.paragraphs.iter().find(|paragraph| paragraph.id == id)
    }
}

/// Builds annotation graph.
pub fn build_annotation_graph(text: &str, options: &TextProcessingOptions) -> TextAnnotationGraph {
    let tokens = tokenize(text, options);
    let sentences = split_sentence_spans(text, options);
    let paragraphs = split_paragraphs(text);
    build_annotation_graph_from_parts(text, &tokens, &sentences, &paragraphs)
}

/// Builds annotation graph from parts.
pub fn build_annotation_graph_from_parts(
    text: &str,
    tokens: &[Token],
    sentences: &[Sentence],
    paragraphs: &[Paragraph],
) -> TextAnnotationGraph {
    let token_id_offset = 0;
    let sentence_id_offset = tokens.len();
    let paragraph_id_offset = tokens.len() + sentences.len();

    let annotated_paragraphs = paragraphs
        .iter()
        .enumerate()
        .map(|(index, paragraph)| {
            let id = AnnotationId(paragraph_id_offset + index);
            let sentence_indices = sentences
                .iter()
                .enumerate()
                .filter(|(_, sentence)| span_is_inside(sentence.span, paragraph.span))
                .map(|(sentence_index, _)| sentence_index)
                .collect::<Vec<_>>();
            let sentence_ids = sentence_indices
                .iter()
                .map(|sentence_index| AnnotationId(sentence_id_offset + sentence_index))
                .collect::<Vec<_>>();
            let sentence_start = sentence_indices.first().copied().unwrap_or(sentences.len());
            let sentence_end = sentence_indices
                .last()
                .map(|index| index + 1)
                .unwrap_or(sentence_start);

            AnnotatedParagraph {
                id,
                span: TextSpanRef {
                    id,
                    span: paragraph.span,
                },
                text: paragraph.text.clone(),
                sentence_start,
                sentence_end,
                sentence_ids,
            }
        })
        .collect::<Vec<_>>();

    let annotated_sentences = sentences
        .iter()
        .enumerate()
        .map(|(sentence_index, sentence)| {
            let id = AnnotationId(sentence_id_offset + sentence_index);
            let token_indices = tokens
                .iter()
                .enumerate()
                .filter(|(_, token)| span_is_inside(token.span, sentence.span))
                .map(|(index, _)| index)
                .collect::<Vec<_>>();
            let paragraph_id = annotated_paragraphs
                .iter()
                .find(|paragraph| span_is_inside(sentence.span, paragraph.span.span))
                .map(|paragraph| paragraph.id);
            AnnotatedSentence {
                id,
                span: TextSpanRef {
                    id,
                    span: sentence.span,
                },
                text: sentence.text.clone(),
                token_start: token_indices.first().copied().unwrap_or(tokens.len()),
                token_end: token_indices
                    .last()
                    .map(|index| index + 1)
                    .unwrap_or(tokens.len()),
                token_ids: token_indices
                    .into_iter()
                    .map(|index| AnnotationId(token_id_offset + index))
                    .collect(),
                paragraph_id,
            }
        })
        .collect::<Vec<_>>();

    let annotated_tokens = tokens
        .iter()
        .enumerate()
        .map(|(token_index, token)| {
            let id = AnnotationId(token_id_offset + token_index);
            let sentence_id = annotated_sentences
                .iter()
                .find(|sentence| span_is_inside(token.span, sentence.span.span))
                .map(|sentence| sentence.id)
                .unwrap_or(AnnotationId(sentence_id_offset));
            let paragraph_id = annotated_paragraphs
                .iter()
                .find(|paragraph| span_is_inside(token.span, paragraph.span.span))
                .map(|paragraph| paragraph.id);
            CanonicalToken {
                id,
                span: TextSpanRef {
                    id,
                    span: token.span,
                },
                text: token.text.clone(),
                normalized: token.normalized.clone(),
                kind: token.kind,
                sentence_id,
                paragraph_id,
            }
        })
        .collect();

    TextAnnotationGraph {
        text: text.to_string(),
        provenance: AnnotationProvenance::RuleBased,
        confidence: AnnotationConfidence::default(),
        tokens: annotated_tokens,
        sentences: annotated_sentences,
        paragraphs: annotated_paragraphs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_annotation_graph_with_stable_cross_references() {
        let graph = build_annotation_graph(
            "Alice launched the API.\n\nBerlin hosted the event.",
            &TextProcessingOptions::default(),
        );
        assert_eq!(graph.tokens.len(), 8);
        assert_eq!(graph.sentences.len(), 2);
        assert_eq!(graph.paragraphs.len(), 2);
        assert_eq!(graph.provenance, AnnotationProvenance::RuleBased);
        assert!(graph.confidence.get() > 0.0);

        let first_sentence = &graph.sentences[0];
        let first_token = graph.token(first_sentence.token_ids[0]).unwrap();
        assert_eq!(first_token.text, "Alice");
        assert_eq!(first_token.sentence_id, first_sentence.id);
        assert_eq!(first_token.paragraph_id, first_sentence.paragraph_id);

        let second_paragraph = &graph.paragraphs[1];
        assert_eq!(second_paragraph.sentence_ids.len(), 1);
        let sentence = graph.sentence(second_paragraph.sentence_ids[0]).unwrap();
        assert_eq!(sentence.text, "Berlin hosted the event.");
    }
}
