#![doc = include_str!("../README.md")]

mod annotation;
pub mod contracts;
mod document;
mod normalize;
pub mod operations;
mod sentences;
mod span;
mod statistics;
pub mod surface;
mod tokenize;

pub use annotation::{
    build_annotation_graph, build_annotation_graph_from_parts, AnnotatedParagraph,
    AnnotatedSentence, AnnotationConfidence, AnnotationId, AnnotationProvenance, CanonicalToken,
    TextAnnotationGraph, TextSpanRef,
};
pub use contracts::{
    AsTextSegmentContract, IntoTextDocumentContract, TextAnnotationSpan, TextDocumentContract,
    TextProvenance, TextSegmentContract, TextSourceRef, TimebaseContract, TimestampContract,
};
pub use document::{
    segment_document_id, OwnedTextDocument, OwnedTextSegment, TextDocument, TextSegment,
};
pub use media_core::{AnalysisEvent, DetectError, Result, Timebase, Timestamp};
pub use normalize::{find_caseless, normalize_text, normalize_whitespace};
pub use sentences::{
    split_paragraphs, split_sentence_spans, split_sentence_spans_with_abbreviations,
    split_sentences, Paragraph, Sentence,
};
pub use span::TextSpan;
pub use statistics::{
    detailed_text_stats, detect_script_profile, text_stats, word_counts, DetailedTextStats,
    ScriptProfile, TextStats,
};
pub use tokenize::{
    segment_graphemes, segment_words, tokenize, tokenize_words, GraphemeSpan, TextBoundaryOptions,
    TextProcessingOptions, Token, TokenKind, WordSegment,
};
