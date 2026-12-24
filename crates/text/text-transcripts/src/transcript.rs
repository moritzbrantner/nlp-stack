//! Transcript segments and results shared by every format.

use std::collections::BTreeMap;
use std::fmt;

use text_core::OwnedTextSegment;

use crate::{Result, TranscriptSegmentContract, TranscriptionContract};

#[derive(Debug, Clone, PartialEq)]
/// Data type for transcript segment.
pub struct TranscriptSegment {
    /// The index value.
    pub index: u64,
    /// The start seconds value.
    pub start_seconds: Option<f64>,
    /// The end seconds value.
    pub end_seconds: Option<f64>,
    /// Text content for this value.
    pub text: String,
    /// Language tag for this value.
    pub language: Option<String>,
    /// The speaker value.
    pub speaker: Option<String>,
    /// Confidence score for this value.
    pub confidence: Option<f32>,
    /// The is final value.
    pub is_final: bool,
}

impl TranscriptSegment {
    /// Returns metadata.
    pub fn metadata(&self) -> BTreeMap<String, String> {
        let mut metadata = BTreeMap::new();
        insert_optional(&mut metadata, "language", self.language.as_deref());
        insert_optional(&mut metadata, "speaker", self.speaker.as_deref());
        insert_optional_number(&mut metadata, "start_seconds", self.start_seconds);
        insert_optional_number(&mut metadata, "end_seconds", self.end_seconds);
        insert_optional_display(&mut metadata, "confidence", self.confidence);
        metadata
    }

    /// Returns metadata with source.
    pub fn metadata_with_source(&self, source: impl Into<String>) -> BTreeMap<String, String> {
        let mut metadata = self.metadata();
        let source = source.into();
        if !source.is_empty() {
            metadata.insert("source".to_string(), source);
        }
        metadata
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for transcription result.
pub struct TranscriptionResult {
    /// Text content for this value.
    pub text: Option<String>,
    /// Language tag for this value.
    pub language: Option<String>,
    /// The segments value.
    pub segments: Vec<TranscriptSegment>,
    /// The source value.
    pub source: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
/// Optional word-level transcript timing.
pub struct TranscriptWord {
    /// Word text.
    pub text: String,
    /// Optional start time in seconds.
    pub start_seconds: Option<f64>,
    /// Optional end time in seconds.
    pub end_seconds: Option<f64>,
    /// Optional confidence.
    pub confidence: Option<f32>,
}

/// Normalizes an existing transcription contract.
pub fn normalize_transcription_contract(
    contract: TranscriptionContract,
) -> Result<TranscriptionContract> {
    contract.normalized()
}

/// Builds and normalizes a transcription contract from imported transcript segments.
pub fn normalize_imported_segments(
    source: Option<String>,
    language: Option<String>,
    segments: Vec<TranscriptSegmentContract>,
) -> Result<TranscriptionContract> {
    TranscriptionContract::from_segments(source, language, segments)
}

/// Returns segment to owned text segment.
pub fn segment_to_owned_text_segment(segment: &TranscriptSegment) -> OwnedTextSegment {
    text_core::TextSegmentContract::from(TranscriptSegmentContract::from(segment))
        .to_owned_text_segment()
}

fn insert_optional(metadata: &mut BTreeMap<String, String>, key: &str, value: Option<&str>) {
    if let Some(value) = value {
        metadata.insert(key.to_string(), value.to_string());
    }
}

fn insert_optional_number(metadata: &mut BTreeMap<String, String>, key: &str, value: Option<f64>) {
    insert_optional_display(metadata, key, value);
}

fn insert_optional_display<T: fmt::Display>(
    metadata: &mut BTreeMap<String, String>,
    key: &str,
    value: Option<T>,
) {
    if let Some(value) = value {
        metadata.insert(key.to_string(), value.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{text_segment_contract_with_source, TranscriptCharContract};

    #[test]
    fn normalization_keeps_chars_and_strict_validation_checks_bounds() {
        let mut segment = TranscriptSegmentContract::new(0, " hello ");
        segment.start_seconds = Some(0.0);
        segment.end_seconds = Some(1.0);
        segment.chars.push(TranscriptCharContract {
            character: "h".to_string(),
            start_seconds: Some(0.1),
            end_seconds: Some(0.2),
            confidence: Some(0.5),
            attributes: BTreeMap::new(),
        });

        let normalized = TranscriptionContract::new(vec![segment])
            .normalized()
            .unwrap();
        assert_eq!(normalized.segments[0].text, "hello");
        assert_eq!(normalized.segments[0].chars.len(), 1);
        normalized.validate_strict().unwrap();

        let mut invalid = normalized.clone();
        invalid.segments[0].chars[0].end_seconds = Some(1.1);
        let error = invalid.validate_strict().unwrap_err().to_string();
        assert!(error.contains("transcript char end_seconds"));
    }

    #[test]
    fn converts_segment_timestamp() {
        let segment = TranscriptSegment {
            index: 2,
            start_seconds: Some(1.25),
            end_seconds: Some(2.0),
            text: "hello".to_string(),
            language: Some("en".to_string()),
            speaker: None,
            confidence: None,
            is_final: true,
        };
        let owned = segment_to_owned_text_segment(&segment);
        assert_eq!(owned.segment_index, 2);
        assert_eq!(owned.timestamp.unwrap().seconds(), 1.25);
        assert_eq!(owned.language.as_deref(), Some("en"));
    }

    #[test]
    fn transcript_segment_metadata_preserves_optional_fields() {
        let segment = TranscriptSegment {
            index: 2,
            start_seconds: Some(1.25),
            end_seconds: Some(2.0),
            text: "hello".to_string(),
            language: Some("en".to_string()),
            speaker: Some("speaker-1".to_string()),
            confidence: Some(0.75),
            is_final: true,
        };

        let metadata = segment.metadata_with_source("fixture.srt");

        assert_eq!(metadata["language"], "en");
        assert_eq!(metadata["speaker"], "speaker-1");
        assert_eq!(metadata["start_seconds"], "1.25");
        assert_eq!(metadata["end_seconds"], "2");
        assert_eq!(metadata["confidence"], "0.75");
        assert_eq!(metadata["source"], "fixture.srt");
    }

    #[test]
    fn builds_text_segment_contract_with_source() {
        let mut segment = TranscriptSegmentContract::new(7, "hello source");
        segment.start_seconds = Some(1.25);
        segment.end_seconds = Some(2.5);
        segment.language = Some("en".to_string());

        let contract = text_segment_contract_with_source(
            &segment,
            "stream-1",
            "caption_manual",
            "https://example.test/video",
        );

        assert_eq!(contract.stream_id.as_deref(), Some("stream-1"));
        assert_eq!(contract.segment_index, 7);
        assert_eq!(contract.language.as_deref(), Some("en"));
        assert_eq!(contract.duration_seconds, Some(1.25));
        let source = contract.source.unwrap();
        assert_eq!(source.source_id.as_deref(), Some("stream-1"));
        assert_eq!(source.source_kind.as_deref(), Some("caption_manual"));
        assert_eq!(source.uri.as_deref(), Some("https://example.test/video"));
        assert_eq!(source.duration_seconds, Some(1.25));
    }
}
