//! Borrowed and owned documents and segments.

use crate::Timestamp;

#[derive(Debug, Clone, Copy)]
/// Borrowed text segment at the boundary between text producers and consumers.
pub struct TextSegment<'a> {
    /// Stable segment index within its source.
    pub segment_index: u64,
    /// Optional media timestamp.
    pub timestamp: Option<Timestamp>,
    /// UTF-8 text content.
    pub text: &'a str,
    /// Optional language tag.
    pub language: Option<&'a str>,
    /// Whether the producer considers this segment final.
    pub is_final: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Owned text segment for source and processing boundaries.
pub struct OwnedTextSegment {
    /// Stable segment index within its source.
    pub segment_index: u64,
    /// Optional media timestamp.
    pub timestamp: Option<Timestamp>,
    /// UTF-8 text content.
    pub text: String,
    /// Optional language tag.
    pub language: Option<String>,
    /// Whether the producer considers this segment final.
    pub is_final: bool,
}

impl OwnedTextSegment {
    /// Creates a final segment without optional timing or language metadata.
    pub fn new(segment_index: u64, text: impl Into<String>) -> Self {
        Self {
            segment_index,
            timestamp: None,
            text: text.into(),
            language: None,
            is_final: true,
        }
    }

    /// Adds a media timestamp.
    pub fn timestamp(mut self, timestamp: Timestamp) -> Self {
        self.timestamp = Some(timestamp);
        self
    }

    /// Adds a language tag.
    pub fn language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Sets whether this segment is final.
    pub fn finality(mut self, is_final: bool) -> Self {
        self.is_final = is_final;
        self
    }

    /// Borrows this value as a segment.
    pub fn as_segment(&self) -> TextSegment<'_> {
        TextSegment {
            segment_index: self.segment_index,
            timestamp: self.timestamp,
            text: &self.text,
            language: self.language.as_deref(),
            is_final: self.is_final,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Borrowed text document used as the lightweight boundary between text crates.
pub struct TextDocument<'a> {
    /// Stable caller-supplied document id.
    pub id: &'a str,
    /// UTF-8 document body.
    pub text: &'a str,
    /// Optional BCP-47-style language hint such as `en`.
    pub language: Option<&'a str>,
    /// Optional media timestamp when this document came from a timed segment.
    pub timestamp: Option<Timestamp>,
}

impl<'a> TextDocument<'a> {
    /// Creates a new value.
    pub fn new(id: &'a str, text: &'a str) -> Self {
        Self {
            id,
            text,
            language: None,
            timestamp: None,
        }
    }

    /// Builds this value from segment identifier.
    pub fn from_segment_id(id: &'a str, segment: &TextSegment<'a>) -> Self {
        Self {
            id,
            text: segment.text,
            language: segment.language,
            timestamp: segment.timestamp,
        }
    }

    /// Builds this value from stream segment.
    pub fn from_stream_segment(stream_id: &str, segment: &TextSegment<'_>) -> OwnedTextDocument {
        OwnedTextDocument::from_stream_segment(stream_id, segment)
    }

    /// Builds a document using `stream_id` directly as the document id.
    ///
    /// Prefer [`TextDocument::from_segment_id`] when the id has already been
    /// chosen, or [`TextDocument::from_stream_segment`] when converting a
    /// stream segment into the canonical `stream_id:segment_index` id.
    pub fn from_segment(stream_id: &'a str, segment: &TextSegment<'a>) -> Self {
        Self {
            id: stream_id,
            text: segment.text,
            language: segment.language,
            timestamp: segment.timestamp,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Owned text document for storage, serialization, and cross-thread workflows.
pub struct OwnedTextDocument {
    /// Stable caller-supplied document id.
    pub id: String,
    /// UTF-8 document body.
    pub text: String,
    /// Optional BCP-47-style language hint such as `en`.
    pub language: Option<String>,
    /// Optional media timestamp when this document came from a timed segment.
    pub timestamp: Option<Timestamp>,
}

impl OwnedTextDocument {
    /// Creates a new value.
    pub fn new(id: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            text: text.into(),
            language: None,
            timestamp: None,
        }
    }

    /// Returns language.
    pub fn language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Returns timestamp.
    pub fn timestamp(mut self, timestamp: Timestamp) -> Self {
        self.timestamp = Some(timestamp);
        self
    }

    /// Builds this value from segment identifier.
    pub fn from_segment_id(id: impl Into<String>, segment: &OwnedTextSegment) -> Self {
        let segment = segment.as_segment();
        Self {
            id: id.into(),
            text: segment.text.to_string(),
            language: segment.language.map(ToString::to_string),
            timestamp: segment.timestamp,
        }
    }

    /// Builds this value from stream segment.
    pub fn from_stream_segment(stream_id: &str, segment: &TextSegment<'_>) -> Self {
        Self {
            id: segment_document_id(stream_id, segment.segment_index),
            text: segment.text.to_string(),
            language: segment.language.map(ToString::to_string),
            timestamp: segment.timestamp,
        }
    }

    /// Builds this value from owned stream segment.
    pub fn from_owned_stream_segment(stream_id: &str, segment: &OwnedTextSegment) -> Self {
        Self::from_stream_segment(stream_id, &segment.as_segment())
    }

    /// Builds a document using the supplied `stream_id` directly as the id.
    ///
    /// Prefer [`OwnedTextDocument::from_segment_id`] when the id has already
    /// been chosen, or [`OwnedTextDocument::from_owned_stream_segment`] for the
    /// canonical `stream_id:segment_index` id.
    pub fn from_segment(stream_id: impl Into<String>, segment: &OwnedTextSegment) -> Self {
        let segment = segment.as_segment();
        Self {
            id: stream_id.into(),
            text: segment.text.to_string(),
            language: segment.language.map(ToString::to_string),
            timestamp: segment.timestamp,
        }
    }

    /// Borrows this value as a document.
    pub fn as_document(&self) -> TextDocument<'_> {
        TextDocument {
            id: &self.id,
            text: &self.text,
            language: self.language.as_deref(),
            timestamp: self.timestamp,
        }
    }
}

/// Returns segment document identifier.
pub fn segment_document_id(stream_id: &str, segment_index: u64) -> String {
    format!("{stream_id}:{segment_index}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_document_ids_include_stream_and_index() {
        assert_eq!(segment_document_id("subs", 7), "subs:7");
    }
}
