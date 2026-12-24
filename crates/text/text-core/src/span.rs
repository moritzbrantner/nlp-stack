//! UTF-8 half-open byte spans, the canonical text coordinates.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
/// Half-open UTF-8 byte span into a text buffer.
pub struct TextSpan {
    /// Inclusive byte offset.
    pub byte_start: usize,
    /// Exclusive byte offset.
    pub byte_end: usize,
}

pub(crate) fn span_for(text: &str, byte_start: usize, byte_end: usize) -> TextSpan {
    TextSpan::from_byte_range(text, byte_start, byte_end)
        .expect("text-core derives spans only from UTF-8 character boundaries")
}

pub(crate) fn span_is_inside(inner: TextSpan, outer: TextSpan) -> bool {
    inner.byte_start >= outer.byte_start && inner.byte_end <= outer.byte_end
}
