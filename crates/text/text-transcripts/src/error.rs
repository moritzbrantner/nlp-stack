use thiserror::Error;

#[derive(Debug, Error)]
/// Variants describing transcription error.
pub enum TranscriptionError {
    #[error("I/O error: {0}")]
    /// The I/O variant.
    Io(#[from] std::io::Error),
    #[error("invalid transcript JSON: {0}")]
    /// The JSON variant.
    Json(#[from] serde_json::Error),
    #[error("invalid transcript: {0}")]
    /// The invalid transcript variant.
    InvalidTranscript(String),
    #[error("{0}")]
    /// The detect variant.
    Detect(#[from] text_core::DetectError),
}

/// Type alias for result.
pub type Result<T> = std::result::Result<T, TranscriptionError>;
