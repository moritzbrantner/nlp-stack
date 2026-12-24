#![doc = include_str!("../README.md")]

pub mod contracts;
mod error;
mod file;
mod subtitles;
pub mod surface;
mod transcript;
mod whisper;

pub use contracts::{
    text_segment_contract_with_source, TranscriptCharContract, TranscriptSegmentContract,
    TranscriptWordContract, TranscriptionContract,
};
pub use error::{Result, TranscriptionError};
pub use file::{parse_normalized_transcript_file, parse_transcript_file, TranscriptFormat};
pub use subtitles::{
    format_srt, format_srt_timestamp, format_webvtt, normalize_subtitle_text, parse_plain_lines,
    parse_srt, parse_webvtt, write_srt, SubtitleNormalizationOptions,
};
pub use transcript::{
    normalize_imported_segments, normalize_transcription_contract, segment_to_owned_text_segment,
    TranscriptSegment, TranscriptWord, TranscriptionResult,
};
pub use whisper::{parse_whisper_json, parse_whisperx_json};
