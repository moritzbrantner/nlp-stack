//! Transcript files: the format comes from the file extension.

use std::fs;
use std::path::Path;

use crate::{
    normalize_subtitle_text, parse_plain_lines, parse_srt, parse_webvtt, parse_whisper_json,
    Result, SubtitleNormalizationOptions, TranscriptionContract, TranscriptionError,
    TranscriptionResult,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Variants describing transcript format.
pub enum TranscriptFormat {
    /// The plain variant.
    Plain,
    /// The lines variant.
    Lines,
    /// The whisper JSON variant.
    WhisperJson,
    /// The srt variant.
    Srt,
    /// The web vtt variant.
    WebVtt,
}

impl TranscriptFormat {
    /// Infers a transcript format from a file extension.
    pub fn from_extension(extension: &str) -> Option<Self> {
        match extension
            .trim()
            .trim_start_matches('.')
            .to_ascii_lowercase()
            .as_str()
        {
            "txt" | "text" => Some(Self::Plain),
            "lines" => Some(Self::Lines),
            "json" | "whisper" | "whisperjson" | "whisper-json" => Some(Self::WhisperJson),
            "srt" => Some(Self::Srt),
            "vtt" | "webvtt" | "web-vtt" => Some(Self::WebVtt),
            _ => None,
        }
    }
}

/// Parses a transcript file by inferring the format from its extension.
pub fn parse_transcript_file(path: impl AsRef<Path>) -> Result<TranscriptionResult> {
    let path = path.as_ref();
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .ok_or_else(|| {
            TranscriptionError::InvalidTranscript("transcript file missing extension".to_string())
        })?;
    let format = TranscriptFormat::from_extension(extension).ok_or_else(|| {
        TranscriptionError::InvalidTranscript(format!(
            "unsupported transcript file extension `{extension}`"
        ))
    })?;
    let bytes = fs::read(path)?;
    let mut parsed = parse_transcript_bytes(&bytes, format)?;
    parsed.source = Some(path.to_string_lossy().into_owned());
    Ok(parsed)
}

/// Parses and normalizes a transcript file into the stable transcript contract.
pub fn parse_normalized_transcript_file(
    path: impl AsRef<Path>,
    options: SubtitleNormalizationOptions,
) -> Result<TranscriptionContract> {
    let parsed = parse_transcript_file(path)?;
    let mut contract = TranscriptionContract::from(parsed);
    contract.segments = contract
        .segments
        .into_iter()
        .filter_map(|mut segment| {
            segment.text = normalize_subtitle_text(&segment.text, options.clone());
            (!segment.text.is_empty()).then_some(segment)
        })
        .collect();
    contract.text = contract
        .text
        .as_deref()
        .map(|text| normalize_subtitle_text(text, options))
        .filter(|text| !text.is_empty());
    contract.normalized()
}

fn parse_transcript_bytes(bytes: &[u8], format: TranscriptFormat) -> Result<TranscriptionResult> {
    match format {
        TranscriptFormat::Plain | TranscriptFormat::Lines => {
            Ok(parse_plain_lines(&String::from_utf8_lossy(bytes)))
        }
        TranscriptFormat::WhisperJson => parse_whisper_json(bytes),
        TranscriptFormat::Srt => parse_srt(&String::from_utf8_lossy(bytes)),
        TranscriptFormat::WebVtt => parse_webvtt(&String::from_utf8_lossy(bytes)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infers_transcript_format_from_extension() {
        assert_eq!(
            TranscriptFormat::from_extension(".vtt"),
            Some(TranscriptFormat::WebVtt)
        );
        assert_eq!(
            TranscriptFormat::from_extension("SRT"),
            Some(TranscriptFormat::Srt)
        );
        assert_eq!(
            TranscriptFormat::from_extension("json"),
            Some(TranscriptFormat::WhisperJson)
        );
        assert_eq!(TranscriptFormat::from_extension("csv"), None);
    }

    #[test]
    fn parses_and_normalizes_transcript_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample.vtt");
        fs::write(
            &path,
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n<c>Hello&nbsp;file</c>\n",
        )
        .unwrap();

        let parsed =
            parse_normalized_transcript_file(&path, SubtitleNormalizationOptions::default())
                .unwrap();

        assert_eq!(parsed.source.as_deref(), Some(path.to_str().unwrap()));
        assert_eq!(parsed.text.as_deref(), Some("Hello file"));
        assert_eq!(parsed.segments[0].text, "Hello file");
    }
}
