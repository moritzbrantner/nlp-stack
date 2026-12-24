//! Whisper and WhisperX JSON.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::Value;

use crate::{
    Result, TranscriptCharContract, TranscriptSegment, TranscriptSegmentContract,
    TranscriptWordContract, TranscriptionContract, TranscriptionError, TranscriptionResult,
};

#[derive(Debug, Deserialize)]
struct WhisperOutput {
    text: Option<String>,
    language: Option<String>,
    #[serde(default)]
    segments: Vec<WhisperSegment>,
}

#[derive(Debug, Deserialize)]
struct WhisperSegment {
    id: Option<u64>,
    start: Option<f64>,
    end: Option<f64>,
    text: String,
    #[serde(default)]
    avg_logprob: Option<f32>,
    #[serde(default)]
    no_speech_prob: Option<f32>,
}

/// Parses parse whisper JSON.
pub fn parse_whisper_json(bytes: &[u8]) -> Result<TranscriptionResult> {
    let parsed: WhisperOutput = serde_json::from_slice(bytes)?;
    let segments = parsed
        .segments
        .into_iter()
        .enumerate()
        .map(|(index, segment)| TranscriptSegment {
            index: segment.id.unwrap_or(index as u64),
            start_seconds: segment.start,
            end_seconds: segment.end,
            text: segment.text.trim().to_string(),
            language: parsed.language.clone(),
            speaker: None,
            confidence: whisper_confidence(segment.avg_logprob, segment.no_speech_prob),
            is_final: true,
        })
        .collect::<Vec<_>>();
    Ok(TranscriptionResult {
        text: parsed.text.map(|text| text.trim().to_string()),
        language: parsed.language,
        segments,
        source: None,
    })
}

/// Parses WhisperX JSON into the shared transcription contract.
pub fn parse_whisperx_json(bytes: &[u8]) -> Result<TranscriptionContract> {
    let value: Value = serde_json::from_slice(bytes)?;
    let object = value.as_object().ok_or_else(|| {
        TranscriptionError::InvalidTranscript("WhisperX JSON must be an object".to_string())
    })?;
    let language = object
        .get("language")
        .and_then(Value::as_str)
        .map(str::to_string);
    let text = object
        .get("text")
        .and_then(Value::as_str)
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty());
    let source = object
        .get("source")
        .and_then(Value::as_str)
        .map(str::to_string);
    let mut attributes = unknown_attributes(
        object,
        &["language", "text", "source", "segments", "word_segments"],
    );
    if let Some(count) = object.get("segment_count").and_then(Value::as_u64) {
        attributes.insert("segment_count".to_string(), count.to_string());
    }

    let mut segments = object
        .get("segments")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            TranscriptionError::InvalidTranscript(
                "WhisperX JSON must include a segments array".to_string(),
            )
        })?
        .iter()
        .enumerate()
        .map(|(index, segment)| whisperx_segment(segment, index as u64, language.clone()))
        .collect::<Result<Vec<_>>>()?;

    if segments.iter().all(|segment| segment.words.is_empty()) {
        if let Some(words) = object.get("word_segments").and_then(Value::as_array) {
            attach_flat_whisperx_words(&mut segments, words)?;
        }
    }

    let mut contract = TranscriptionContract {
        text,
        language,
        segments,
        source,
        attributes,
    }
    .normalized()?;
    for segment in &mut contract.segments {
        if segment.speaker.is_none() {
            segment.speaker = infer_segment_speaker(&segment.words);
        }
    }
    contract.validate_strict()?;
    Ok(contract)
}

fn whisperx_segment(
    value: &Value,
    fallback_index: u64,
    language: Option<String>,
) -> Result<TranscriptSegmentContract> {
    let object = value.as_object().ok_or_else(|| {
        TranscriptionError::InvalidTranscript("WhisperX segment must be an object".to_string())
    })?;
    let mut segment = TranscriptSegmentContract::new(
        object
            .get("id")
            .or_else(|| object.get("index"))
            .and_then(Value::as_u64)
            .unwrap_or(fallback_index),
        object
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default(),
    );
    segment.start_seconds = number_field(object, &["start", "start_seconds", "startSeconds"]);
    segment.end_seconds = number_field(object, &["end", "end_seconds", "endSeconds"]);
    segment.language = object
        .get("language")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or(language);
    segment.speaker = object
        .get("speaker")
        .or_else(|| object.get("speaker_label"))
        .or_else(|| object.get("speakerLabel"))
        .and_then(Value::as_str)
        .map(str::to_string);
    segment.confidence = confidence_field(
        object,
        &["confidence", "score", "avg_logprob", "no_speech_prob"],
    );
    segment.words = object
        .get("words")
        .or_else(|| object.get("word_segments"))
        .and_then(Value::as_array)
        .map(|words| {
            words
                .iter()
                .map(whisperx_word)
                .collect::<Result<Vec<TranscriptWordContract>>>()
        })
        .transpose()?
        .unwrap_or_default();
    segment.chars = object
        .get("chars")
        .or_else(|| object.get("characters"))
        .and_then(Value::as_array)
        .map(|chars| {
            chars
                .iter()
                .map(whisperx_char)
                .collect::<Result<Vec<TranscriptCharContract>>>()
        })
        .transpose()?
        .unwrap_or_default();
    if segment.speaker.is_none() {
        segment.speaker = infer_segment_speaker(&segment.words);
    }
    segment.attributes = unknown_attributes(
        object,
        &[
            "id",
            "index",
            "start",
            "start_seconds",
            "startSeconds",
            "end",
            "end_seconds",
            "endSeconds",
            "text",
            "language",
            "speaker",
            "speaker_label",
            "speakerLabel",
            "confidence",
            "score",
            "avg_logprob",
            "no_speech_prob",
            "words",
            "word_segments",
            "chars",
            "characters",
        ],
    );
    Ok(segment)
}

fn whisperx_word(value: &Value) -> Result<TranscriptWordContract> {
    let object = value.as_object().ok_or_else(|| {
        TranscriptionError::InvalidTranscript("WhisperX word must be an object".to_string())
    })?;
    Ok(TranscriptWordContract {
        text: object
            .get("word")
            .or_else(|| object.get("text"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        start_seconds: number_field(object, &["start", "start_seconds", "startSeconds"]),
        end_seconds: number_field(object, &["end", "end_seconds", "endSeconds"]),
        confidence: confidence_field(object, &["confidence", "score", "probability"]),
        speaker: object
            .get("speaker")
            .or_else(|| object.get("speaker_label"))
            .or_else(|| object.get("speakerLabel"))
            .and_then(Value::as_str)
            .map(str::to_string),
        attributes: unknown_attributes(
            object,
            &[
                "word",
                "text",
                "start",
                "start_seconds",
                "startSeconds",
                "end",
                "end_seconds",
                "endSeconds",
                "confidence",
                "score",
                "probability",
                "speaker",
                "speaker_label",
                "speakerLabel",
            ],
        ),
    })
}

fn whisperx_char(value: &Value) -> Result<TranscriptCharContract> {
    let object = value.as_object().ok_or_else(|| {
        TranscriptionError::InvalidTranscript("WhisperX char must be an object".to_string())
    })?;
    Ok(TranscriptCharContract {
        character: object
            .get("char")
            .or_else(|| object.get("character"))
            .or_else(|| object.get("text"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        start_seconds: number_field(object, &["start", "start_seconds", "startSeconds"]),
        end_seconds: number_field(object, &["end", "end_seconds", "endSeconds"]),
        confidence: confidence_field(object, &["confidence", "score", "probability"]),
        attributes: unknown_attributes(
            object,
            &[
                "char",
                "character",
                "text",
                "start",
                "start_seconds",
                "startSeconds",
                "end",
                "end_seconds",
                "endSeconds",
                "confidence",
                "score",
                "probability",
            ],
        ),
    })
}

fn attach_flat_whisperx_words(
    segments: &mut [TranscriptSegmentContract],
    words: &[Value],
) -> Result<()> {
    for value in words {
        let word = whisperx_word(value)?;
        let midpoint = match (word.start_seconds, word.end_seconds) {
            (Some(start), Some(end)) => Some((start + end) * 0.5),
            (Some(start), None) => Some(start),
            (None, Some(end)) => Some(end),
            (None, None) => None,
        };
        let Some(segment) = segments.iter_mut().find(|segment| {
            midpoint
                .zip(segment.start_seconds.zip(segment.end_seconds))
                .map(|(midpoint, (start, end))| midpoint >= start && midpoint <= end)
                .unwrap_or(false)
        }) else {
            continue;
        };
        segment.words.push(word);
    }
    for segment in segments {
        if segment.speaker.is_none() {
            segment.speaker = infer_segment_speaker(&segment.words);
        }
    }
    Ok(())
}

fn infer_segment_speaker(words: &[TranscriptWordContract]) -> Option<String> {
    let mut scores: BTreeMap<&str, (f64, usize)> = BTreeMap::new();
    for word in words {
        let Some(speaker) = word
            .speaker
            .as_deref()
            .filter(|speaker| !speaker.is_empty())
        else {
            continue;
        };
        let duration = word
            .start_seconds
            .zip(word.end_seconds)
            .map(|(start, end)| (end - start).max(0.0))
            .filter(|duration| duration.is_finite() && *duration > 0.0)
            .unwrap_or(1.0);
        let entry = scores.entry(speaker).or_insert((0.0, 0));
        entry.0 += duration;
        entry.1 += 1;
    }
    scores
        .into_iter()
        .max_by(|left, right| {
            left.1
                 .0
                .total_cmp(&right.1 .0)
                .then(left.1 .1.cmp(&right.1 .1))
                .then_with(|| right.0.cmp(left.0))
        })
        .map(|(speaker, _)| speaker.to_string())
}

fn unknown_attributes(
    object: &serde_json::Map<String, Value>,
    known_fields: &[&str],
) -> BTreeMap<String, String> {
    object
        .iter()
        .filter(|(key, _)| !known_fields.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), json_attribute(value)))
        .collect()
}

fn json_attribute(value: &Value) -> String {
    match value {
        Value::String(value) => value.clone(),
        Value::Number(value) => value.to_string(),
        Value::Bool(value) => value.to_string(),
        Value::Null => "null".to_string(),
        other => other.to_string(),
    }
}

fn number_field(object: &serde_json::Map<String, Value>, names: &[&str]) -> Option<f64> {
    names
        .iter()
        .find_map(|name| object.get(*name).and_then(Value::as_f64))
        .filter(|value| value.is_finite())
}

fn confidence_field(object: &serde_json::Map<String, Value>, names: &[&str]) -> Option<f32> {
    for name in names {
        let Some(value) = object.get(*name).and_then(Value::as_f64) else {
            continue;
        };
        if !value.is_finite() {
            continue;
        }
        return match *name {
            "avg_logprob" => Some(value.exp().clamp(0.0, 1.0) as f32),
            "no_speech_prob" => Some((1.0 - value).clamp(0.0, 1.0) as f32),
            _ => Some(value.clamp(0.0, 1.0) as f32),
        };
    }
    None
}

fn whisper_confidence(avg_logprob: Option<f32>, no_speech_prob: Option<f32>) -> Option<f32> {
    avg_logprob
        .map(|log_probability| log_probability.exp().clamp(0.0, 1.0))
        .or(no_speech_prob.map(|probability| 1.0 - probability))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_whisper_json() {
        let parsed = parse_whisper_json(
            br#"{"text":"hello world","language":"en","segments":[{"id":7,"start":0.0,"end":1.5,"text":" hello"}]}"#,
        )
        .unwrap();

        assert_eq!(parsed.text.as_deref(), Some("hello world"));
        assert_eq!(parsed.language.as_deref(), Some("en"));
        assert_eq!(parsed.segments[0].index, 7);
        assert_eq!(parsed.segments[0].start_seconds, Some(0.0));
    }

    #[test]
    fn parses_whisperx_segment_chars_and_preserves_unknown_fields() {
        let parsed = parse_whisperx_json(
            br#"{
                "text": "hi",
                "language": "en",
                "segments": [{
                    "id": 0,
                    "start": 1.0,
                    "end": 2.0,
                    "text": "hi",
                    "chars": [
                        {"char": "h", "start": 1.1, "end": 1.2, "score": 0.9, "extra": "kept"},
                        {"char": "i", "start": 1.2, "end": 1.3, "score": 0.8}
                    ]
                }]
            }"#,
        )
        .unwrap();

        let chars = &parsed.segments[0].chars;
        assert_eq!(chars.len(), 2);
        assert_eq!(chars[0].character, "h");
        assert_eq!(chars[0].start_seconds, Some(1.1));
        assert_eq!(chars[0].end_seconds, Some(1.2));
        assert_eq!(chars[0].confidence, Some(0.9));
        assert_eq!(
            chars[0].attributes.get("extra").map(String::as_str),
            Some("kept")
        );
    }

    #[test]
    fn whisper_log_probability_becomes_a_probability() {
        let parsed = parse_whisper_json(
            br#"{"segments":[{"start":0.0,"end":1.0,"text":"hi","avg_logprob":-0.25,"no_speech_prob":0.1}]}"#,
        )
        .unwrap();
        let contract = TranscriptionContract::from(parsed);
        let confidence = contract.segments[0].confidence.unwrap();
        assert!((confidence - 0.7788).abs() < 1e-4, "{confidence}");
    }
}
