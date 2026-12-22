//! Extractive-QA-local tokenizer glue for question/context pairs.

use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use media_core::{DetectError, Result};
use model_runtime::ModelBundle;

use crate::models::QuestionAnsweringTokens;

#[derive(Clone)]
/// Tokenizer file plus the model's maximum token count.
///
/// The tokenizer file is parsed on the first tokenize call and reused afterwards; clones
/// share the parsed tokenizer.
pub(crate) struct TokenizerBundle {
    tokenizer_path: PathBuf,
    max_length: Option<usize>,
    loaded: Arc<OnceLock<tokenizers::Tokenizer>>,
}

impl std::fmt::Debug for TokenizerBundle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TokenizerBundle")
            .field("tokenizer_path", &self.tokenizer_path)
            .field("max_length", &self.max_length)
            .finish_non_exhaustive()
    }
}

impl TokenizerBundle {
    /// Parses the tokenizer file once and returns the shared tokenizer.
    fn tokenizer(&self) -> Result<&tokenizers::Tokenizer> {
        if let Some(tokenizer) = self.loaded.get() {
            return Ok(tokenizer);
        }
        let mut tokenizer = load_tokenizer(&self.tokenizer_path)?;
        // Windowing decides what fits; a limit or padding saved in `tokenizer.json` would cut
        // the context or fill the windows first.
        tokenizer
            .with_padding(None)
            .with_truncation(None)
            .map_err(|err| DetectError::Source(format!("failed to reset truncation: {err}")))?;
        Ok(self.loaded.get_or_init(|| tokenizer))
    }

    /// Uses the bundle's `tokenizer.json`, falling back to a WordPiece `vocab.txt`.
    pub(crate) fn from_bundle(bundle: &ModelBundle) -> Result<Self> {
        let tokenizer_path = bundle
            .file_path("tokenizer.json")
            .or_else(|| bundle.file_path("vocab.txt"))
            .ok_or_else(|| {
                DetectError::InvalidArgument(format!(
                    "model bundle `{}` is missing required tokenizer file `tokenizer.json` or `vocab.txt`",
                    bundle.manifest.name
                ))
            })?;
        Ok(Self {
            tokenizer_path,
            max_length: None,
            loaded: Default::default(),
        })
    }

    pub(crate) fn max_length(mut self, max_length: usize) -> Self {
        self.max_length = Some(max_length);
        self
    }

    /// Tokenizes a `(question, context)` pair. A context that does not fit the model limit
    /// becomes several windows overlapping by up to [`CONTEXT_STRIDE`] tokens, each with the
    /// full question; offsets always point into the whole context.
    pub(crate) fn tokenize_windows(
        &self,
        question: &str,
        context: &str,
    ) -> Result<Vec<QuestionAnsweringTokens>> {
        let encoding = self
            .tokenizer()?
            .encode((question, context), true)
            .map_err(|err| DetectError::Source(format!("failed to tokenize QA pair: {err}")))?;
        let tokens = question_answering_tokens(&encoding);
        let total = tokens.input_ids.len();
        let max_length = self.max_length.unwrap_or(usize::MAX);
        if total <= max_length {
            return Ok(vec![tokens]);
        }
        let is_context = |sequence: &Option<usize>| *sequence == Some(1);
        let start = tokens.sequence_ids.iter().position(is_context);
        let end = tokens.sequence_ids.iter().rposition(is_context);
        let (start, end) = start.zip(end).map_or((total, total), |(a, b)| (a, b + 1));
        let around = total - (end - start);
        let room = max_length.saturating_sub(around);
        if room == 0 {
            return Err(DetectError::InvalidArgument(format!(
                "the question takes {around} of the model's {max_length} tokens, which leaves no room for context"
            )));
        }
        let step = room - CONTEXT_STRIDE.min(room / 2);
        let mut windows = Vec::new();
        for window_start in (start..end).step_by(step) {
            let window_end = (window_start + room).min(end);
            windows.push(keep_window(&tokens, start..end, window_start..window_end));
            if window_end == end {
                break;
            }
        }
        Ok(windows)
    }
}

/// `tokens` with only the `window` part of its `context` tokens.
fn keep_window(
    tokens: &QuestionAnsweringTokens,
    context: Range<usize>,
    window: Range<usize>,
) -> QuestionAnsweringTokens {
    fn keep<T: Copy>(values: &[T], context: &Range<usize>, window: &Range<usize>) -> Vec<T> {
        [
            &values[..context.start],
            &values[window.clone()],
            &values[context.end..],
        ]
        .concat()
    }
    QuestionAnsweringTokens {
        input_ids: keep(&tokens.input_ids, &context, &window),
        attention_mask: keep(&tokens.attention_mask, &context, &window),
        token_type_ids: tokens
            .token_type_ids
            .as_ref()
            .map(|values| keep(values, &context, &window)),
        offsets: keep(&tokens.offsets, &context, &window),
        sequence_ids: keep(&tokens.sequence_ids, &context, &window),
    }
}

/// Tokens two neighbouring context windows share, so an answer cut by one window is whole in
/// the next (the Hugging Face question-answering pipeline's default).
const CONTEXT_STRIDE: usize = 128;

fn question_answering_tokens(encoding: &tokenizers::Encoding) -> QuestionAnsweringTokens {
    let widen = |values: &[u32]| {
        values
            .iter()
            .map(|value| i64::from(*value))
            .collect::<Vec<_>>()
    };
    QuestionAnsweringTokens {
        input_ids: widen(encoding.get_ids()),
        attention_mask: widen(encoding.get_attention_mask()),
        token_type_ids: Some(widen(encoding.get_type_ids())),
        offsets: encoding
            .get_offsets()
            .iter()
            .map(|(start, end)| Some((*start, *end)))
            .collect(),
        sequence_ids: encoding.get_sequence_ids(),
    }
}

fn load_tokenizer(path: &Path) -> Result<tokenizers::Tokenizer> {
    if path.file_name().and_then(|value| value.to_str()) == Some("vocab.txt") {
        let vocab_path = path.to_str().ok_or_else(|| {
            DetectError::InvalidArgument(format!(
                "tokenizer vocab path is not valid UTF-8: {}",
                path.display()
            ))
        })?;
        let model = tokenizers::models::wordpiece::WordPiece::from_file(vocab_path)
            .build()
            .map_err(|err| {
                DetectError::Source(format!(
                    "failed to load WordPiece vocab `{}`: {err}",
                    path.display()
                ))
            })?;
        let vocab = tokenizers::Model::get_vocab(&model);
        let cls_id = *vocab.get("[CLS]").unwrap_or(&101);
        let sep_id = *vocab.get("[SEP]").unwrap_or(&102);
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer
            .with_normalizer(Some(bert_normalizer_for_vocab(path)))
            .map_err(|err| {
                DetectError::Source(format!(
                    "failed to configure tokenizer normalizer for `{}`: {err}",
                    path.display()
                ))
            })?;
        tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::bert::BertPreTokenizer));
        tokenizer.with_post_processor(Some(tokenizers::processors::bert::BertProcessing::new(
            ("[SEP]".to_string(), sep_id),
            ("[CLS]".to_string(), cls_id),
        )));
        return Ok(tokenizer);
    }

    tokenizers::Tokenizer::from_file(path).map_err(|err| {
        DetectError::Source(format!(
            "failed to load tokenizer `{}`: {err}",
            path.display()
        ))
    })
}

fn bert_normalizer_for_vocab(path: &Path) -> tokenizers::normalizers::bert::BertNormalizer {
    let config = path
        .parent()
        .map(|parent| parent.join("tokenizer_config.json"))
        .and_then(|path| fs::read_to_string(path).ok())
        .and_then(|contents| serde_json::from_str::<serde_json::Value>(&contents).ok());
    let do_lower_case = config
        .as_ref()
        .and_then(|value| value.get("do_lower_case"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    let strip_accents = config
        .as_ref()
        .and_then(|value| value.get("strip_accents"))
        .and_then(serde_json::Value::as_bool);
    tokenizers::normalizers::bert::BertNormalizer::new(true, true, strip_accents, do_lower_case)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Word-level tokenizer with BERT-style `[CLS] A [SEP] B [SEP]` pairs.
    const PAIR_TOKENIZER: &str = r#"{
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [],
      "normalizer": null,
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": {"type": "BertProcessing", "sep": ["[SEP]", 2], "cls": ["[CLS]", 1]},
      "decoder": null,
      "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "q": 3, "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9}, "unk_token": "[UNK]"}
    }"#;

    fn bundle(tag: &str, max_length: usize) -> TokenizerBundle {
        let directory =
            std::env::temp_dir().join(format!("nlp-qa-windows-{tag}-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let tokenizer_path = directory.join("tokenizer.json");
        fs::write(&tokenizer_path, PAIR_TOKENIZER).unwrap();
        let bundle = TokenizerBundle {
            tokenizer_path,
            max_length: Some(max_length),
            loaded: Default::default(),
        };
        bundle.tokenizer().unwrap();
        fs::remove_dir_all(directory).unwrap();
        bundle
    }

    #[test]
    fn a_long_context_is_covered_by_overlapping_windows() {
        let context = "a b c d e f";
        let windows = bundle("long", 8).tokenize_windows("q", context).unwrap();

        let ids = windows
            .iter()
            .map(|window| window.input_ids.as_slice())
            .collect::<Vec<_>>();
        assert_eq!(
            ids,
            [&[1, 3, 2, 4, 5, 6, 7, 2][..], &[1, 3, 2, 6, 7, 8, 9, 2][..]]
        );
        let last = &windows[1];
        assert_eq!(
            last.token_type_ids.as_deref().unwrap(),
            [0, 0, 0, 1, 1, 1, 1, 1]
        );
        assert_eq!(last.sequence_ids[3..7], [Some(1); 4]);
        let (start, end) = last.offsets[6].unwrap();
        assert_eq!(&context[start..end], "f");
    }

    #[test]
    fn a_fitting_context_is_one_window() {
        let windows = bundle("short", 8).tokenize_windows("q", "a b").unwrap();
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].input_ids, [1, 3, 2, 4, 5, 2]);
        assert_eq!(
            windows[0].token_type_ids.as_deref().unwrap(),
            [0, 0, 0, 1, 1, 1]
        );
    }

    #[test]
    fn a_question_that_fills_the_model_is_an_error() {
        let error = bundle("question", 8)
            .tokenize_windows("q q q q q q", "a")
            .unwrap_err();
        assert!(error.to_string().contains("no room for context"));
    }
}
