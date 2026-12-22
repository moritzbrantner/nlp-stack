//! Classification-local tokenizer glue for local Candle and ONNX classifiers.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use model_runtime::ModelBundle;
use text_core::{DetectError, Result};

/// Tokenized single text.
#[cfg(feature = "candle")]
pub(crate) struct TokenizedText {
    pub(crate) input_ids: Vec<i64>,
    pub(crate) attention_mask: Vec<i64>,
    pub(crate) token_type_ids: Option<Vec<i64>>,
}

/// Tokenized premise/hypothesis pair.
#[cfg(feature = "onnx")]
pub(crate) struct PairTokens {
    pub(crate) input_ids: Vec<i64>,
    pub(crate) attention_mask: Vec<i64>,
    pub(crate) token_type_ids: Option<Vec<i64>>,
}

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
        if let Some(max_length) = self.max_length {
            // Truncating inside the tokenizer keeps the closing special token and, for a
            // pair, shortens the longer side: a long premise must not push out the
            // hypothesis.
            tokenizer
                .with_truncation(Some(tokenizers::TruncationParams {
                    max_length,
                    ..Default::default()
                }))
                .map_err(|err| {
                    DetectError::Source(format!("failed to configure truncation: {err}"))
                })?;
        }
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

    #[cfg(feature = "candle")]
    pub(crate) fn tokenize(&self, text: &str) -> Result<TokenizedText> {
        let encoding = self
            .tokenizer()?
            .encode(text, true)
            .map_err(|err| DetectError::Source(format!("failed to tokenize text: {err}")))?;
        let (input_ids, attention_mask, token_type_ids) = encoding_ids(&encoding);
        Ok(TokenizedText {
            input_ids,
            attention_mask,
            token_type_ids,
        })
    }

    #[cfg(feature = "onnx")]
    pub(crate) fn tokenize_pair(&self, first: &str, second: &str) -> Result<PairTokens> {
        let encoding = self
            .tokenizer()?
            .encode((first, second), true)
            .map_err(|err| DetectError::Source(format!("failed to tokenize text pair: {err}")))?;
        let (input_ids, attention_mask, token_type_ids) = encoding_ids(&encoding);
        Ok(PairTokens {
            input_ids,
            attention_mask,
            token_type_ids,
        })
    }
}

fn encoding_ids(encoding: &tokenizers::Encoding) -> (Vec<i64>, Vec<i64>, Option<Vec<i64>>) {
    let widen = |values: &[u32]| {
        values
            .iter()
            .map(|value| i64::from(*value))
            .collect::<Vec<_>>()
    };
    (
        widen(encoding.get_ids()),
        widen(encoding.get_attention_mask()),
        Some(widen(encoding.get_type_ids())),
    )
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

#[cfg(all(test, feature = "onnx"))]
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
      "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "p": 3, "x": 4, "y": 5}, "unk_token": "[UNK]"}
    }"#;

    fn bundle(directory: &tempfile::TempDir, max_length: usize) -> TokenizerBundle {
        let tokenizer_path = directory.path().join("tokenizer.json");
        fs::write(&tokenizer_path, PAIR_TOKENIZER).unwrap();
        TokenizerBundle {
            tokenizer_path,
            max_length: Some(max_length),
            loaded: Default::default(),
        }
    }

    #[test]
    fn a_long_premise_does_not_push_out_the_hypothesis() {
        let directory = tempfile::tempdir().unwrap();
        let bundle = bundle(&directory, 8);

        let tokens = bundle.tokenize_pair(&"p ".repeat(50), "x y").unwrap();
        assert_eq!(tokens.input_ids, [1, 3, 3, 3, 2, 4, 5, 2]);
        assert_eq!(tokens.token_type_ids.unwrap(), [0, 0, 0, 0, 0, 1, 1, 1]);
        assert_eq!(tokens.attention_mask, [1; 8]);

        let short = bundle.tokenize_pair("p", "x").unwrap();
        assert_eq!(short.input_ids, [1, 3, 2, 4, 2]);
    }

    #[cfg(feature = "candle")]
    #[test]
    fn long_single_text_keeps_the_closing_special_token() {
        let directory = tempfile::tempdir().unwrap();
        let tokens = bundle(&directory, 5).tokenize(&"p ".repeat(50)).unwrap();
        assert_eq!(tokens.input_ids, [1, 3, 3, 3, 2]);
    }
}
