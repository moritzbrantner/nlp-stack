//! Retrieval-backed question answering: retrieve chunks, answer from them, and map the
//! answers back to citations. `docs/ARCHITECTURE.md` places this composition outside the
//! extractive QA capability; keep it apart from [`crate::answer_question`].

use media_core::{DetectError, Result};
use serde::{Deserialize, Serialize};
use text_embeddings::TextEmbedderBackend;
use text_index::{
    IndexBuildOptions, IndexDocument, IndexQuery, IndexSearchResult, MemoryIndexStore, TextIndex,
};
use text_retrieval::{RetrievalIndex, SearchDocument, SearchQuery, SearchResult};

use crate::contract::default_top_k;
use crate::execution::ensure_non_empty;
use crate::retrieved_context::RetrievedContext;
use crate::{
    answer_question_with_context, ImportedAnswerPrediction, ModelSelection,
    QuestionAnsweringExecutionContext, QuestionAnsweringFallbackPolicy, QuestionAnsweringRequest,
    QuestionAnsweringRuntime, TextSpanRef,
};

/// Citation for an answer produced from retrieved context.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AnswerCitation {
    /// Source document id.
    pub document_id: String,
    /// Source retrieval chunk id.
    pub chunk_id: String,
    /// Snippet used as answer context.
    pub snippet: String,
    /// Retrieval or rerank score.
    pub score: f32,
    /// Optional span inside the cited snippet.
    #[serde(default)]
    pub span: Option<TextSpanRef>,
}

/// One cited QA answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CitedAnswer {
    /// Answer text.
    pub answer: String,
    /// Answer confidence score.
    pub score: f32,
    /// Optional span in the concatenated retrieval context.
    #[serde(default)]
    pub span: Option<TextSpanRef>,
    /// Source citations.
    pub citations: Vec<AnswerCitation>,
}

/// Request for retrieval-backed question answering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RetrievalQuestionAnsweringRequest {
    /// Question text.
    pub question: String,
    /// Documents used to build a transient deterministic retrieval index.
    #[serde(default)]
    pub documents: Vec<SearchDocument>,
    /// Retrieved chunk count.
    #[serde(default = "default_top_k_chunks")]
    pub top_k_chunks: usize,
    /// Answer count.
    #[serde(default = "default_top_k")]
    pub top_k_answers: usize,
    /// Imported span predictions mapped back to retrieved chunks.
    #[serde(default)]
    pub imported_predictions: Vec<ImportedAnswerPrediction>,
    /// Model selection for backend execution.
    #[serde(default)]
    pub model: ModelSelection,
    /// Fallback policy when native execution is unavailable.
    #[serde(default)]
    pub fallback_policy: Option<QuestionAnsweringFallbackPolicy>,
}

/// Response for retrieval-backed question answering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RetrievalQuestionAnsweringResponse {
    /// Accepted flag for generated package surfaces.
    pub accepted: bool,
    /// Operation name.
    pub operation: String,
    /// Question text.
    pub question: String,
    /// Runtime used for answer extraction.
    pub runtime: QuestionAnsweringRuntime,
    /// Retrieved chunks.
    pub retrieved_chunks: Vec<SearchResult>,
    /// Cited answers.
    pub answers: Vec<CitedAnswer>,
}

/// Request for `text-index`-backed question answering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextIndexQuestionAnsweringRequest {
    /// Question text.
    pub question: String,
    /// Documents used to build a transient lexical (BM25) text index.
    #[serde(default)]
    pub documents: Vec<IndexDocument>,
    /// Text index build options.
    #[serde(default)]
    pub index_options: IndexBuildOptions,
    /// Retrieved chunk count.
    #[serde(default = "default_top_k_chunks")]
    pub top_k_chunks: usize,
    /// Answer count.
    #[serde(default = "default_top_k")]
    pub top_k_answers: usize,
    /// Imported span predictions mapped back to indexed chunks.
    #[serde(default)]
    pub imported_predictions: Vec<ImportedAnswerPrediction>,
    /// Model selection for backend execution.
    #[serde(default)]
    pub model: ModelSelection,
    /// Fallback policy when native execution is unavailable.
    #[serde(default)]
    pub fallback_policy: Option<QuestionAnsweringFallbackPolicy>,
}

/// Response for `text-index`-backed question answering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextIndexQuestionAnsweringResponse {
    /// Accepted flag for generated package surfaces.
    pub accepted: bool,
    /// Operation name.
    pub operation: String,
    /// Question text.
    pub question: String,
    /// Runtime used for answer extraction.
    pub runtime: QuestionAnsweringRuntime,
    /// Retrieved text-index chunks.
    pub retrieved_chunks: Vec<IndexSearchResult>,
    /// Cited answers.
    pub answers: Vec<CitedAnswer>,
}

/// Answers a question by building a deterministic retrieval index from documents.
pub fn answer_question_with_retrieval(
    request: RetrievalQuestionAnsweringRequest,
) -> Result<RetrievalQuestionAnsweringResponse> {
    let mut context = QuestionAnsweringExecutionContext::default();
    answer_question_with_retrieval_context(request, &mut context)
}

/// Answers a retrieval-backed question with an optional QA backend.
pub fn answer_question_with_retrieval_context(
    request: RetrievalQuestionAnsweringRequest,
    context: &mut QuestionAnsweringExecutionContext<'_>,
) -> Result<RetrievalQuestionAnsweringResponse> {
    ensure_non_empty(&request.question, "question")?;
    if request.documents.is_empty() {
        return Err(DetectError::InvalidArgument(
            "retrieval QA request must include documents or use an existing retrieval index"
                .to_string(),
        ));
    }
    let _ = context;
    // A retrieval index embeds every chunk and there is no embedding model to build
    // one from raw documents here; the hashed stand-in was removed (#186).
    Err(DetectError::InvalidArgument(
        "model required: retrieval QA from raw documents needs an embedding model; build a \
         RetrievalIndex with a real embedder and call answer_question_with_retrieval_index, \
         or use answer_question_with_text_index (lexical retrieval)"
            .to_string(),
    ))
}

/// Answers a retrieval-backed question using an existing retrieval index.
pub fn answer_question_with_retrieval_index<B: TextEmbedderBackend>(
    request: RetrievalQuestionAnsweringRequest,
    index: &RetrievalIndex<B>,
    context: &mut QuestionAnsweringExecutionContext<'_>,
) -> Result<RetrievalQuestionAnsweringResponse> {
    ensure_non_empty(&request.question, "question")?;
    let top_k_chunks = request.top_k_chunks.max(1);
    let retrieved_chunks = index.search(&SearchQuery::hybrid(
        request.question.clone(),
        top_k_chunks,
        text_retrieval::HybridConfig {
            rerank_window: top_k_chunks.max(4),
            ..text_retrieval::HybridConfig::default()
        },
    ))?;
    if retrieved_chunks.is_empty() {
        return Ok(RetrievalQuestionAnsweringResponse {
            accepted: true,
            operation: "retrieval-question-answer".to_string(),
            question: request.question,
            runtime: QuestionAnsweringRuntime::NotRun,
            retrieved_chunks,
            answers: Vec::new(),
        });
    }
    let retrieved_context = RetrievedContext::from_search_results(&retrieved_chunks, index);
    let context_text = retrieved_context.context_text.clone();

    let qa_response = answer_question_with_context(
        QuestionAnsweringRequest {
            question: request.question.clone(),
            context: context_text,
            top_k: request.top_k_answers,
            model: request.model.clone(),
            imported_predictions: request.imported_predictions.clone(),
            fallback_policy: request.fallback_policy,
        },
        context,
    )?;
    let runtime = qa_response.runtime;
    let answers = qa_response
        .answers
        .into_iter()
        .map(|answer| retrieved_context.cited_answer_from_prediction(answer))
        .collect::<Vec<_>>();

    Ok(RetrievalQuestionAnsweringResponse {
        accepted: true,
        operation: "retrieval-question-answer".to_string(),
        question: request.question,
        runtime,
        retrieved_chunks,
        answers,
    })
}

/// Answers a question by building a deterministic memory `TextIndex` from documents.
pub fn answer_question_with_text_index(
    request: TextIndexQuestionAnsweringRequest,
) -> Result<TextIndexQuestionAnsweringResponse> {
    let mut context = QuestionAnsweringExecutionContext::default();
    answer_question_with_text_index_context(request, &mut context)
}

/// Answers a `text-index`-backed question with an optional QA backend.
pub fn answer_question_with_text_index_context(
    request: TextIndexQuestionAnsweringRequest,
    context: &mut QuestionAnsweringExecutionContext<'_>,
) -> Result<TextIndexQuestionAnsweringResponse> {
    ensure_non_empty(&request.question, "question")?;
    if request.documents.is_empty() {
        return Err(DetectError::InvalidArgument(
            "text-index QA request must include documents".to_string(),
        ));
    }
    let top_k_chunks = request.top_k_chunks.max(1);
    // Lexical (BM25) retrieval needs no model; semantic retrieval would need a
    // caller-supplied embedder.
    let mut index = TextIndex::lexical_only(MemoryIndexStore::new())
        .with_options(request.index_options.clone());
    index
        .upsert_documents(&request.documents)
        .map_err(|error| DetectError::Source(error.to_string()))?;
    let retrieved_chunks = index
        .search(&IndexQuery::lexical(request.question.clone(), top_k_chunks))
        .map_err(|error| DetectError::Source(error.to_string()))?;
    if retrieved_chunks.is_empty() {
        return Ok(TextIndexQuestionAnsweringResponse {
            accepted: true,
            operation: "text-index-question-answer".to_string(),
            question: request.question,
            runtime: QuestionAnsweringRuntime::NotRun,
            retrieved_chunks,
            answers: Vec::new(),
        });
    }
    let retrieved_context = RetrievedContext::from_index_results(&retrieved_chunks);
    let context_text = retrieved_context.context_text.clone();
    let qa_response = answer_question_with_context(
        QuestionAnsweringRequest {
            question: request.question.clone(),
            context: context_text,
            top_k: request.top_k_answers,
            model: request.model.clone(),
            imported_predictions: request.imported_predictions.clone(),
            fallback_policy: request.fallback_policy,
        },
        context,
    )?;
    let runtime = qa_response.runtime;
    let answers = qa_response
        .answers
        .into_iter()
        .map(|answer| retrieved_context.cited_answer_from_prediction(answer))
        .collect::<Vec<_>>();
    Ok(TextIndexQuestionAnsweringResponse {
        accepted: true,
        operation: "text-index-question-answer".to_string(),
        question: request.question,
        runtime,
        retrieved_chunks,
        answers,
    })
}

fn default_top_k_chunks() -> usize {
    5
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use crate::{QuestionAnsweringBackend, RawPrediction};
    use text_retrieval::IngestionOptions;

    struct ContextAnswerQa {
        expected_context: Option<String>,
        answer: Option<String>,
    }

    impl QuestionAnsweringBackend for ContextAnswerQa {
        fn answer(&mut self, _question: &str, context: &str) -> Result<Vec<RawPrediction>> {
            if let Some(expected_context) = &self.expected_context {
                assert!(
                    context.contains(expected_context),
                    "QA context did not include expected text `{expected_context}`: {context}"
                );
            }
            Ok(vec![RawPrediction {
                text: Some(self.answer.clone().unwrap_or_else(|| context.to_string())),
                score: Some(0.8),
                attributes: BTreeMap::new(),
                ..RawPrediction::default()
            }])
        }

        fn runtime(&self) -> QuestionAnsweringRuntime {
            QuestionAnsweringRuntime::ImportedPredictions
        }
    }

    #[test]
    fn retrieval_qa_from_raw_documents_requires_an_embedding_model() {
        let error = answer_question_with_retrieval(RetrievalQuestionAnsweringRequest {
            question: "What has ownership?".to_string(),
            documents: vec![SearchDocument::new("doc-rust", "Rust has ownership.")],
            top_k_chunks: 1,
            top_k_answers: 1,
            imported_predictions: Vec::new(),
            model: ModelSelection::default(),
            fallback_policy: None,
        })
        .expect_err("no embedding model");
        assert!(error.to_string().contains("model required"), "{error}");
    }

    fn fixture_retrieval_index(
        documents: &[SearchDocument],
        options: &IngestionOptions,
    ) -> RetrievalIndex<text_embeddings::testing::HashedFixtureEmbedder> {
        let embedder = text_embeddings::testing::HashedFixtureEmbedder::new(
            text_embeddings::TextEmbeddingConfig {
                dimensions: 32,
                use_idf: false,
            },
            text_lexical::CorpusOptions::default(),
        )
        .expect("embedder");
        let mut index = RetrievalIndex::new(embedder);
        index.ingest_documents(documents, options).expect("ingest");
        index
    }

    #[test]
    fn imported_retrieval_qa_prediction_maps_to_chunk_citation() {
        let documents = vec![SearchDocument::new(
            "doc-rust",
            "Rust has ownership and deterministic package workflows.",
        )];
        let index = fixture_retrieval_index(&documents, &IngestionOptions::default());
        let request = RetrievalQuestionAnsweringRequest {
            question: "What has ownership?".to_string(),
            documents,
            top_k_chunks: 1,
            top_k_answers: 1,
            imported_predictions: vec![ImportedAnswerPrediction {
                kind: None,
                label: None,
                text: Some("Rust".to_string()),
                score: 0.9,
                attributes: BTreeMap::new(),
            }],
            model: ModelSelection::default(),
            fallback_policy: None,
        };
        let response = answer_question_with_retrieval_index(
            request,
            &index,
            &mut QuestionAnsweringExecutionContext::default(),
        )
        .expect("retrieval qa");

        assert_eq!(
            response.runtime,
            QuestionAnsweringRuntime::ImportedPredictions
        );
        assert_eq!(response.answers[0].answer, "Rust");
        assert_eq!(response.answers[0].citations[0].document_id, "doc-rust");
        assert!(response.answers[0].citations[0].span.is_some());
    }

    #[test]
    fn imported_text_index_qa_prediction_maps_to_chunk_citation() {
        let response = answer_question_with_text_index(TextIndexQuestionAnsweringRequest {
            question: "What has ownership?".to_string(),
            documents: vec![IndexDocument::new(
                "doc-rust",
                "Rust has ownership and deterministic package workflows.",
            )],
            index_options: IndexBuildOptions {
                chunk_tokens: 8,
                chunk_overlap_tokens: 0,
                ..IndexBuildOptions::default()
            },
            top_k_chunks: 1,
            top_k_answers: 1,
            imported_predictions: vec![ImportedAnswerPrediction {
                kind: None,
                label: None,
                text: Some("Rust".to_string()),
                score: 0.9,
                attributes: BTreeMap::new(),
            }],
            model: ModelSelection::default(),
            fallback_policy: None,
        })
        .expect("text-index qa");

        assert_eq!(
            response.runtime,
            QuestionAnsweringRuntime::ImportedPredictions
        );
        assert_eq!(response.answers[0].answer, "Rust");
        assert_eq!(response.answers[0].citations[0].document_id, "doc-rust");
        assert!(response.answers[0].citations[0].span.is_some());
        assert_eq!(response.retrieved_chunks[0].document_id, "doc-rust");
    }

    #[test]
    fn text_index_qa_uses_full_chunk_text_for_answer_extraction() {
        let far_answer = "tail-only-answer";
        let body = format!(
            "Rust starts the chunk.{} {far_answer}",
            " filler".repeat(80)
        );
        let mut qa = ContextAnswerQa {
            expected_context: Some(far_answer.to_string()),
            answer: Some(far_answer.to_string()),
        };
        let mut context = QuestionAnsweringExecutionContext::with_backend(&mut qa);

        let response = answer_question_with_text_index_context(
            TextIndexQuestionAnsweringRequest {
                question: "What starts the chunk?".to_string(),
                documents: vec![IndexDocument::new("doc-rust", body)],
                index_options: IndexBuildOptions {
                    chunk_tokens: 512,
                    chunk_overlap_tokens: 0,
                    ..IndexBuildOptions::default()
                },
                top_k_chunks: 1,
                top_k_answers: 1,
                imported_predictions: Vec::new(),
                model: ModelSelection::default(),
                fallback_policy: None,
            },
            &mut context,
        )
        .expect("text-index qa");

        assert_eq!(response.answers[0].answer, far_answer);
        assert!(!response.retrieved_chunks[0].snippet.contains(far_answer));
        assert_eq!(
            response.answers[0].citations[0].snippet,
            response.retrieved_chunks[0].snippet
        );
        assert!(response.answers[0].citations[0].span.is_none());
    }

    #[test]
    fn full_text_answer_cites_matching_chunk_even_when_outside_snippet() {
        let answer = "second-tail-answer";
        let second_body = format!(
            "Rust starts the second chunk.{} {answer}",
            " filler".repeat(80)
        );
        let mut qa = ContextAnswerQa {
            expected_context: Some(answer.to_string()),
            answer: Some(answer.to_string()),
        };
        let mut context = QuestionAnsweringExecutionContext::with_backend(&mut qa);

        let response = answer_question_with_text_index_context(
            TextIndexQuestionAnsweringRequest {
                question: "What starts the chunk?".to_string(),
                documents: vec![
                    IndexDocument::new("doc-first", "Rust starts the first chunk."),
                    IndexDocument::new("doc-second", second_body),
                ],
                index_options: IndexBuildOptions {
                    chunk_tokens: 512,
                    chunk_overlap_tokens: 0,
                    ..IndexBuildOptions::default()
                },
                top_k_chunks: 2,
                top_k_answers: 1,
                imported_predictions: Vec::new(),
                model: ModelSelection::default(),
                fallback_policy: None,
            },
            &mut context,
        )
        .expect("text-index qa");

        assert_eq!(response.answers[0].answer, answer);
        assert_eq!(response.answers[0].citations[0].document_id, "doc-second");
        assert!(!response.answers[0].citations[0].snippet.contains(answer));
        assert!(response.answers[0].citations[0].span.is_none());
    }

    #[test]
    fn retrieval_qa_falls_back_to_snippet_when_raw_chunk_text_is_unavailable() {
        let raw_only = "raw-only-answer";
        let body = format!(
            "Rust starts the compatibility chunk.{} {raw_only}",
            " filler".repeat(80)
        );
        let embedder = text_embeddings::testing::HashedFixtureEmbedder::new(
            text_embeddings::TextEmbeddingConfig {
                dimensions: 32,
                use_idf: false,
            },
            text_lexical::CorpusOptions::default(),
        )
        .expect("embedder");
        let mut index = RetrievalIndex::new(embedder);
        index
            .ingest_documents(
                &[SearchDocument::new("doc-rust", body)],
                &IngestionOptions {
                    chunk_tokens: 512,
                    chunk_overlap_tokens: 0,
                    store_raw_text: false,
                },
            )
            .expect("ingest");
        let mut qa = ContextAnswerQa {
            expected_context: None,
            answer: None,
        };
        let mut context = QuestionAnsweringExecutionContext::with_backend(&mut qa);

        let response = answer_question_with_retrieval_index(
            RetrievalQuestionAnsweringRequest {
                question: "What starts the compatibility chunk?".to_string(),
                documents: Vec::new(),
                top_k_chunks: 1,
                top_k_answers: 1,
                imported_predictions: Vec::new(),
                model: ModelSelection::default(),
                fallback_policy: None,
            },
            &index,
            &mut context,
        )
        .expect("retrieval qa");

        assert_eq!(
            response.answers[0].answer,
            response.retrieved_chunks[0].snippet
        );
        assert!(!response.answers[0].answer.contains(raw_only));
    }
}
