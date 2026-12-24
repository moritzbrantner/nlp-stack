#![doc = include_str!("../README.md")]

mod catalog;
mod contract;
mod execution;
mod local;
mod models;
mod retrieval;
mod retrieved_context;
pub mod surface;
#[cfg(feature = "local-onnx")]
mod tokenizer;

pub use catalog::{
    model_catalog, registered_question_answering_presets, schema_summary,
    QuestionAnsweringModelMetadata,
};
pub use contract::{
    AnswerPrediction, ImportedAnswerPrediction, ModelSelection, QuestionAnsweringBatchItem,
    QuestionAnsweringBatchItemResult, QuestionAnsweringBatchRequest,
    QuestionAnsweringBatchResponse, QuestionAnsweringFallbackPolicy, QuestionAnsweringRequest,
    QuestionAnsweringResponse, QuestionAnsweringRuntime, TextSpanRef,
};
pub use execution::{
    answer_question, answer_question_batch, answer_question_with_context,
    QuestionAnsweringExecutionContext,
};
/// Foundation bundle policy consumed by [`QuestionAnsweringExecutionContext`].
#[cfg(feature = "local-onnx")]
pub use model_runtime::ModelBundleResolveOptions;
#[cfg(feature = "local-onnx")]
pub use models::OnnxQuestionAnswerer;
pub use models::{QuestionAnsweringBackend, QuestionAnsweringDecodeOptions, RawPrediction};
pub use retrieval::{
    answer_question_with_retrieval, answer_question_with_retrieval_context,
    answer_question_with_retrieval_index, answer_question_with_text_index,
    answer_question_with_text_index_context, AnswerCitation, CitedAnswer,
    RetrievalQuestionAnsweringRequest, RetrievalQuestionAnsweringResponse,
    TextIndexQuestionAnsweringRequest, TextIndexQuestionAnsweringResponse,
};
