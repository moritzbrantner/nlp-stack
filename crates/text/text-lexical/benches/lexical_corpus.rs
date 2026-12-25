use criterion::{criterion_group, criterion_main, Criterion};
use runtime_core::{OperationId, SurfaceRequest};
use std::hint::black_box;
use text_lexical::surface::run_surface_operation;

fn bench_bulk_construction(c: &mut Criterion) {
    use text_lexical::{Bm25Corpus, TextCorpus, TextCorpusDocument, TfIdfCorpus};

    for size in [10, 1_000, 10_000] {
        let mut group = c.benchmark_group(format!("lexical_bulk/{size}"));
        let texts = || std::iter::repeat_n("hi", size);
        group.bench_function("generated_ids", |b| {
            b.iter(|| TextCorpus::from_texts(texts(), Default::default()).unwrap())
        });
        group.bench_function("custom_ids", |b| {
            b.iter(|| {
                let docs = (0..size).map(|i| TextCorpusDocument::new(format!("item-{i}"), "hi"));
                TextCorpus::from_documents(docs, Default::default()).unwrap()
            })
        });
        group.bench_function("tfidf", |b| {
            b.iter(|| TfIdfCorpus::from_texts(texts(), Default::default()).unwrap())
        });
        group.bench_function("bm25", |b| {
            b.iter(|| Bm25Corpus::from_texts(texts(), Default::default()).unwrap())
        });
        let corpus = TextCorpus::from_texts(texts(), Default::default()).unwrap();
        group.bench_function("snapshot", |b| b.iter(|| corpus.snapshot().unwrap()));
    }
}

fn bench_lexical_corpus(c: &mut Criterion) {
    let keyword_input = serde_json::json!({
        "text": "Rust text analysis supports transcript retrieval and lexical search. ".repeat(64),
        "maxTerms": 16
    });
    let search_input = serde_json::json!({
        "documents": [
            {"id": "doc-1", "text": "rust text analysis"},
            {"id": "doc-2", "text": "video scene analysis"},
            {"id": "doc-3", "text": "transcript retrieval and search"}
        ],
        "query": "text search",
        "mode": "bm25"
    });

    c.bench_function("lexical_keywords", |b| {
        b.iter(|| {
            run_surface_operation(SurfaceRequest {
                operation: OperationId::new("lexical.keywords"),
                input: black_box(keyword_input.clone()),
            })
            .unwrap()
        })
    });
    c.bench_function("lexical_corpus_search", |b| {
        b.iter(|| {
            run_surface_operation(SurfaceRequest {
                operation: OperationId::new("lexical.corpusSearch"),
                input: black_box(search_input.clone()),
            })
            .unwrap()
        })
    });
}

criterion_group!(benches, bench_lexical_corpus, bench_bulk_construction);
criterion_main!(benches);
