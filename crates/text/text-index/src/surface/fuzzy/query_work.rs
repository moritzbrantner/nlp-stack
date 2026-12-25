//! Query work checks stay separate from the historical vector-read benchmark,
//! which transplants only vector_reads.rs into the pre-repair checkout.
use super::vector_reads::{documents, observed_index};
use super::*;
use crate::{IndexDocument, TextIndex};

#[test]
fn variants_share_one_snapshot_and_reuse_the_memory_corpus_until_mutation() {
    for count in [8, 32, 128] {
        let mut index = TextIndex::lexical_memory();
        index.upsert_documents(&documents(count)).unwrap();
        let mut surface = SurfaceIndex::Memory(TextIndex::from_parts(None, index.into_store()));
        let options = FuzzySearchOptions::default();
        for (text, variants) in [
            ("strategy retrieval", 1),
            ("stratgey retrieval", 2),
            ("stratgey retrieavl", 4),
        ] {
            let query = IndexQuery::lexical(text, 3);
            let run = || crate::work::measure(|| search(&surface, &query, &options).unwrap());
            let (results, work) = run();
            assert_eq!(results.as_array().unwrap().len(), 3);
            assert_eq!(work.snapshot_chunks, count);
            assert_eq!(work.bm25_builds, usize::from(variants == 1));
            assert_eq!(work.lexical_passes, variants);
            let (repeated, repeated_work) = run();
            assert_eq!(repeated, results);
            assert_eq!(
                repeated_work,
                crate::work::Work {
                    bm25_builds: 0,
                    ..work
                }
            );
        }
        surface.remove_documents(&["doc-00000".into()]).unwrap();
        let (results, work) = crate::work::measure(|| {
            search(&surface, &IndexQuery::lexical("stratgey", 1), &options).unwrap()
        });
        assert_eq!(work.snapshot_chunks, count - 1);
        assert_eq!(work.bm25_builds, 1);
        assert_eq!(results[0]["documentId"], "doc-00001");
    }
}

#[test]
fn lexical_work_ignores_vector_volume_and_materializes_only_filtered_winners() {
    for count in [8, 32] {
        for dimensions in [16, 128, 512] {
            let index = observed_index(count, dimensions);
            for k in [1, 3, 32] {
                let mut query = IndexQuery::lexical("shared", k);
                query.candidate_limit = count;
                query
                    .filter
                    .metadata_equals
                    .insert("access".into(), "allowed".into());
                let (hits, work) = crate::work::measure(|| index.search(&query).unwrap());
                assert_eq!(work.candidates, count);
                assert_eq!(work.admitted, count / 2);
                assert_eq!(work.materialized, k.min(count / 2));
                assert_eq!(hits.len(), work.materialized);
                for (rank, hit) in hits.iter().enumerate() {
                    assert_eq!(hit.document_id, format!("doc-{:05}", 2 * rank));
                }
            }
            assert_eq!(
                (index.store().reads.get(), index.store().scalars.get()),
                (0, 0)
            );
            for query in [
                IndexQuery::semantic("shared", 1),
                IndexQuery::hybrid("shared", 1),
            ] {
                index.store().reads.set(0);
                index.store().scalars.set(0);
                let (hits, work) = crate::work::measure(|| index.search(&query).unwrap());
                assert_eq!(hits.len(), 1);
                assert_eq!(
                    work.lexical_passes,
                    usize::from(query.mode == IndexSearchMode::Hybrid)
                );
                assert_eq!(index.store().reads.get(), 1);
                assert_eq!(index.store().scalars.get(), count * dimensions);
            }
        }
    }
}

#[test]
fn stored_vector_count_scales_independently_of_chunk_count() {
    for stored in [0, 1, 8, 24] {
        let mut index = observed_index(24, 32);
        let vectors = &mut index.store_mut().inner.vectors;
        while vectors.len() > stored {
            vectors.pop_last();
        }
        let lexical = index.search(&IndexQuery::lexical("shared", 24)).unwrap();
        assert_eq!(lexical.len(), 24);
        assert_eq!(index.store().reads.get(), 0);
        let semantic = index.search(&IndexQuery::semantic("shared", 24)).unwrap();
        assert_eq!(semantic.len(), stored);
        assert_eq!(index.store().reads.get(), 1);
        assert_eq!(index.store().scalars.get(), 32 * stored);
    }
}

#[test]
fn memory_corpus_is_derived_and_invalidated_by_replacement() {
    let mut index = TextIndex::lexical_memory();
    index.upsert_documents(&documents(2)).unwrap();
    let before = index.store().clone();
    let serialized = serde_json::to_value(&before).unwrap();
    let query = IndexQuery::lexical("strategy", 2);
    assert_eq!(index.search(&query).unwrap().len(), 2);
    assert_eq!(&before, index.store());
    assert_eq!(serde_json::to_value(index.store()).unwrap(), serialized);
    assert_eq!(
        crate::work::measure(|| index.search(&query).unwrap())
            .1
            .bm25_builds,
        0
    );
    index
        .upsert_documents(&[IndexDocument::new("doc-00000", "replacement")])
        .unwrap();
    let (hits, work) = crate::work::measure(|| index.search(&query).unwrap());
    assert_eq!(work.bm25_builds, 1);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].document_id, "doc-00001");
}

#[test]
fn fallback_corpus_is_shared_by_variants_without_changing_results() {
    let mut index = observed_index(32, 16);
    index.store_mut().fallback = true;
    let queries =
        ["shared", "archive", "strategy", "missing"].map(|term| IndexQuery::lexical(term, 3));
    let expected = queries
        .iter()
        .map(|query| index.search(query).unwrap())
        .collect::<Vec<_>>();
    let (actual, work) = crate::work::measure(|| {
        let mut snapshot = crate::SearchSnapshot::new(index.store().chunks().unwrap());
        queries
            .iter()
            .map(|query| index.search_in(query, Some(&mut snapshot)).unwrap())
            .collect::<Vec<_>>()
    });
    assert_eq!(actual, expected);
    assert_eq!(work.bm25_builds, 1);
    assert_eq!(work.lexical_passes, 4);
    assert_eq!(index.store().reads.get(), 0);
}
