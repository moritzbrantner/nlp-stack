//! Test-only counters at the composition boundaries, isolated per test thread.
use std::cell::Cell;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Work {
    pub snapshot_chunks: usize,
    pub bm25_builds: usize,
    pub lexical_passes: usize,
    pub candidates: usize,
    pub admitted: usize,
    pub materialized: usize,
}

thread_local! {
    static WORK: Cell<Work> = Cell::default();
}

pub(crate) fn record(update: impl FnOnce(&mut Work)) {
    let mut work = WORK.get();
    update(&mut work);
    WORK.set(work);
}

pub(crate) fn measure<T>(operation: impl FnOnce() -> T) -> (T, Work) {
    WORK.take();
    let output = operation();
    (output, WORK.take())
}
