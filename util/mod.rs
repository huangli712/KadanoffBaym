// Project : KadanoffBaym
// File    : util/mod.rs
// Purpose : the ref-v1 plain-text reference format shared by the example
//           programs and the integration tests: the reader (with strict
//           schema validation) and the writer (schema round-trip), split
//           by concern
//
// Index translation (reference is 0-based): mat[q] -> G.mat[q], ret[i,j] ->
// G.ret[i,j] with 0 <= j <= i <= nt, tv[i,q] -> G.lmix[i,q], les[i,j] ->
// G.less[i,j] with 0 <= i <= j <= nt.
//
// Layout: `error` (the parse/validation error), `schema` (the kind,
// metadata, and component tables), `check` (the index-domain validation
// of one row), `read` (the row and file types and the reader), `write`
// (the writer). The helpers of the integration tests only live in
// `tests/util/`, those of the example programs only in `examples/util/`.
//

// This module is #[path]-included into the test targets and the example
// binary that read reference data, and each of them consumes only a
// subset of the items below. The single file-level allow keeps the
// per-target lints quiet for the whole subtree, so the sub-modules carry
// no lint attributes of their own.
#![allow(unused_imports, dead_code, clippy::duplicate_mod)]

mod check;
mod error;
mod read;
mod schema;
mod write;

// ------------------------------------------------------------------
// types
// ------------------------------------------------------------------

pub use read::{RefData, RefRow};

pub use schema::{
    OBSERVABLE_MODELS, REF_CG_SCALARS, REF_OBSERVABLE_META, REF_SELECTED_GREEN_KEYS,
    REF_SERIES_CASE_SETS,
};

// ------------------------------------------------------------------
// functions
// ------------------------------------------------------------------

pub use read::read_ref;
pub use schema::{
    approximations, observable_class, observable_components, series_class, series_components,
    series_generator,
};
pub use write::write_ref;
