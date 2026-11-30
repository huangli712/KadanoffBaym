// Project : KadanoffBaym
// File    : tests/util/mod.rs
// Purpose : the helpers of the integration tests only (the 2x2 test
//           Hamiltonians and the embedding model, the convergence-order
//           gate, the test profile, panic checks with an expected message,
//           temporary files, the
//           block norm, the NaN-aware maximum and the moving-window helpers)
//
// Layout: this root only declares the modules and re-exports their
// public items; every helper lives in the file of its topic. The
// helpers shared with the example programs stay in `util/`.
//
// This module is #[path]-included into the test targets, and each of
// them consumes only a subset of the items below. The single
// file-level allow keeps the per-target lints quiet for the whole
// subtree, so the sub-modules carry no lint attributes of their own.
#![allow(unused_imports, dead_code, clippy::duplicate_mod)]

mod fixtures;
mod green;
mod order;
mod profile;
mod support;

// ------------------------------------------------------------------
// types
// ------------------------------------------------------------------

pub use order::OrderGate;
pub use support::TempDir;

// ------------------------------------------------------------------
// functions
// ------------------------------------------------------------------

pub use fixtures::{
    constant_time_function, embed_block, embed_sigma, embedded_hamiltonian, pseudo_hamiltonian,
    test_hamiltonian_a, test_hamiltonian_b, test_interaction,
};
pub use green::{
    block_norm, fill_row, moving_from_full, moving_row_error, negative_adjoint,
    random_realtime_green,
};
pub use order::check_order_gate;
pub use profile::is_release;
pub use support::{nan_max, panics_with, tmpdir, write_file};
