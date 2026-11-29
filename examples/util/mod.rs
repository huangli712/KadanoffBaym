// Project : KadanoffBaym
// File    : examples/util/mod.rs
// Purpose : the shared utilities of the example programs (configuration,
//           output, propagation drivers, the run registry of the
//           regression and timing drivers)
//
// Layout: this root only declares the modules and re-exports their
// public items; every helper lives in the file of its topic. The
// helpers shared with the integration tests stay in `util/`.
//
// This module is #[path]-included into every example binary, and each
// of them consumes only a subset of the items below. The single
// file-level allow keeps the per-target lints quiet for the whole
// subtree, so the sub-modules carry no lint attributes of their own.
#![allow(unused_imports, dead_code, clippy::duplicate_mod)]

mod args;
mod cases;
mod config;
mod format;
mod green;
mod output;
mod propagate;
mod support;
mod toml;

// ------------------------------------------------------------------
// types
// ------------------------------------------------------------------

pub use cases::ExampleRun;
pub use config::{ContourParams, ExampleArgs, ExampleConfig, SolverParams};
pub use output::GreenRow;
pub use propagate::{ConvergenceError, LoopEvent};
pub use toml::{TomlError, TomlValue};

// ------------------------------------------------------------------
// constants
// ------------------------------------------------------------------

pub use cases::{TIMED_RUNS, UNTIMED_RUNS};

// ------------------------------------------------------------------
// functions
// ------------------------------------------------------------------

pub use args::arg_or_default;
pub use cases::{find_run, redirected_config};
pub use config::{
    contour_params, load_example_config, load_tvector, parse_example_args, solver_params,
};
pub use format::fmt_e12;
pub use green::{bethe_lattice_equilibrium, matsubara_step};
pub use output::{
    example_outdir, ness_iter_row, ness_outdir, write_green_components, write_ness_gf, write_table,
};
pub use propagate::{iterate_bootstrap, iterate_matsubara, propagate_timesteps};
pub use support::workspace_root;
pub use toml::{get_f64, get_i64, get_str, load_toml_config, parse_toml_file};
