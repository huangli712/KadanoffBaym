//
// Project : SuDi (苏堤)
// File    : src/lib.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : crate root: the crate documentation, the module tree and the
//           version constant
//

//!
//! KadanoffBaym
//!
//! `KadanoffBaym` is a Rust crate for simulating nonequilibrium
//! strongly correlated electron systems. It provides application
//! programming interfaces to manipulate the nonequilibrium Green's
//! functions defined on the L-shaped Kadanoff-Baym contour, including:
//!
//! * contour-ordered containers and their element-wise operations
//!   (`types`, `storage`, `algebra`, `variants`)
//! * convolutions between two contour-ordered Green's functions, and
//!   the response of an observable to a perturbation (`convolution`)
//! * shared Matsubara-axis solver components (`base`)
//! * Dyson and Volterra integro-differential equation solvers (`dyson`)
//! * second-order Volterra integral equation solvers (`vie2`)
//! * equilibrium and steady-state solvers (`equilibrium`, `dyson`)
//! * Fourier tools and contour/steady conversion (`fourier`)
//! * quadrature weights and integrators (`weights`, `math`)
//! * complex dense linear algebra (`linalg`)
//! * plain-text IO (`io`) and observables (`observables`)
//!

#![forbid(unsafe_code)]

/// Element-wise operations, matrix products and properties of the containers.
pub mod algebra;

/// Components shared by the Dyson and VIE2 solver families.
pub mod base;

/// Complex-number arithmetic.
pub mod complex;

/// Convolutions of contour-ordered functions and the response function.
pub mod convolution;

/// Dyson equation solvers: contour, moving window, steady state, pseudo.
pub mod dyson;

/// Equilibrium Green's functions from a Hamiltonian or a density of states.
pub mod equilibrium;

/// Fourier transforms and the steady-state (frequency-domain) containers.
pub mod fourier;

/// Plain-text input and output of the containers.
pub mod io;

/// Dense complex linear algebra.
pub mod linalg;

/// Distribution functions, interpolation, extrapolation and differentiation,
/// and deterministic pseudo-random streams.
pub mod math;

/// Physical observables computed from the containers.
pub mod observables;

/// Block access of the containers.
pub mod storage;

/// The container types: contour, storage layout and the four flavors.
pub mod types;

/// Operations of the moving, steady-state and pseudo-particle containers.
pub mod variants;

/// Volterra integral equation solvers of the second kind.
pub mod vie2;

/// Quadrature weights and the integrators that collect them.
pub mod weights;

/// Crate version as reported by `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
