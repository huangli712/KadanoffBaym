// Project : KadanoffBaym
// File    : tests/dyson/main.rs
// Purpose : real-time Dyson solvers: full propagation, Matsubara,
//           convergence, equation-of-motion residuals
//

#[path = "../util/mod.rs"]
mod tutil;

mod convergence;
mod eom;
mod matsubara;
mod realtime;
