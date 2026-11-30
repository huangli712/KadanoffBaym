// Project : KadanoffBaym
// File    : tests/convolution/main.rs
// Purpose : convolution kernels, incremental kernels, and reference
//           comparisons
//

#[path = "../util/mod.rs"]
mod tutil;
#[path = "../../util/mod.rs"]
mod util;

mod incremental;
mod kernels;
mod nonsquare;
mod reference;
mod response;
mod workspace;
