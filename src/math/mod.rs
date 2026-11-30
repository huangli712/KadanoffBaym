//
// Project : SuDi (苏堤)
// File    : src/math/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : distribution functions, densities of states, interpolation,
//           extrapolation and differentiation, and the deterministic
//           pseudo-random streams of the tests
//

mod bose;
mod deriv;
mod dos;
mod extrap;
mod fermi;
mod interp;
mod rng;

pub use dos::{BetheDos, GaussianDos, OhmicSymDos};
pub use extrap::MovingStageWorkspace;

pub use bose::bose;
pub use deriv::{deriv1_element, deriv1_lmix, deriv1_matsubara, deriv2_element, deriv2_lmix};
pub use extrap::{extrapolate_timestep, extrapolate_timestep_moving};
pub use extrap::{extrapolate_timestep_cf, extrapolate_timestep_of_order};
pub use interp::interpolation;
pub use rng::{rand_block, rand_c64_scaled, rand_unit, randn};

pub(crate) use bose::bose_tau;
pub(crate) use fermi::{fermi, fermi_tau};
