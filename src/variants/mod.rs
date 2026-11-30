//
// Project : SuDi (苏堤)
// File    : src/variants/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : container family operations: moving-window, pseudo-particle,
//           and steady-state containers
//

mod moving;
mod pseudo;
mod steady;

pub use moving::{copy_timestep, moving_distance, moving_distance_at};
pub use moving::{forward, incr_step, lmul_step, rmul_step, smul_step};
pub use moving::{init_from_function, init_from_green, init_from_green_herm, init_from_steady};
pub use pseudo::pseudo_timestep;
