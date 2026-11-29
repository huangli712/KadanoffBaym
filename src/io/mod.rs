//
// Project : SuDi (苏堤)
// File    : src/io/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : plain-text serialization of the core containers (standard,
//           moving, steady-state, pseudo-particle), split by container
//

mod error;
mod format;
mod green;
mod lines;
mod moving;
mod pseudo;
mod steady;

pub use error::IoError;

pub use format::{fmt_e17, fmt_g17};
pub use green::{green_partial_from_str, read_contour};
pub use moving::{moving_green_from_str, moving_time_function_from_str};
pub use moving::{read_moving_green, write_moving_green};
pub use moving::{read_moving_time_function, write_moving_time_function};
pub use pseudo::{pseudo_green_from_str, read_pseudo_green, write_pseudo_green};
