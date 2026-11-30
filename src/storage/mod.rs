//
// Project : SuDi (苏堤)
// File    : src/storage/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : container storage access: indexing, block copies,
//           submatrices, and single-timestep extraction
//

mod copyzone;
mod elemcpy;
mod indexing;
mod submatrix;
mod timestep;

pub use submatrix::{set_submatrix, submatrix};
pub use timestep::{set_timestep_at, timestep_at};
