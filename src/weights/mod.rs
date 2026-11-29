//
// Project : SuDi (苏堤)
// File    : src/weights/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : integration orders and the Integrator bundle
//

mod backward;
mod boundary;
mod gregory;
mod integrator;
mod poly;
mod rational;
mod types;

pub use integrator::Integrator;
pub use types::BackwardDifferentiationWeights;
pub use types::BoundaryConvolutionWeights;
pub use types::GregoryIntegrationWeights;
pub use types::PolynomialDifferentiationWeights;
pub use types::PolynomialIntegrationWeights;
pub use types::PolynomialInterpolationWeights;
