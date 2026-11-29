//
// Project : SuDi (苏堤)
// File    : src/weights/integrator.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : bundle of all weight tables for a given solver order
//

//!
//! *Remarks* : *Weight Bundle*
//!
//! The bundle holds the six weight tables of one solver order `k`:
//! polynomial interpolation and differentiation, polynomial integration,
//! backward differentiation, Gregory integration, and boundary convolution.
//!

use std::sync::{Mutex, OnceLock};

use crate::weights::BackwardDifferentiationWeights;
use crate::weights::BoundaryConvolutionWeights;
use crate::weights::GregoryIntegrationWeights;
use crate::weights::PolynomialDifferentiationWeights;
use crate::weights::PolynomialIntegrationWeights;
use crate::weights::PolynomialInterpolationWeights;

/// Bundle of all weight tables for a given solver order `k`.
#[derive(Clone)]
pub struct Integrator {
    /// Solver order `k` (1 to 5).
    pub k: i64,

    /// Polynomial interpolation weights.
    pub piw: PolynomialInterpolationWeights,

    /// Polynomial differentiation weights.
    pub pdw: PolynomialDifferentiationWeights,

    /// Polynomial integration weights.
    pub xiw: PolynomialIntegrationWeights,

    /// Backward differentiation weights, of order `k + 1`.
    pub bdw: BackwardDifferentiationWeights,

    /// Gregory integration weights.
    pub giw: GregoryIntegrationWeights,

    /// Boundary convolution weights.
    pub bcw: BoundaryConvolutionWeights,
}

impl Integrator {
    /// Build the weight tables of order `k` (`1 <= k <= 5`). The tables
    /// are a pure function of `k`, and the exact-rational construction
    /// costs far more than a clone of the few-KB result, so each order is
    /// built once and later calls return a clone of the cached bundle.
    pub fn new(k: i64) -> Self {
        assert!((1..=5).contains(&k), "Integrator: 1 <= k <= 5, got {k}");
        /// The bundles built so far, indexed by the order.
        static CACHE: OnceLock<Mutex<[Option<Integrator>; 6]>> = OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new([None, None, None, None, None, None]));
        let mut slot = cache.lock().unwrap();
        if let Some(cached) = &slot[k as usize] {
            return cached.clone();
        }
        let it = Integrator {
            k,
            piw: PolynomialInterpolationWeights::new(k),
            pdw: PolynomialDifferentiationWeights::new(k),
            xiw: PolynomialIntegrationWeights::new(k),
            bdw: BackwardDifferentiationWeights::new(k),
            giw: GregoryIntegrationWeights::new(k),
            bcw: BoundaryConvolutionWeights::new(k),
        };
        slot[k as usize] = Some(it.clone());
        it
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Repeated construction returns equal tables that do not share their
    /// storage.
    #[test]
    fn cached_construction_returns_equal_tables() {
        let a = Integrator::new(5);
        let b = Integrator::new(5);
        assert_eq!(a.giw.sigma, b.giw.sigma);
        assert_eq!(a.giw.big_s, b.giw.big_s);
        assert_eq!(a.giw.omega, b.giw.omega);
        assert_eq!(a.bcw.w, b.bcw.w);
        assert_eq!(a.pdw.w, b.pdw.w);
        assert_eq!(a.bdw.w, b.bdw.w);
        assert_eq!(a.piw.w, b.piw.w);
        assert_eq!(a.xiw.w, b.xiw.w);
        // clones must not alias the cached storage
        assert_ne!(a.giw.sigma.as_ptr(), b.giw.sigma.as_ptr());
    }

    /// The order `k` maps to the Gregory weights of order `k` and to the
    /// backward differentiation weights of order `k + 1`; the expected
    /// tables are listed below.
    #[test]
    fn integrator_order_mapping_k_1_to_5() {
        let tol = 1e-14;
        // Gregory boundary weights omega_j
        let greg: Vec<Vec<f64>> = vec![
            vec![5.0 / 12.0, 13.0 / 12.0],
            vec![3.0 / 8.0, 7.0 / 6.0, 23.0 / 24.0],
            vec![251.0 / 720.0, 299.0 / 240.0, 211.0 / 240.0, 739.0 / 720.0],
            vec![
                95.0 / 288.0,
                317.0 / 240.0,
                23.0 / 30.0,
                793.0 / 720.0,
                157.0 / 160.0,
            ],
            vec![
                19087.0 / 60480.0,
                84199.0 / 60480.0,
                18869.0 / 30240.0,
                37621.0 / 30240.0,
                55031.0 / 60480.0,
                61343.0 / 60480.0,
            ],
        ];
        // Backward differentiation weights of order k + 1 (BDF(k+1))
        let bdf: Vec<Vec<f64>> = vec![
            vec![3.0 / 2.0, -2.0, 1.0 / 2.0],
            vec![11.0 / 6.0, -3.0, 3.0 / 2.0, -1.0 / 3.0],
            vec![25.0 / 12.0, -4.0, 3.0, -4.0 / 3.0, 1.0 / 4.0],
            vec![137.0 / 60.0, -5.0, 5.0, -10.0 / 3.0, 5.0 / 4.0, -1.0 / 5.0],
            vec![
                147.0 / 60.0,
                -6.0,
                15.0 / 2.0,
                -20.0 / 3.0,
                15.0 / 4.0,
                -6.0 / 5.0,
                1.0 / 6.0,
            ],
        ];
        for k in 1..=5i64 {
            let integ = Integrator::new(k);
            assert_eq!(integ.k, k);
            assert_eq!(integ.giw.k, k);
            assert_eq!(integ.bdw.k, k + 1);
            // BCW dims: (k-1, k+1, k+1)
            assert_eq!(integ.bcw.w.len(), ((k - 1) * (k + 1) * (k + 1)) as usize);
            // Gregory tail weights
            for (i, want) in greg[(k - 1) as usize].iter().enumerate() {
                let got = integ.giw.omega[i];
                assert!(
                    (got - *want).abs() <= tol + tol * want.abs(),
                    "k={k} omega[{i}] = {got}, want {want}"
                );
            }
            // Interior Gregory weights are unity
            let n = (4 * k + 4) as usize;
            let j = (2 * k + 2) as usize;
            assert!((integ.giw.at(n, j) - 1.0).abs() <= 2.0 * tol);
            // BDW (round-off grows slightly with k, about 4e-14 for k = 5)
            let btol = if k <= 3 { tol } else { 1e-12 };
            for (l, want) in bdf[(k - 1) as usize].iter().enumerate() {
                let got = integ.bdw.at(l);
                assert!(
                    (got - *want).abs() <= btol + btol * want.abs(),
                    "k={k} bdw[{l}] = {got}, want {want}"
                );
            }
        }
        // k = 1: the boundary corrections are not defined, so W is empty
        // (checked above) and BCW.k stays 1.
        let integ = Integrator::new(1);
        assert_eq!(integ.bcw.k, 1);
    }
}
