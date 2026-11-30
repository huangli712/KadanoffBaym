//
// Project : SuDi (苏堤)
// File    : src/math/rng.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : deterministic pseudo-random streams for the tests and the
//           benchmark drivers
//

use std::f64::consts::PI;

use crate::complex::Complex;

/// One step of the splitmix64 generator: advances `state` and returns
/// the next `u64`.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// Standard normal `f64` (Box-Muller transform).
///
/// `state` is the generator state.
pub fn randn(state: &mut u64) -> f64 {
    let u1 = rand_unit(state).max(1e-300);
    let u2 = rand_unit(state);
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

/// Uniform `f64` in `[0, 1)` carrying 53 random bits.
///
/// `state` is the generator state.
pub fn rand_unit(state: &mut u64) -> f64 {
    (splitmix64(state) >> 11) as f64 / (1u64 << 53) as f64
}

/// Uniform complex number in the square `[-scale/2, scale/2)^2`; the
/// real part is drawn first.
///
/// `state` is the generator state.
pub fn rand_c64_scaled(state: &mut u64, scale: f64) -> Complex {
    let re = (rand_unit(state) - 0.5) * scale;
    let im = (rand_unit(state) - 0.5) * scale;
    Complex::new(re, im)
}

/// A block of `nel` complex values with both parts in `[-1, 1)`, in the
/// order of the draws; a convenience for filling the orbital blocks of
/// the test objects.
///
/// `state` is the generator state and `nel` the number of values.
pub fn rand_block(state: &mut u64, nel: usize) -> Vec<Complex> {
    (0..nel).map(|_| rand_c64_scaled(state, 2.0)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The step agrees with an independent implementation: the first
    /// four outputs for the state 0.
    #[test]
    fn splitmix64_reference_sequence() {
        let mut s = 0u64;
        let got: Vec<u64> = (0..4).map(|_| splitmix64(&mut s)).collect();
        assert_eq!(
            got,
            [
                0xE220_A839_7B1D_CDAF,
                0x6E78_9E6A_A1B9_65F4,
                0x06C4_5D18_8009_454F,
                0xF88B_B8A8_724C_81EC
            ]
        );
        // the state advanced by the golden gamma once per call
        assert_eq!(s, 0u64.wrapping_add(0x9E3779B97F4A7C15).wrapping_mul(4));
    }

    /// The normal stream has zero mean and unit variance.
    #[test]
    fn randn_moments() {
        let mut s = 0x9E3779B97F4A7C15u64;
        let xs: Vec<f64> = (0..20_000).map(|_| randn(&mut s)).collect();
        assert!(xs.iter().all(|x| x.is_finite()));
        let n = xs.len() as f64;
        let mean = xs.iter().sum::<f64>() / n;
        let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
        assert!(mean.abs() < 0.05, "mean {mean}");
        assert!((var - 1.0).abs() < 0.05, "variance {var}");
    }

    /// The unit stream stays in `[0, 1)` and is centered at one half.
    #[test]
    fn rand_unit_range_and_mean() {
        let mut s = 12345u64;
        let xs: Vec<f64> = (0..10_000).map(|_| rand_unit(&mut s)).collect();
        assert!(xs.iter().all(|&x| (0.0..1.0).contains(&x)));
        let mean = xs.iter().sum::<f64>() / xs.len() as f64;
        assert!((mean - 0.5).abs() < 0.02, "mean {mean}");
    }

    /// Both parts fill `[-scale/2, scale/2)` and are drawn from
    /// independent draws (the defect to catch is a stream with equal
    /// real and imaginary parts).
    #[test]
    fn rand_c64_scaled_range_and_independent_parts() {
        let mut s = 7u64;
        let xs: Vec<Complex> = (0..5000).map(|_| rand_c64_scaled(&mut s, 2.0)).collect();
        assert!(
            xs.iter()
                .all(|z| (-1.0..1.0).contains(&z.re) && (-1.0..1.0).contains(&z.im))
        );
        assert!(xs.iter().all(|z| z.re != z.im));
        let (mut re, mut im) = (0.0, 0.0);
        for z in &xs {
            re += z.re;
            im += z.im;
        }
        let n = xs.len() as f64;
        assert!(
            (re / n).abs() < 0.05 && (im / n).abs() < 0.05,
            "means {re} {im}"
        );
    }

    /// A block has the requested length and is the sequence of the
    /// single draws.
    #[test]
    fn rand_block_is_the_sequence_of_draws() {
        let (mut a, mut b) = (11u64, 11u64);
        let block = rand_block(&mut a, 7);
        let single: Vec<Complex> = (0..7).map(|_| rand_c64_scaled(&mut b, 2.0)).collect();
        assert_eq!(block.len(), 7);
        assert!(block.iter().zip(&single).all(|(x, y)| x == y));
        assert_eq!(a, b);
    }
}
