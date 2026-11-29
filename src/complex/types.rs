//
// Project : KadanoffBaym
// File    : src/complex/types.rs
// Purpose : the Complex type: definition, constants, constructors and
//           conversions
//

/// Double-precision complex number `{ re, im }`, hand-written instead of
/// relying on a `num-complex` dependency.
#[derive(Clone, Copy, PartialEq, Default)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    /// The additive identity.
    pub const ZERO: Complex = Complex { re: 0.0, im: 0.0 };

    /// The multiplicative identity.
    pub const ONE: Complex = Complex { re: 1.0, im: 0.0 };

    /// The imaginary unit.
    pub const I: Complex = Complex { re: 0.0, im: 1.0 };

    /// Construct from real and imaginary parts.
    #[inline]
    pub const fn new(re: f64, im: f64) -> Complex {
        Complex { re, im }
    }

    /// Construct from polar coordinates `(r, theta)`.
    #[inline]
    pub fn from_polar(r: f64, theta: f64) -> Complex {
        Complex::new(r * theta.cos(), r * theta.sin())
    }
}

impl From<f64> for Complex {
    #[inline]
    fn from(x: f64) -> Complex {
        Complex::new(x, 0.0)
    }
}

impl From<(f64, f64)> for Complex {
    #[inline]
    fn from((re, im): (f64, f64)) -> Complex {
        Complex::new(re, im)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_polar_and_conversions() {
        for (r, th) in [(2.0f64, 0.9f64), (0.5, -2.3)] {
            let p = Complex::from_polar(r, th);
            assert!((p.abs() - r).abs() < 1e-14, "modulus of {p}");
            assert!((p.arg() - th).abs() < 1e-14, "argument of {p}");
        }
        assert_eq!(Complex::from(2.0), Complex::new(2.0, 0.0));
        assert_eq!(Complex::from((1.0, -1.0)), Complex::new(1.0, -1.0));
    }
}
