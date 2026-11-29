//
// Project : SuDi (苏堤)
// File    : src/complex/funcs.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : elementary functions and derived traits of Complex:
//           conjugate, modulus, argument, exponential, summation,
//           Display and Debug
//

use std::fmt::{Debug, Display, Formatter, Result};
use std::iter::Sum;

use crate::complex::Complex;

impl Complex {
    /// Complex conjugate.
    #[inline]
    pub const fn conj(self) -> Complex {
        Complex {
            re: self.re,
            im: -self.im,
        }
    }

    /// Squared modulus `re*re + im*im`.
    #[inline]
    pub fn abs_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Modulus `|z|`, overflow-safe scaled form.
    #[inline]
    pub fn abs(self) -> f64 {
        let (a, b) = (self.re.abs(), self.im.abs());
        if a == 0.0 && b == 0.0 {
            0.0
        } else if a >= b {
            let r = b / a;
            a * (1.0 + r * r).sqrt()
        } else {
            let r = a / b;
            b * (1.0 + r * r).sqrt()
        }
    }

    /// Argument `atan2(im, re)`.
    #[inline]
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    /// Complex exponential `exp(x + iy) = e^x (cos y + i sin y)`.
    #[inline]
    pub fn exp(self) -> Complex {
        let m = self.re.exp();
        Complex::new(m * self.im.cos(), m * self.im.sin())
    }
}

impl Sum for Complex {
    /// Fold the iterator over `+`, starting from zero.
    fn sum<I: Iterator<Item = Complex>>(iter: I) -> Complex {
        iter.fold(Complex::ZERO, |a, b| a + b)
    }
}

impl Display for Complex {
    /// Write `re`, the sign of the imaginary part, `|im|` and `i`, as in
    /// `2+3i` or `2-3i`; a negative zero imaginary part prints `2-0i`.
    ///
    /// `f` is the formatter.
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        let sign = if self.im < 0.0 || (self.im == 0.0 && self.im.is_sign_negative()) {
            "-"
        } else {
            "+"
        };
        write!(f, "{}{}{}i", self.re, sign, self.im.abs())
    }
}

impl Debug for Complex {
    /// Write `Complex(re, im)`.
    ///
    /// `f` is the formatter.
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        write!(f, "Complex({}, {})", self.re, self.im)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Modulus and squared modulus, including components of size 1e300.
    #[test]
    fn abs_and_abs_sqr() {
        let a = Complex::new(3.0, 4.0);
        assert_eq!(a.abs_sqr(), 25.0);
        assert_eq!(a.abs(), 5.0);
        // overflow safety: huge components
        let h = Complex::new(1e300, 1e300);
        assert!((h.abs() - 1.4142135623730951e300).abs() < 1e287);
    }

    /// Conjugation commutes with `exp`; modulus and argument of `exp(z)`;
    /// Euler's identity `exp(i pi) = -1`.
    #[test]
    fn exp_modulus_and_argument() {
        let z = Complex::new(0.3, 0.7);
        assert!((z.exp().conj() - z.conj().exp()).abs() < 1e-15, "conj exp");
        // |exp(z)| = exp(x) and arg(exp(z)) = y, for growing and decaying z
        for z in [Complex::new(0.3, 0.7), Complex::new(-2.0, 1.1)] {
            let e = z.exp();
            assert!((e.abs() - z.re.exp()).abs() < 1e-15, "exp modulus of {z}");
            assert!((e.arg() - z.im).abs() < 1e-15, "exp argument of {z}");
        }
        // exp(i pi) = -1
        let euler = (Complex::I * std::f64::consts::PI).exp() + Complex::ONE;
        assert!(euler.abs() < 1e-15, "exp(i pi) + 1 = {euler}");
    }

    /// The `Display` form `re +/- im i` and the `Debug` form.
    #[test]
    fn display_and_debug() {
        assert_eq!(Complex::from(2.0).to_string(), "2+0i");
        assert_eq!(Complex::from((1.0, -1.0)).to_string(), "1-1i");
        assert_eq!(
            format!("{:?}", Complex::new(0.5, 0.25)),
            "Complex(0.5, 0.25)"
        );
    }
}
