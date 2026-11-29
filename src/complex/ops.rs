//
// Project : SuDi (苏堤)
// File    : src/complex/ops.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : complex arithmetic: the +, -, *, / operators, their
//           in-place forms, and the mixed real arithmetic
//

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::complex::Complex;

impl Complex {
    /// Multiplicative inverse `1/z` (scaled for overflow safety).
    #[inline]
    fn inv(self) -> Complex {
        let (a, b) = (self.re, self.im);
        if a.abs() >= b.abs() {
            let r = b / a;
            let d = a + b * r;
            Complex::new(1.0 / d, -r / d)
        } else {
            let r = a / b;
            let d = a * r + b;
            Complex::new(r / d, -1.0 / d)
        }
    }

    /// Scale by a real factor.
    ///
    /// `s` is the real factor.
    #[inline]
    pub fn scale(self, s: f64) -> Complex {
        Complex::new(self.re * s, self.im * s)
    }
}

impl Add for Complex {
    /// The sum is a complex number.
    type Output = Complex;

    /// Component-wise sum.
    ///
    /// `rhs` is the right-hand side.
    #[inline]
    fn add(self, rhs: Complex) -> Complex {
        Complex::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Sub for Complex {
    /// The difference is a complex number.
    type Output = Complex;

    /// Component-wise difference.
    ///
    /// `rhs` is the right-hand side.
    #[inline]
    fn sub(self, rhs: Complex) -> Complex {
        Complex::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl Mul for Complex {
    /// The product is a complex number.
    type Output = Complex;

    /// Product `(a + ib)(c + id) = (ac - bd) + i(ad + bc)`.
    ///
    /// `rhs` is the right-hand side.
    #[inline]
    fn mul(self, rhs: Complex) -> Complex {
        Complex::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl Div for Complex {
    /// The quotient is a complex number.
    type Output = Complex;

    /// Quotient `self / rhs`: `self` times the inverse of `rhs`. A zero
    /// divisor gives non-finite components instead of a panic.
    #[inline]
    fn div(self, rhs: Complex) -> Complex {
        Complex::mul(self, rhs.inv())
    }
}

impl Neg for Complex {
    /// The negated number is complex.
    type Output = Complex;

    /// Additive inverse `-z`.
    #[inline]
    fn neg(self) -> Complex {
        Complex::new(-self.re, -self.im)
    }
}

impl AddAssign for Complex {
    /// In-place addition `self += rhs`.
    #[inline]
    fn add_assign(&mut self, rhs: Complex) {
        *self = *self + rhs;
    }
}

impl SubAssign for Complex {
    /// In-place subtraction `self -= rhs`.
    #[inline]
    fn sub_assign(&mut self, rhs: Complex) {
        *self = *self - rhs;
    }
}

impl MulAssign for Complex {
    /// In-place multiplication `self *= rhs`.
    #[inline]
    fn mul_assign(&mut self, rhs: Complex) {
        *self = *self * rhs;
    }
}

impl DivAssign for Complex {
    /// In-place division `self /= rhs`.
    #[inline]
    fn div_assign(&mut self, rhs: Complex) {
        *self = *self / rhs;
    }
}

/// Addition of a complex number and a real number.
impl Add<f64> for Complex {
    /// The sum is a complex number.
    type Output = Complex;

    /// The real part is shifted: `(a + r) + ib`.
    ///
    /// `rhs` is the real right-hand side `r`.
    #[inline]
    fn add(self, rhs: f64) -> Complex {
        Complex::new(self.re + rhs, self.im)
    }
}

impl Sub<f64> for Complex {
    /// The difference is a complex number.
    type Output = Complex;

    /// The real part is shifted: `(a - r) + ib`.
    ///
    /// `rhs` is the real right-hand side `r`.
    #[inline]
    fn sub(self, rhs: f64) -> Complex {
        Complex::new(self.re - rhs, self.im)
    }
}

impl Mul<f64> for Complex {
    /// The product is a complex number.
    type Output = Complex;

    /// Both components are scaled by `r`.
    ///
    /// `rhs` is the real right-hand side `r`.
    #[inline]
    fn mul(self, rhs: f64) -> Complex {
        self.scale(rhs)
    }
}

impl Div<f64> for Complex {
    /// The quotient is a complex number.
    type Output = Complex;

    /// Both components are divided by `r`.
    ///
    /// `rhs` is the real right-hand side `r`.
    #[inline]
    fn div(self, rhs: f64) -> Complex {
        Complex::new(self.re / rhs, self.im / rhs)
    }
}

impl Add<Complex> for f64 {
    /// The sum is a complex number.
    type Output = Complex;

    /// Sum of a real number and a complex number.
    ///
    /// `rhs` is the complex right-hand side.
    #[inline]
    fn add(self, rhs: Complex) -> Complex {
        Complex::new(self + rhs.re, rhs.im)
    }
}

impl Sub<Complex> for f64 {
    /// The difference is a complex number.
    type Output = Complex;

    /// Difference `r - (a + ib) = (r - a) - ib`.
    ///
    /// `rhs` is the complex right-hand side.
    #[inline]
    fn sub(self, rhs: Complex) -> Complex {
        Complex::new(self - rhs.re, -rhs.im)
    }
}

impl Mul<Complex> for f64 {
    /// The product is a complex number.
    type Output = Complex;

    /// Product of a real factor and a complex number.
    ///
    /// `rhs` is the complex right-hand side.
    #[inline]
    fn mul(self, rhs: Complex) -> Complex {
        rhs.scale(self)
    }
}

/// Assert two complex numbers are close within `tol` (absolute).
#[cfg(test)]
fn assert_close(actual: Complex, expected: Complex, tol: f64, what: &str) {
    let d = (actual - expected).abs();
    assert!(
        d <= tol,
        "{what}: got {actual}, expected {expected}, |diff| = {d} > {tol}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The four operators, negation, and a divide-multiply round trip.
    #[test]
    fn arithmetic_roundtrip() {
        let a = Complex::new(3.0, 4.0);
        let b = Complex::new(1.0, -2.0);
        assert_close(a + b, Complex::new(4.0, 2.0), 1e-15, "add");
        assert_close(a - b, Complex::new(2.0, 6.0), 1e-15, "sub");
        assert_close(a * b, Complex::new(11.0, -2.0), 1e-15, "mul");
        assert_close(a / b, Complex::new(-1.0, 2.0), 1e-15, "div");
        assert_close((a / b) * b, a, 1e-14, "div-mul roundtrip");
        assert_close(-a, Complex::new(-3.0, -4.0), 0.0, "neg");
    }

    /// Mixed real/complex operators with the real operand on either side.
    #[test]
    fn mixed_real_ops() {
        let a = Complex::new(1.5, 2.5);
        assert_close(a + 1.0, Complex::new(2.5, 2.5), 0.0, "c + r");
        assert_close(1.0 + a, Complex::new(2.5, 2.5), 0.0, "r + c");
        assert_close(a - 1.0, Complex::new(0.5, 2.5), 0.0, "c - r");
        assert_close(1.0 - a, Complex::new(-0.5, -2.5), 0.0, "r - c");
        assert_close(a * 2.0, Complex::new(3.0, 5.0), 0.0, "c * r");
        assert_close(2.0 * a, Complex::new(3.0, 5.0), 0.0, "r * c");
        assert_close(a / 2.0, Complex::new(0.75, 1.25), 0.0, "c / r");
    }

    /// The inverse up to components of size 1e300, division by zero without
    /// a panic, and `i * i = -1`.
    #[test]
    fn inverse_and_division() {
        let a = Complex::new(3.0, 4.0);
        assert_close(a.inv() * a, Complex::ONE, 1e-16, "inv * self");
        // Overflow-safety: huge components.
        let h = Complex::new(1e300, 1e300);
        assert_close(h.inv() * h, Complex::ONE, 1e-16, "huge inv roundtrip");
        // Division by zero yields non-finite values, never panics.
        let z = Complex::ZERO;
        let q = a / z;
        assert!(!q.re.is_finite() || !q.im.is_finite());
        assert_close(Complex::I * Complex::I, -Complex::ONE, 0.0, "i*i = -1");
    }
}
