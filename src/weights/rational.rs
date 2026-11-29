//
// Project : SuDi (苏堤)
// File    : src/weights/rational.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : exact rational arithmetic (i128) of the weight calculators
//

/// Exact rational number (i128 numerator / denominator, always reduced,
/// denominator > 0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Rational {
    /// Numerator.
    pub(super) num: i128,

    /// Denominator, always positive.
    pub(super) den: i128,
}

impl Rational {
    /// Build the reduced fraction `num / den` with a positive denominator;
    /// panics on a zero denominator.
    pub(super) fn new(num: i128, den: i128) -> Rational {
        assert!(den != 0, "Rational: zero denominator");
        let (mut n, mut d) = (num, den);
        if d < 0 {
            n = -n;
            d = -d;
        }
        let g = Self::gcd(n.abs(), d);
        Rational {
            num: n / g,
            den: d / g,
        }
    }

    /// The integer `n` as a rational number.
    pub(super) fn from_int(n: i128) -> Rational {
        Rational { num: n, den: 1 }
    }

    /// The value as `f64`, `num as f64 / den as f64`.
    pub(super) fn to_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }

    /// Sum.
    pub(super) fn add(self, o: Rational) -> Rational {
        Rational::new(self.num * o.den + o.num * self.den, self.den * o.den)
    }

    /// Difference.
    pub(super) fn sub(self, o: Rational) -> Rational {
        Rational::new(self.num * o.den - o.num * self.den, self.den * o.den)
    }

    /// Quotient; panics on a zero divisor.
    pub(super) fn div(self, o: Rational) -> Rational {
        Rational::new(self.num * o.den, self.den * o.num)
    }

    /// Greatest common divisor of `a` and `b`.
    pub(super) fn gcd(a: i128, b: i128) -> i128 {
        if b == 0 { a } else { Self::gcd(b, a % b) }
    }
}
