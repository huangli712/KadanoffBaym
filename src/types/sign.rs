//
// Project : SuDi (苏堤)
// File    : src/types/sign.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : particle statistics sign
//

/// Particle statistics sign (FERMI = -1, BOSE = +1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sign {
    /// Fermionic statistics, sign `-1`.
    Fermi,

    /// Bosonic statistics, sign `+1`.
    Bose,
}

impl Sign {
    /// Integer code (`-1` fermions, `+1` bosons).
    #[inline]
    pub fn as_i64(self) -> i64 {
        match self {
            Sign::Fermi => -1,
            Sign::Bose => 1,
        }
    }

    /// The statistics of the integer code (`-1` or `1`); panics otherwise.
    ///
    /// `s` is the integer statistics code.
    pub fn from_i64(s: i64) -> Sign {
        match s {
            -1 => Sign::Fermi,
            1 => Sign::Bose,
            other => panic!("Sign::from_i64: expected -1 or 1, got {other}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The integer codes of the two statistics round-trip.
    #[test]
    fn sign_codes() {
        assert_eq!(Sign::Fermi.as_i64(), -1);
        assert_eq!(Sign::Bose.as_i64(), 1);
        assert_eq!(Sign::from_i64(-1), Sign::Fermi);
        assert_eq!(Sign::from_i64(1), Sign::Bose);
    }

    /// An integer code other than `-1` and `1` is rejected.
    #[test]
    #[should_panic(expected = "Sign::from_i64: expected -1 or 1, got 0")]
    fn rejects_from_i64_other_codes() {
        let _ = Sign::from_i64(0);
    }
}
