//
// Project : SuDi (苏堤)
// File    : src/algebra/core.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : non-in-place algebra
//

//!
//! The in-place kernels are the methods of the containers; the functions
//! here are their owned counterparts, returning new objects.
//!

use crate::complex::Complex;
use crate::types::{ContourGreen, GreenTimeStep, TimeFunction};
use crate::types::{LessComp, LmixComp, MatComp, RetComp};

/// In-place kernels required by the owned algebra.
pub trait Algebra: Clone {
    /// `self += other`.
    fn incr_by(&mut self, other: &Self);

    /// `self *= alpha`.
    fn smul_c(&mut self, alpha: Complex);
}

impl Algebra for ContourGreen {
    /// Forwards to the inherent `incr_by`.
    ///
    /// `other` is the object added.
    fn incr_by(&mut self, other: &Self) {
        ContourGreen::incr_by(self, other);
    }

    /// Forwards to the inherent `smul`.
    ///
    /// `alpha` is the scaling factor.
    fn smul_c(&mut self, alpha: Complex) {
        ContourGreen::smul(self, alpha);
    }
}

impl Algebra for GreenTimeStep {
    /// Forwards to the inherent `incr_by`.
    ///
    /// `other` is the object added.
    fn incr_by(&mut self, other: &Self) {
        GreenTimeStep::incr_by(self, other);
    }

    /// Forwards to the inherent `smul`.
    ///
    /// `alpha` is the scaling factor.
    fn smul_c(&mut self, alpha: Complex) {
        GreenTimeStep::smul(self, alpha);
    }
}

impl Algebra for TimeFunction {
    /// Forwards to the inherent `incr_by`.
    ///
    /// `other` is the object added.
    fn incr_by(&mut self, other: &Self) {
        TimeFunction::incr_by(self, other);
    }

    /// Forwards to the inherent `smul`.
    ///
    /// `alpha` is the scaling factor.
    fn smul_c(&mut self, alpha: Complex) {
        TimeFunction::smul(self, alpha);
    }
}

impl Algebra for MatComp {
    /// Forwards to the inherent `incr_by`.
    ///
    /// `other` is the object added.
    fn incr_by(&mut self, other: &Self) {
        MatComp::incr_by(self, other);
    }

    /// Forwards to the inherent `smul`.
    ///
    /// `alpha` is the scaling factor.
    fn smul_c(&mut self, alpha: Complex) {
        MatComp::smul(self, alpha);
    }
}

impl Algebra for RetComp {
    /// Forwards to the inherent `incr_by`.
    ///
    /// `other` is the object added.
    fn incr_by(&mut self, other: &Self) {
        RetComp::incr_by(self, other);
    }

    /// Forwards to the inherent `smul`.
    ///
    /// `alpha` is the scaling factor.
    fn smul_c(&mut self, alpha: Complex) {
        RetComp::smul(self, alpha);
    }
}

impl Algebra for LmixComp {
    /// Forwards to the inherent `incr_by`.
    ///
    /// `other` is the object added.
    fn incr_by(&mut self, other: &Self) {
        LmixComp::incr_by(self, other);
    }

    /// Forwards to the inherent `smul`.
    ///
    /// `alpha` is the scaling factor.
    fn smul_c(&mut self, alpha: Complex) {
        LmixComp::smul(self, alpha);
    }
}

impl Algebra for LessComp {
    /// Forwards to the inherent `incr_by`.
    ///
    /// `other` is the object added.
    fn incr_by(&mut self, other: &Self) {
        LessComp::incr_by(self, other);
    }

    /// Forwards to the inherent `smul`.
    ///
    /// `alpha` is the scaling factor.
    fn smul_c(&mut self, alpha: Complex) {
        LessComp::smul(self, alpha);
    }
}

/// `a + b` (new object).
pub fn add<T: Algebra>(a: &T, b: &T) -> T {
    let mut out = a.clone();
    out.incr_by(b);
    out
}

/// `a - b` (new object).
pub fn sub<T: Algebra>(a: &T, b: &T) -> T {
    let mut out = b.clone();
    out.smul_c(Complex::new(-1.0, 0.0));
    out.incr_by(a);
    out
}

/// `alpha * a` (new object), complex scalar.
pub fn smul_c<T: Algebra>(a: &T, alpha: Complex) -> T {
    let mut out = a.clone();
    out.smul_c(alpha);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::linalg::DenseMat;
    use crate::types::{Contour, Sign};

    use crate::types::MATSUBARA;

    use crate::storage::timestep_at;

    /// `alpha * a` (new object), real scalar.
    fn smul_f64<T: Algebra>(a: &T, alpha: f64) -> T {
        smul_c(a, Complex::new(alpha, 0.0))
    }

    /// A deterministic 2 x 2 block in row-major order, distinct for every seed.
    fn algebra_block(seed: f64) -> [Complex; 4] {
        [
            Complex::new(seed, 1.0),
            Complex::new(-2.0, seed + 1.0),
            Complex::new(3.0, -(seed + 2.0)),
            Complex::new(seed / 2.0, -4.0),
        ]
    }

    /// Fill the four components of `g` with distinct blocks.
    fn fill_algebra_green(g: &mut ContourGreen, offset: f64) {
        let (nt, ntau) = (g.nt as i64, g.ntau as i64);
        for q in 0..=ntau {
            g.mat_raw_block_mut(q)
                .copy_from_slice(&algebra_block(offset + 11.0 + q as f64));
        }
        for i in 0..=nt {
            for j in 0..=i {
                g.ret_raw_block_mut(i, j)
                    .copy_from_slice(&algebra_block(offset + 111.0 + 10.0 * i as f64 + j as f64));
            }
            for q in 0..=ntau {
                g.lmix_raw_block_mut(i, q)
                    .copy_from_slice(&algebra_block(offset + 211.0 + 10.0 * i as f64 + q as f64));
            }
            for j in i..=nt {
                g.less_raw_block_mut(i, j)
                    .copy_from_slice(&algebra_block(offset + 311.0 + 10.0 * i as f64 + j as f64));
            }
        }
    }

    /// The basic algebra round-trip checks shared by every container type.
    fn basic_algebra_checks<T>(m1: &T, m2: &T, m3: &T)
    where
        T: Algebra + PartialEq,
    {
        assert!(add(m1, m2) == *m3);
        assert!(sub(m3, m1) == *m2);
        assert!(sub(m3, m2) == *m1);
        assert!(smul_f64(m1, 3.0) == *m3);
        assert!(smul_f64(m1, 2.0) == *m2);
        let combined = add(&smul_f64(m2, 2.0), &smul_f64(m1, -1.0));
        assert!(combined == *m3);
    }

    /// Addition, subtraction and scaling of single-time functions.
    #[test]
    fn time_function_basic_algebra() {
        let (v1, v2, v3) = (
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 0.0),
            Complex::new(3.0, 0.0),
        );
        let cf1 = TimeFunction::new(200, 2, 2, v1);
        let cf2 = TimeFunction::new(200, 2, 2, v2);
        let cf3 = TimeFunction::new(200, 2, 2, v3);
        basic_algebra_checks(&cf1, &cf2, &cf3);
    }

    /// Addition, subtraction and scaling of Matsubara components.
    #[test]
    fn mat_basic_algebra() {
        let (v1, v2, v3) = (
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 0.0),
            Complex::new(3.0, 0.0),
        );
        let m1 = MatComp::new(1000, 2, 2, v1);
        let m2 = MatComp::new(1000, 2, 2, v2);
        let m3 = MatComp::new(1000, 2, 2, v3);
        basic_algebra_checks(&m1, &m2, &m3);
    }

    /// Addition, subtraction and scaling of retarded components.
    #[test]
    fn ret_basic_algebra() {
        let (v1, v2, v3) = (
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 0.0),
            Complex::new(3.0, 0.0),
        );
        let m1 = RetComp::new(200, 2, 2, v1);
        let m2 = RetComp::new(200, 2, 2, v2);
        let m3 = RetComp::new(200, 2, 2, v3);
        basic_algebra_checks(&m1, &m2, &m3);
    }

    /// Addition, subtraction and scaling of mixed components.
    #[test]
    fn lmix_basic_algebra() {
        let (v1, v2, v3) = (
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 0.0),
            Complex::new(3.0, 0.0),
        );
        let m1 = LmixComp::new(200, 1000, 2, 2, v1);
        let m2 = LmixComp::new(200, 1000, 2, 2, v2);
        let m3 = LmixComp::new(200, 1000, 2, 2, v3);
        basic_algebra_checks(&m1, &m2, &m3);
    }

    /// Addition, subtraction and scaling of lesser components.
    #[test]
    fn less_basic_algebra() {
        let (v1, v2, v3) = (
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 0.0),
            Complex::new(3.0, 0.0),
        );
        let m1 = LessComp::new(200, 2, 2, v1);
        let m2 = LessComp::new(200, 2, 2, v2);
        let m3 = LessComp::new(200, 2, 2, v3);
        basic_algebra_checks(&m1, &m2, &m3);
    }

    /// Addition, subtraction and scaling of single-time-step objects.
    #[test]
    fn green_timestep_basic_algebra() {
        // whole GreenTimeStep algebra (covers the single-time-step components)
        let c = Contour::new(100, 1000, 2, 2, 5.0, 4.0);
        let (v1, v2, v3) = (
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 0.0),
            Complex::new(3.0, 0.0),
        );
        let m1 = GreenTimeStep::new(&c, 100, Sign::Fermi, v1);
        let m2 = GreenTimeStep::new(&c, 100, Sign::Fermi, v2);
        let m3 = GreenTimeStep::new(&c, 100, Sign::Fermi, v3);
        basic_algebra_checks(&m1, &m2, &m3);
    }

    /// Addition, subtraction and scaling of full Green's functions.
    #[test]
    fn green_whole_basic_algebra() {
        let c = Contour::new(200, 1000, 2, 2, 5.0, 4.0);
        let (v1, v2, v3) = (
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 0.0),
            Complex::new(3.0, 0.0),
        );
        let m1 = ContourGreen::new(&c, Sign::Fermi, v1);
        let m2 = ContourGreen::new(&c, Sign::Fermi, v2);
        let m3 = ContourGreen::new(&c, Sign::Fermi, v3);
        basic_algebra_checks(&m1, &m2, &m3);
    }

    /// The owned algebra returns new objects and leaves the operands untouched.
    #[test]
    fn green_add_sub_scale() {
        let c = Contour::new(2, 2, 1, 1, 1.0, 1.0);
        let mut a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        a.set_mat(0, 0, 0, Complex::new(1.0, 0.0));
        let mut b = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        b.set_mat(0, 0, 0, Complex::new(0.0, 1.0));
        let s = add(&a, &b);
        assert_eq!(s.get_mat(0, 0, 0), Complex::new(1.0, 1.0));
        let d = sub(&a, &b);
        assert_eq!(d.get_mat(0, 0, 0), Complex::new(1.0, -1.0));
        let m = smul_c(&a, Complex::new(0.0, 2.0));
        assert_eq!(m.get_mat(0, 0, 0), Complex::new(0.0, 2.0));
        let m2 = smul_f64(&a, 3.0);
        assert_eq!(m2.get_mat(0, 0, 0), Complex::new(3.0, 0.0));
        // originals untouched
        assert_eq!(a.get_mat(0, 0, 0), Complex::new(1.0, 0.0));
        assert_eq!(b.get_mat(0, 0, 0), Complex::new(0.0, 1.0));
    }

    /// The owned algebra on a fully populated object, checked against the
    /// in-place operations, with the operands untouched.
    #[test]
    fn full_component_non_in_place_algebra() {
        let c = Contour::new(3, 4, 2, 2, 1.0, 2.0);
        let mut a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut b = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        fill_algebra_green(&mut a, 0.0);
        fill_algebra_green(&mut b, 500.0);
        // specific non-hermitian overrides
        let ar = [
            Complex::new(1.0, 2.0),
            Complex::new(-3.0, 1.0),
            Complex::new(4.0, -2.0),
            Complex::new(0.5, 3.0),
        ];
        let br = [
            Complex::new(-2.0, 1.0),
            Complex::new(5.0, -4.0),
            Complex::new(1.5, 2.0),
            Complex::new(3.0, -1.0),
        ];
        let al = [
            Complex::new(2.0, -3.0),
            Complex::new(1.0, 4.0),
            Complex::new(-5.0, 2.0),
            Complex::new(0.25, 1.0),
        ];
        let bl = [
            Complex::new(1.0, 1.0),
            Complex::new(-2.0, 0.5),
            Complex::new(3.0, -4.0),
            Complex::new(-1.0, 2.0),
        ];
        a.ret_raw_block_mut(2, 0).copy_from_slice(&ar);
        b.ret_raw_block_mut(2, 0).copy_from_slice(&br);
        a.less_raw_block_mut(0, 2).copy_from_slice(&al);
        b.less_raw_block_mut(0, 2).copy_from_slice(&bl);
        // ret(2, 0) is not Hermitian: the fallback check below is not vacuous
        let arm = DenseMat::from_vec(2, 2, ar.to_vec());
        assert_ne!(arm, arm.adjoint());

        let a_original = a.clone();
        let b_original = b.clone();
        let alpha = Complex::new(0.75, -0.5);
        let real_weight = 0.25;

        let sum_result = add(&a, &b);
        let difference_result = sub(&a, &b);
        let complex_result = smul_c(&a, alpha);
        let real_result = smul_f64(&a, real_weight);

        // references built through the in-place ops (incr_by/smul_c)
        let mut sum_reference = a.clone();
        for tstp in -1..=c.nt {
            let t_row = if tstp == MATSUBARA { 0 } else { tstp };
            sum_reference.incr_by_step(tstp, &timestep_at(&b, t_row), Complex::ONE);
        }
        // the difference against an element-wise reference: the in-place
        // route (scale `b` by -1, then add `a`) shares its kernels with `sub`
        let mut difference_reference = b.clone();
        for q in 0..=c.ntau {
            for (x, (p, r)) in difference_reference
                .mat_raw_block_mut(q)
                .iter_mut()
                .zip(a.mat_raw_block(q).iter().zip(b.mat_raw_block(q)))
            {
                *x = *p - *r;
            }
        }
        for i in 0..=c.nt {
            for j in 0..=i {
                for (x, (p, r)) in difference_reference
                    .ret_raw_block_mut(i, j)
                    .iter_mut()
                    .zip(a.ret_raw_block(i, j).iter().zip(b.ret_raw_block(i, j)))
                {
                    *x = *p - *r;
                }
                for (x, (p, r)) in difference_reference
                    .less_raw_block_mut(j, i)
                    .iter_mut()
                    .zip(a.less_raw_block(j, i).iter().zip(b.less_raw_block(j, i)))
                {
                    *x = *p - *r;
                }
            }
            for q in 0..=c.ntau {
                for (x, (p, r)) in difference_reference
                    .lmix_raw_block_mut(i, q)
                    .iter_mut()
                    .zip(a.lmix_raw_block(i, q).iter().zip(b.lmix_raw_block(i, q)))
                {
                    *x = *p - *r;
                }
            }
        }
        let mut complex_reference = a.clone();
        let mut real_reference = a.clone();
        for tstp in -1..=c.nt {
            complex_reference.smul_at(tstp, alpha);
            real_reference.smul_at(tstp, Complex::new(real_weight, 0.0));
        }

        let ntau = c.ntau;
        let nt = c.nt;
        for q in 0..=ntau {
            assert_eq!(
                sum_result.mat_raw_block(q)[0],
                a.mat_raw_block(q)[0] + b.mat_raw_block(q)[0]
            );
            assert_eq!(
                difference_result.mat_raw_block(q)[3],
                a.mat_raw_block(q)[3] - b.mat_raw_block(q)[3]
            );
            assert_eq!(
                complex_result.mat_raw_block(q)[1],
                alpha * a.mat_raw_block(q)[1]
            );
            assert_eq!(
                real_result.mat_raw_block(q)[2],
                Complex::new(real_weight, 0.0) * a.mat_raw_block(q)[2]
            );
        }
        for i in 0..=nt {
            for j in 0..=i {
                assert_eq!(
                    sum_result.ret_raw_block(i, j)[0],
                    a.ret_raw_block(i, j)[0] + b.ret_raw_block(i, j)[0]
                );
                assert_eq!(
                    difference_result.less_raw_block(j, i)[3],
                    a.less_raw_block(j, i)[3] - b.less_raw_block(j, i)[3]
                );
                assert_eq!(
                    complex_result.ret_raw_block(i, j)[1],
                    alpha * a.ret_raw_block(i, j)[1]
                );
                assert_eq!(
                    real_result.less_raw_block(j, i)[2],
                    Complex::new(real_weight, 0.0) * a.less_raw_block(j, i)[2]
                );
            }
            for q in 0..=ntau {
                assert_eq!(
                    sum_result.lmix_raw_block(i, q)[0],
                    a.lmix_raw_block(i, q)[0] + b.lmix_raw_block(i, q)[0]
                );
            }
        }

        // results agree with the in-place references component by component
        for (result, reference) in [
            (&sum_result, &sum_reference),
            (&difference_result, &difference_reference),
            (&complex_result, &complex_reference),
            (&real_result, &real_reference),
        ] {
            for q in 0..=ntau {
                assert_eq!(result.mat_raw_block(q), reference.mat_raw_block(q));
            }
            for i in 0..=nt {
                for j in 0..=i {
                    assert_eq!(result.ret_raw_block(i, j), reference.ret_raw_block(i, j));
                    assert_eq!(result.less_raw_block(j, i), reference.less_raw_block(j, i));
                }
                // hermiticity fallback of the results is preserved
                for j in 0..i {
                    let mut want = result.ret_block(i, j).adjoint();
                    want.scale(-1.0);
                    let mirror = result.ret_block(j, i);
                    assert_eq!(mirror, want);
                    let mut wantl = result.less_block(j, i).adjoint();
                    wantl.scale(-1.0);
                    let ml = result.less_block(i, j);
                    assert_eq!(ml, wantl);
                }
                for q in 0..=ntau {
                    assert_eq!(result.lmix_raw_block(i, q), reference.lmix_raw_block(i, q));
                }
            }
        }
        // non-in-place scalar multiplication of a component against the
        // element-wise product
        let m1 = smul_c(&a.mat, alpha);
        for q in 0..=ntau as usize {
            for (x, y) in m1.block(q).iter().zip(a.mat.block(q)) {
                assert_eq!(*x, alpha * *y);
            }
        }
        // originals untouched
        assert!(a.equal(&a_original));
        assert!(b.equal(&b_original));
    }
}
