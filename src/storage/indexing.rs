//
// Project : SuDi (苏堤)
// File    : src/storage/indexing.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : element access, derived values and raw block access of the
//           contour and time-step objects
//

//!
//! STORAGE RELATIONS (0-based time steps; `sign` is -1 for fermions and +1 for
//! bosons):
//!
//!   ret(t,t')   : stored for `tstp >= j`, else `-(ret[t',t])^dagger`
//!   less(t,t')  : stored for `i <= tstp`, else `-(less[t',t])^dagger`
//!   matminus(n) : `mat[ntau - n] * sign` (KMS condition)
//!   rmix(n,t)   : `lmix[t, ntau - n]^dagger * (-sign)`
//!   gtr(t,t')   : `less(t,t') + ret(t,t')`
//!   adv(t,t')   : `ret(t',t)^dagger`
//!
//! The reconstruction outside the stored triangle takes the object as its own
//! hermitian-conjugate partner and needs square blocks.
//!

//!
//! *Remarks* : *Hermitian Conjugate Relation of the Retarded Component*
//!
//! In principle, when ``t < t'``, ``G^{R}(t,t') \equiv 0``. Here, we assume
//! that the modified retarded component also fulfills the following hermitian
//! conjugate relation:
//!
//! ```math
//! \begin{equation}
//! \tilde{G}^{R}(t,t') = - \tilde{G}^{R}(t',t)^{*}
//! \end{equation}
//! ```
//!
//! *Remarks* : *Hermitian Conjugate Relation of the Lesser Component*
//!
//! Here we apply the following hermitian conjugate relation:
//!
//! ```math
//! \begin{equation}
//! G^{<}(t,t') = -G^{<}(t',t)^{*}
//! \end{equation}
//! ```
//!
//! *Remarks* : *Kubo-Martin-Schwinger Boundary Condition*
//!
//! The following Kubo-Martin-Schwinger boundary condition is used:
//!
//! ```math
//! \begin{equation}
//! G(\tau) = \pm G(\tau + \beta)
//! \end{equation}
//! ```
//!
//! where `+` is for bosonic system, while `-` is for fermionic system.
//!

use crate::complex::Complex;
use crate::linalg::DenseMat;
use crate::types::{ContourGreen, GreenTimeStep, LessComp, LmixComp, MatComp, RetComp, Sign};

impl ContourGreen {
    // --- element access ---

    /// Element `(a, b)` of the Matsubara block at the imaginary time point `n`.
    pub fn get_mat(&self, n: i64, a: usize, b: usize) -> Complex {
        self.mat.get(self.mat.check_tau(n), a, b)
    }

    /// Set element `(a, b)` of the Matsubara block at the imaginary time point
    /// `n`.
    ///
    /// `v` is the new element value.
    pub fn set_mat(&mut self, n: i64, a: usize, b: usize, v: Complex) {
        let k = self.mat.check_tau(n);
        self.mat.set(k, a, b, v)
    }

    /// Element `(a, b)` of the retarded block `(tstp, j)`. Outside the stored
    /// triangle (`tstp < j`) the value is reconstructed through the hermitian
    /// relation, which needs square blocks.
    pub fn get_ret(&self, tstp: i64, j: i64, a: usize, b: usize) -> Complex {
        ret_get(&self.ret, tstp, j, a, b)
    }

    /// Set element `(a, b)` of the stored retarded block `(tstp, j)`; requires
    /// `tstp >= j`.
    ///
    /// `v` is the new element value.
    pub fn set_ret(&mut self, tstp: i64, j: i64, a: usize, b: usize, v: Complex) {
        let k = self.ret.idx(tstp, j);
        self.ret.set(k, a, b, v)
    }

    /// Element `(a, b)` of the left-mixing block `(tstp, n)`.
    pub fn get_lmix(&self, tstp: i64, n: i64, a: usize, b: usize) -> Complex {
        self.lmix.get(self.lmix.idx(tstp, n), a, b)
    }

    /// Set element `(a, b)` of the left-mixing block `(tstp, n)`.
    ///
    /// `v` is the new element value.
    pub fn set_lmix(&mut self, tstp: i64, n: i64, a: usize, b: usize, v: Complex) {
        let k = self.lmix.idx(tstp, n);
        self.lmix.set(k, a, b, v)
    }

    /// Element `(a, b)` of the lesser block `(i, tstp)`. Outside the stored
    /// triangle (`i > tstp`) the value is reconstructed through the hermitian
    /// relation, which needs square blocks.
    pub fn get_less(&self, i: i64, tstp: i64, a: usize, b: usize) -> Complex {
        less_get(&self.less, i, tstp, a, b)
    }

    /// Set element `(a, b)` of the stored lesser block `(i, tstp)`; requires
    /// `i <= tstp`.
    ///
    /// `v` is the new element value.
    pub fn set_less(&mut self, i: i64, tstp: i64, a: usize, b: usize, v: Complex) {
        let k = self.less.idx(i, tstp);
        self.less.set(k, a, b, v)
    }

    // --- derived values and blocks (read-only) ---

    /// Element `(a, b)` of the Matsubara block mirrored at `beta`,
    /// `mat[ntau - n] * sign` (KMS condition).
    pub fn get_matminus(&self, n: i64, a: usize, b: usize) -> Complex {
        matminus_get(&self.mat, n, a, b, self.sign)
    }

    /// The retarded block `(tstp, j)` as a dense matrix; outside the stored
    /// triangle the negated adjoint of the stored block (square blocks only).
    pub fn ret_block(&self, tstp: i64, j: i64) -> DenseMat {
        ret_block(&self.ret, tstp, j)
    }

    /// The left-mixing block `(tstp, n)` as a dense matrix.
    pub fn lmix_block(&self, tstp: i64, n: i64) -> DenseMat {
        lmix_block(&self.lmix, self.lmix.idx(tstp, n))
    }

    /// The lesser block `(i, tstp)` as a dense matrix; outside the stored
    /// triangle the negated adjoint of the stored block (square blocks only).
    pub fn less_block(&self, i: i64, tstp: i64) -> DenseMat {
        less_block(&self.less, i, tstp)
    }

    /// The advanced block `(tstp, j)`: the adjoint of the stored retarded block
    /// `(j, tstp)`.
    pub fn adv_block(&self, tstp: i64, j: i64) -> DenseMat {
        self.ret_block(j, tstp).adjoint()
    }

    /// The right-mixing block `(n, tstp)`: the adjoint of the left-mixing block
    /// `(tstp, ntau - n)` times `-sign`.
    pub fn rmix_block(&self, n: i64, tstp: i64) -> DenseMat {
        let k = self.lmix.idx(tstp, self.lmix.ntau as i64 - n);
        rmix_block(&self.lmix, k, self.sign)
    }

    /// The greater block `(tstp, j)`, the sum of the lesser and the retarded
    /// block; non-square blocks are only allowed at equal times, `tstp == j`.
    pub fn gtr_block(&self, tstp: i64, j: i64) -> DenseMat {
        gtr_block(&self.less, &self.ret, tstp, j)
    }

    // --- raw block access (ops layer) ---

    /// Raw slice of the Matsubara block at the imaginary time point `n`.
    pub fn mat_raw_block(&self, n: i64) -> &[Complex] {
        self.mat.block(self.mat.check_tau(n))
    }

    /// Mutable raw slice of the Matsubara block at the imaginary time point
    /// `n`.
    pub fn mat_raw_block_mut(&mut self, n: i64) -> &mut [Complex] {
        let k = self.mat.check_tau(n);
        self.mat.block_mut(k)
    }

    /// Raw slice of the stored retarded block `(tstp, j)`; requires
    /// `tstp >= j`.
    pub fn ret_raw_block(&self, tstp: i64, j: i64) -> &[Complex] {
        self.ret.block(self.ret.idx(tstp, j))
    }

    /// Mutable raw slice of the stored retarded block `(tstp, j)`; requires
    /// `tstp >= j`.
    pub fn ret_raw_block_mut(&mut self, tstp: i64, j: i64) -> &mut [Complex] {
        let k = self.ret.idx(tstp, j);
        self.ret.block_mut(k)
    }

    /// Raw slice of the left-mixing block `(tstp, n)`.
    pub fn lmix_raw_block(&self, tstp: i64, n: i64) -> &[Complex] {
        self.lmix.block(self.lmix.idx(tstp, n))
    }

    /// Mutable raw slice of the left-mixing block `(tstp, n)`.
    pub fn lmix_raw_block_mut(&mut self, tstp: i64, n: i64) -> &mut [Complex] {
        let k = self.lmix.idx(tstp, n);
        self.lmix.block_mut(k)
    }

    /// Raw slice of the stored lesser block `(i, tstp)`; requires `i <= tstp`.
    pub fn less_raw_block(&self, i: i64, tstp: i64) -> &[Complex] {
        self.less.block(self.less.idx(i, tstp))
    }

    /// Mutable raw slice of the stored lesser block `(i, tstp)`; requires
    /// `i <= tstp`.
    pub fn less_raw_block_mut(&mut self, i: i64, tstp: i64) -> &mut [Complex] {
        let k = self.less.idx(i, tstp);
        self.less.block_mut(k)
    }
}

impl GreenTimeStep {
    // --- element access ---

    /// Element `(a, b)` of the Matsubara block at the imaginary time point `n`.
    pub fn get_mat(&self, n: i64, a: usize, b: usize) -> Complex {
        self.mat.get(self.mat.check_tau(n), a, b)
    }

    /// Set element `(a, b)` of the Matsubara block at the imaginary time point
    /// `n`.
    ///
    /// `v` is the new element value.
    pub fn set_mat(&mut self, n: i64, a: usize, b: usize, v: Complex) {
        let k = self.mat.check_tau(n);
        self.mat.set(k, a, b, v)
    }

    /// Element `(a, b)` of the retarded block `(tstp, j)`. Outside the stored
    /// triangle (`tstp < j`) the value is reconstructed through the hermitian
    /// relation, which needs square blocks.
    pub fn get_ret(&self, tstp: i64, j: i64, a: usize, b: usize) -> Complex {
        ret_get(&self.ret, tstp, j, a, b)
    }

    /// Set element `(a, b)` of the stored retarded block `(tstp, j)`; requires
    /// `tstp >= j`.
    ///
    /// `v` is the new element value.
    pub fn set_ret(&mut self, tstp: i64, j: i64, a: usize, b: usize, v: Complex) {
        let k = self.ret.idx(tstp, j);
        self.ret.set(k, a, b, v)
    }

    /// Element `(a, b)` of the left-mixing block `(tstp, n)` of the single row.
    /// `tstp` must be the time step of the object.
    pub fn get_lmix(&self, tstp: i64, n: i64, a: usize, b: usize) -> Complex {
        self.lmix.get(self.lmix_idx(tstp, n), a, b)
    }

    /// Set element `(a, b)` of the left-mixing block `(tstp, n)` of the single
    /// row. `tstp` must be the time step of the object.
    ///
    /// `v` is the new element value.
    pub fn set_lmix(&mut self, tstp: i64, n: i64, a: usize, b: usize, v: Complex) {
        let k = self.lmix_idx(tstp, n);
        self.lmix.set(k, a, b, v)
    }

    /// Element `(a, b)` of the lesser block `(i, tstp)`. Outside the stored
    /// triangle (`i > tstp`) the value is reconstructed through the hermitian
    /// relation, which needs square blocks.
    pub fn get_less(&self, i: i64, tstp: i64, a: usize, b: usize) -> Complex {
        less_get(&self.less, i, tstp, a, b)
    }

    /// Set element `(a, b)` of the stored lesser block `(i, tstp)`; requires
    /// `i <= tstp`.
    ///
    /// `v` is the new element value.
    pub fn set_less(&mut self, i: i64, tstp: i64, a: usize, b: usize, v: Complex) {
        let k = self.less.idx(i, tstp);
        self.less.set(k, a, b, v)
    }

    // --- derived values and blocks (read-only) ---

    /// Element `(a, b)` of the Matsubara block mirrored at `beta`,
    /// `mat[ntau - n] * sign` (KMS condition).
    pub fn get_matminus(&self, n: i64, a: usize, b: usize) -> Complex {
        matminus_get(&self.mat, n, a, b, self.sign)
    }

    /// The retarded block `(tstp, j)` as a dense matrix; outside the stored
    /// triangle the negated adjoint of the stored block (square blocks only).
    pub fn ret_block(&self, tstp: i64, j: i64) -> DenseMat {
        ret_block(&self.ret, tstp, j)
    }

    /// The left-mixing block `(tstp, n)` of the single row as a dense matrix.
    /// `tstp` must be the time step of the object.
    pub fn lmix_block(&self, tstp: i64, n: i64) -> DenseMat {
        lmix_block(&self.lmix, self.lmix_idx(tstp, n))
    }

    /// The lesser block `(i, tstp)` as a dense matrix; outside the stored
    /// triangle the negated adjoint of the stored block (square blocks only).
    pub fn less_block(&self, i: i64, tstp: i64) -> DenseMat {
        less_block(&self.less, i, tstp)
    }

    /// The advanced block `(tstp, j)`: the adjoint of the stored retarded block
    /// `(j, tstp)`.
    pub fn adv_block(&self, tstp: i64, j: i64) -> DenseMat {
        self.ret_block(j, tstp).adjoint()
    }

    /// The right-mixing block `(n, tstp)`: the adjoint of the left-mixing block
    /// `(tstp, ntau - n)` times `-sign`.
    pub fn rmix_block(&self, n: i64, tstp: i64) -> DenseMat {
        let k = self.lmix_idx(tstp, self.lmix.ntau as i64 - n);
        rmix_block(&self.lmix, k, self.sign)
    }

    /// The greater block `(tstp, j)`, the sum of the lesser and the retarded
    /// block; non-square blocks are only allowed at equal times, `tstp == j`.
    pub fn gtr_block(&self, tstp: i64, j: i64) -> DenseMat {
        gtr_block(&self.less, &self.ret, tstp, j)
    }

    // --- raw block access (ops layer) ---

    /// Raw slice of the Matsubara block at the imaginary time point `n`.
    pub fn mat_raw_block(&self, n: i64) -> &[Complex] {
        self.mat.block(self.mat.check_tau(n))
    }

    /// Mutable raw slice of the Matsubara block at the imaginary time point
    /// `n`.
    pub fn mat_raw_block_mut(&mut self, n: i64) -> &mut [Complex] {
        let k = self.mat.check_tau(n);
        self.mat.block_mut(k)
    }

    /// Raw slice of the stored retarded block `(tstp, j)`; requires
    /// `tstp >= j`.
    pub fn ret_raw_block(&self, tstp: i64, j: i64) -> &[Complex] {
        self.ret.block(self.ret.idx(tstp, j))
    }

    /// Mutable raw slice of the stored retarded block `(tstp, j)`; requires
    /// `tstp >= j`.
    pub fn ret_raw_block_mut(&mut self, tstp: i64, j: i64) -> &mut [Complex] {
        let k = self.ret.idx(tstp, j);
        self.ret.block_mut(k)
    }

    /// Raw slice of the left-mixing block `(tstp, n)` of the single row. `tstp`
    /// must be the time step of the object.
    pub fn lmix_raw_block(&self, tstp: i64, n: i64) -> &[Complex] {
        self.lmix.block(self.lmix_idx(tstp, n))
    }

    /// Mutable raw slice of the left-mixing block `(tstp, n)` of the single
    /// row. `tstp` must be the time step of the object.
    pub fn lmix_raw_block_mut(&mut self, tstp: i64, n: i64) -> &mut [Complex] {
        let k = self.lmix_idx(tstp, n);
        self.lmix.block_mut(k)
    }

    /// Raw slice of the stored lesser block `(i, tstp)`; requires `i <= tstp`.
    pub fn less_raw_block(&self, i: i64, tstp: i64) -> &[Complex] {
        self.less.block(self.less.idx(i, tstp))
    }

    /// Mutable raw slice of the stored lesser block `(i, tstp)`; requires
    /// `i <= tstp`.
    pub fn less_raw_block_mut(&mut self, i: i64, tstp: i64) -> &mut [Complex] {
        let k = self.less.idx(i, tstp);
        self.less.block_mut(k)
    }

    // --- private helpers ---

    /// Flat index of the left-mixing block `(tstp, n)` of the single row.
    /// `tstp` must be the time step of the object.
    fn lmix_idx(&self, tstp: i64, n: i64) -> usize {
        assert!(
            tstp == self.tstp as i64,
            "timestep lmix row is tstp = {}",
            self.tstp
        );
        self.lmix.idx(0, n)
    }
}

// --- shared implementations on the components ---

// Both containers forward to them.

/// `ret(tstp, j)` with `tstp < j` is reconstructed through
/// `ret[t,t'] = -(ret[t',t])^dagger`, which takes the object as its own
/// hermitian conjugate partner: only square blocks can do that.
fn check_ret_outer(r: &RetComp, tstp: i64, j: i64) {
    assert!(
        r.size1 == r.size2,
        "ret({tstp}, {j}) is outside the stored triangle: non-square {}x{} blocks \
         are only stored for tstp >= j, and the value lives in the hermitian \
         conjugate partner object",
        r.size1,
        r.size2
    );
}

/// `less(i, tstp)` with `i > tstp` needs square blocks for the same reason as
/// the retarded component outside its stored triangle.
fn check_less_outer(l: &LessComp, i: i64, tstp: i64) {
    assert!(
        l.size1 == l.size2,
        "less({i}, {tstp}) is outside the stored triangle: non-square {}x{} blocks \
         are only stored for i <= tstp, and the value lives in the hermitian \
         conjugate partner object",
        l.size1,
        l.size2
    );
}

/// Element of the retarded component: `ret[t,t']` inside the stored
/// triangle, else `-(ret[t',t])^dagger` (square blocks only).
#[inline]
fn ret_get(r: &RetComp, tstp: i64, j: i64, a: usize, b: usize) -> Complex {
    if tstp >= j {
        r.get(r.idx(tstp, j), a, b)
    } else {
        check_ret_outer(r, tstp, j);
        -(r.get(r.idx(j, tstp), b, a)).conj()
    }
}

/// Element of the lesser component: `less[t,t']` inside the stored
/// triangle, else `-(less[t',t])^dagger` (square blocks only).
#[inline]
fn less_get(l: &LessComp, i: i64, tstp: i64, a: usize, b: usize) -> Complex {
    if i <= tstp {
        l.get(l.idx(i, tstp), a, b)
    } else {
        check_less_outer(l, i, tstp);
        -(l.get(l.idx(tstp, i), b, a)).conj()
    }
}

/// `mat[ntau - n] * sign` (KMS condition).
#[inline]
fn matminus_get(m: &MatComp, n: i64, a: usize, b: usize, sign: Sign) -> Complex {
    let k = m.check_tau(n);
    m.get((m.ntau - k) as i64 as usize, a, b) * Complex::new(sign.as_i64() as f64, 0.0)
}

/// The `s1 x s2` block `src` reconstructed as `-(src)^dagger`: the
/// result has the shape `(s2, s1)`.
fn adjoint_block(src: &[Complex], s1: usize, s2: usize) -> DenseMat {
    let mut out = DenseMat::zeros_shape(s2, s1);
    for i in 0..s2 {
        for j in 0..s1 {
            out.set(i, j, -src[j * s2 + i].conj());
        }
    }
    out
}

/// Block of the retarded component: inside the stored triangle the
/// stored block, else `-(ret[t',t])^dagger` (square blocks only).
fn ret_block(r: &RetComp, tstp: i64, j: i64) -> DenseMat {
    let (s1, s2) = (r.size1, r.size2);
    if tstp >= j {
        let k = r.idx(tstp, j);
        DenseMat::from_slice(s1, s2, r.block(k))
    } else {
        check_ret_outer(r, tstp, j);
        let k = r.idx(j, tstp);
        adjoint_block(r.block(k), s1, s2)
    }
}

/// Block of the lesser component: inside the stored triangle the stored
/// block, else `-(less[t',t])^dagger` (square blocks only).
fn less_block(l: &LessComp, i: i64, tstp: i64) -> DenseMat {
    let (s1, s2) = (l.size1, l.size2);
    if i <= tstp {
        let k = l.idx(i, tstp);
        DenseMat::from_slice(s1, s2, l.block(k))
    } else {
        check_less_outer(l, i, tstp);
        let k = l.idx(tstp, i);
        adjoint_block(l.block(k), s1, s2)
    }
}

/// Block of the left-mixing component at the flat block index `k`.
fn lmix_block(l: &LmixComp, k: usize) -> DenseMat {
    DenseMat::from_slice(l.size1, l.size2, l.block(k))
}

/// `G^> = G^R + G^<`. Away from equal times one of the two blocks is
/// reconstructed as the adjoint of a stored one, which for non-square
/// blocks has the transposed shape.
fn gtr_block(l: &LessComp, r: &RetComp, tstp: i64, j: i64) -> DenseMat {
    assert!(
        l.size1 == l.size2 || tstp == j,
        "gtr_block: non-square {}x{} blocks only have the greater component at equal times (tstp == j)",
        l.size1,
        l.size2
    );
    let mut out = less_block(l, tstp, j);
    out.axpy(1.0, &ret_block(r, tstp, j));
    out
}

/// `lmix[tstp, ntau - n]^dagger * (-sign)` for the lmix block `k`.
fn rmix_block(l: &LmixComp, k: usize, sign: Sign) -> DenseMat {
    let (s1, s2) = (l.size1, l.size2);
    let src = l.block(k);
    // adjoint shape (s2, s1)
    let mut out = DenseMat::zeros_shape(s2, s1);
    let f = -(sign.as_i64() as f64);
    for i in 0..s2 {
        for j in 0..s1 {
            out.set(i, j, src[j * s2 + i].conj().scale(f));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::types::{Contour, Sign};

    /// A fermionic 2 x 2 contour object on a grid with `nt = ntau = 3`.
    fn empty_green() -> ContourGreen {
        let c = Contour::new(3, 3, 2, 2, 1.0, 1.0);
        ContourGreen::new(&c, Sign::Fermi, Complex::ZERO)
    }

    /// A retarded element outside the stored triangle is the negated conjugate
    /// of its partner.
    #[test]
    fn ret_hermiticity_fallback() {
        let mut g = empty_green();
        // stored: ret[2,1][0,0] = 1+2i
        g.set_ret(2, 1, 0, 0, Complex::new(1.0, 2.0));
        assert_eq!(g.get_ret(2, 1, 0, 0), Complex::new(1.0, 2.0));
        // fallback: ret[1,2] = -(ret[2,1])† element (0,0) = -conj(1+2i)
        assert_eq!(g.get_ret(1, 2, 0, 0), Complex::new(-1.0, 2.0));
    }

    /// A lesser element outside the stored triangle is the negated conjugate of
    /// its partner.
    #[test]
    fn less_hermiticity_fallback() {
        let mut g = empty_green();
        g.set_less(1, 2, 0, 1, Complex::new(0.5, -0.5));
        assert_eq!(g.get_less(1, 2, 0, 1), Complex::new(0.5, -0.5));
        // fallback: less[2,1] element (1,0) = -(less[1,2])†[1,0]
        //           = -conj(0.5-0.5i)
        assert_eq!(g.get_less(2, 1, 1, 0), Complex::new(-0.5, -0.5));
    }

    /// `matminus` carries the KMS sign, which differs for fermions and bosons;
    /// `rmix` is the adjoint left-mixing block times `-sign`.
    #[test]
    fn matsubara_minus_kms_and_rmix() {
        let mut g = empty_green();
        g.set_mat(1, 0, 0, Complex::new(3.0, 0.0));
        // ntau = 3: matminus(2) = mat[3 - 2] * (-1) = -mat[1]
        assert_eq!(g.get_matminus(2, 0, 0), Complex::new(-3.0, 0.0));
        // bosons flip the sign
        let mut gb = empty_green();
        gb.sign = Sign::Bose;
        gb.set_mat(1, 0, 0, Complex::new(3.0, 0.0));
        assert_eq!(gb.get_matminus(2, 0, 0), Complex::new(3.0, 0.0));
        // rmix(n=1, tstp=0) = lmix[0, ntau-1]† * (-sign) = conj(i)*(+1) = -i
        g.set_lmix(0, 2, 0, 0, Complex::new(0.0, 1.0));
        let r = g.rmix_block(1, 0);
        assert_eq!(r.get(0, 0), Complex::new(0.0, -1.0));
    }

    /// `gtr = less + ret` with the reconstructed retarded block, and
    /// `adv = ret^dagger`.
    #[test]
    fn gtr_and_adv_blocks() {
        let mut g = empty_green();
        // an off-diagonal complex element of the stored ret(2, 1)
        let r = Complex::new(0.25, -0.5);
        let l = Complex::new(0.75, 0.25);
        g.set_ret(2, 1, 0, 1, r);
        g.set_less(1, 2, 1, 0, l);
        // gtr(1,2) = less(1,2) + ret(1,2),
        // the fallback ret(1,2) = -[ret(2,1)]^dagger
        assert_eq!(g.gtr_block(1, 2).get(1, 0), l - r.conj());
        // adv(1,2) = [ret(2,1)]^dagger
        assert_eq!(g.adv_block(1, 2).get(1, 0), r.conj());
        assert_eq!(g.adv_block(1, 2).get(0, 1), Complex::ZERO);
    }

    /// `matminus` and `adv` of a single-time-step object.
    #[test]
    fn timestep_derived_views() {
        let c = Contour::new(100, 50, 2, 3, 5.0, 4.0);
        let mut f = GreenTimeStep::new(&c, 100, Sign::Fermi, Complex::ZERO);
        f.set_mat(3, 1, 2, Complex::new(0.5, 0.0));
        // matminus(n) = -mat(ntau - n) for fermions
        assert_eq!(f.get_matminus(50 - 3, 1, 2), Complex::new(-0.5, 0.0));
        f.set_ret(100, 7, 0, 2, Complex::new(1.0, 2.0));
        // adv(7, 100) = [ret(100, 7)]^dagger
        let adv = f.adv_block(7, 100);
        assert_eq!(adv.get(2, 0), Complex::new(1.0, -2.0));
    }
}
