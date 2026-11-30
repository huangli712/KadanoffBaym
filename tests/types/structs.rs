// Project : KadanoffBaym
// File    : tests/types/structs.rs
// Purpose : construction and equality of the container types
//

use kadanoffbaym::storage::timestep_at;

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::{Contour, ContourGreen, Sign};

/// "contiguous storage of F" (backing shapes, write-through,
/// derived-domain separation, auxiliary views, timestep copies).
#[test]
fn contiguous_storage_backing_and_aliasing() {
    // reference ntime = 11, ntau = 7 points -> Rust nt = 10, ntau = 6
    let (ntime, ntau) = (11usize, 7usize);
    let c = Contour::new(ntime as i64 - 1, ntau as i64 - 1, 2, 3, 1.0, 2.0);
    let mut g = ContourGreen::new(&c, Sign::Bose, Complex::ZERO);
    let ntri = ntime * (ntime + 1) / 2;

    // backing shapes
    assert_eq!(g.mat.nblocks(), ntau);
    assert_eq!(g.ret.nblocks(), ntri);
    assert_eq!(g.lmix.nblocks(), ntime * ntau);
    assert_eq!(g.less.nblocks(), ntri);

    // write-through on the independent domain
    // reference: G.ret[5,2] = x (1-based) -> ret(4, 1)
    let x = vec![
        Complex::new(1.0, 0.0),
        Complex::new(2.0, 0.0),
        Complex::new(3.0, 0.0),
        Complex::new(4.0, 0.0),
        Complex::new(5.0, 0.0),
        Complex::new(6.0, 0.0),
    ];
    g.ret_raw_block_mut(4, 1).copy_from_slice(&x);
    assert_eq!(g.get_ret(4, 1, 0, 0), Complex::new(1.0, 0.0));
    assert_eq!(g.get_ret(4, 1, 1, 2), Complex::new(6.0, 0.0));
    // reference: G.lmix[3,4][2,3] = 7im -> lmix(2, 3) element (1, 2)
    g.set_lmix(2, 3, 1, 2, Complex::new(0.0, 7.0));
    assert_eq!(g.get_lmix(2, 3, 1, 2), Complex::new(0.0, 7.0));
    // reference: G.less[2,5][1,2] = -im -> less(1, 4) element (0, 1)
    g.set_less(1, 4, 0, 1, Complex::new(0.0, -1.0));
    assert_eq!(g.get_less(1, 4, 0, 1), Complex::new(0.0, -1.0));
    // reference: G.mat[6][2,1] = 0.5 -> mat(5) element (1, 0)
    g.set_mat(5, 1, 0, Complex::new(0.5, 0.0));
    assert_eq!(g.get_mat(5, 1, 0), Complex::new(0.5, 0.0));

    // separate storage slots: writing one block leaves its neighbor
    g.ret_raw_block_mut(3, 3).fill(Complex::ZERO);
    g.ret_raw_block_mut(3, 2).fill(Complex::ONE);
    assert!(g.ret_raw_block(3, 3).iter().all(|z| *z == Complex::ZERO));
    assert!(g.ret_raw_block(3, 2).iter().all(|z| *z == Complex::ONE));

    // derived (reconstructed) domain: values are copies, never aliased
    let c2 = Contour::new(ntime as i64 - 1, ntau as i64 - 1, 2, 2, 1.0, 2.0);
    let mut h = ContourGreen::new(&c2, Sign::Fermi, Complex::ZERO);
    // reference H.ret[4,1] = [1 2; 3 4] -> ret(3, 0)
    let mut m = DenseMat::zeros(2);
    m.set(0, 0, Complex::new(1.0, 0.0));
    m.set(0, 1, Complex::new(2.0, 0.0));
    m.set(1, 0, Complex::new(3.0, 0.0));
    m.set(1, 1, Complex::new(4.0, 0.0));
    h.ret_raw_block_mut(3, 0).copy_from_slice(&[
        Complex::new(1.0, 0.0),
        Complex::new(2.0, 0.0),
        Complex::new(3.0, 0.0),
        Complex::new(4.0, 0.0),
    ]);
    let mut lm = DenseMat::zeros(2);
    lm.set(0, 0, Complex::new(5.0, 0.0));
    lm.set(0, 1, Complex::new(6.0, 0.0));
    lm.set(1, 0, Complex::new(7.0, 0.0));
    lm.set(1, 1, Complex::new(8.0, 0.0));
    h.less_raw_block_mut(0, 3).copy_from_slice(&[
        Complex::new(5.0, 0.0),
        Complex::new(6.0, 0.0),
        Complex::new(7.0, 0.0),
        Complex::new(8.0, 0.0),
    ]);
    // reconstructed: reference r = H.ret[1,4] == -H.ret[4,1]'
    let r = h.ret_block(0, 3);
    assert_eq!(r.get(0, 0), m.get(0, 0).conj() * Complex::new(-1.0, 0.0));
    assert_eq!(r.get(1, 0), -(m.get(0, 1)));
    // reference l = H.less[4,1] == -H.less[1,4]'
    let l = h.less_block(3, 0);
    assert_eq!(l.get(0, 0), -(lm.get(0, 0)));
    assert_eq!(l.get(0, 1), -(lm.get(1, 0)));
    // mutating the copies leaves the parent untouched
    let mut r2 = r.clone();
    r2.scale(0.0);
    let mut l2 = l.clone();
    l2.scale(0.0);
    assert_eq!(h.get_ret(3, 0, 0, 0), Complex::new(1.0, 0.0));
    assert_eq!(h.get_less(0, 3, 0, 0), Complex::new(5.0, 0.0));

    // auxiliary views reference the parent values
    // reference: H.adv[1,4] == H.ret[4,1]' -> adv(0, 3) == ret(3, 0)†
    assert_eq!(
        h.adv_block(0, 3).get(0, 0),
        h.ret_block(3, 0).get(0, 0).conj()
    );
    assert_eq!(
        h.adv_block(0, 3).get(0, 1),
        h.ret_block(3, 0).get(1, 0).conj()
    );
    // reference: H.gtr[4,1] == H.ret[4,1] + H.less[4,1] -> gtr(3, 0)
    let gtr = h.gtr_block(3, 0);
    let rb = h.ret_block(3, 0);
    let lb = h.less_block(3, 0);
    assert_eq!(gtr.get(0, 0), rb.get(0, 0) + lb.get(0, 0));
    assert_eq!(gtr.get(1, 1), rb.get(1, 1) + lb.get(1, 1));
    // reference: H.rmix[2,3] == H.lmix[3,ntau-1]' * (-FERMI)
    // reference ntau = 7 -> lmix(2, 5); -FERMI = +1
    h.set_lmix(2, 5, 0, 0, Complex::new(0.0, 1.0));
    h.set_lmix(2, 5, 1, 0, Complex::new(2.0, 0.0));
    let rm = h.rmix_block(1, 2);
    assert_eq!(rm.get(0, 0), Complex::new(0.0, -1.0)); // conj(i) * (+1)
    assert_eq!(rm.get(0, 1), Complex::new(2.0, 0.0)); // adjoint: conj(block(1, 0))
    // reference: H.matm[2] == H.mat[ntau-1] * FERMI -> matminus(1) = mat(5)*sign
    h.set_mat(5, 0, 0, Complex::new(0.0, 2.0));
    assert_eq!(
        h.get_matminus(1, 0, 0),
        Complex::new(0.0, 2.0) * Complex::new(-1.0, 0.0)
    );

    // timestep slices are independent copies
    let mut v = timestep_at(&h, 3);
    v.set_ret(3, 0, 0, 0, Complex::new(42.0, 0.0));
    assert_eq!(h.get_ret(3, 0, 0, 0), Complex::new(1.0, 0.0));

    // payload accounting
    let c41 = Contour::new(40, 20, 2, 2, 1.0, 2.0);
    let f41 = ContourGreen::new(&c41, Sign::Fermi, Complex::ZERO);
    // elements = 4 * (2*ntri + 41*21 + 21) = 4 * 2604; bytes = *16
    assert_eq!(f41.nwords() * 8, 166_656);
}
