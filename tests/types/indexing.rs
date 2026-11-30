// Project : KadanoffBaym
// File    : tests/types/indexing.rs
// Purpose : index translation, construction, and element access of the
//           contour containers
//

use kadanoffbaym::storage::timestep_at;

use super::tutil::negative_adjoint;

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::{Contour, ContourGreen, MatComp, Sign};

// ------------------------------------------------------------------
// constants
// ------------------------------------------------------------------

const V1: Complex = Complex::new(0.2, -0.1);

const V2: Complex = Complex::new(1.0, 0.3);

const V3: Complex = Complex::new(0.3, 1.0);

// ------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------

fn block_equals(blk: &[Complex], want: &[Complex]) -> bool {
    blk.len() == want.len() && blk.iter().zip(want).all(|(a, b)| a == b)
}

/// `indexing_diagonal_block(seed)`.
fn diagonal_block(seed: f64, ndim: usize) -> Vec<Complex> {
    let v = seed;
    let full = [
        Complex::new(0.0, v),
        Complex::new(1.0, v + 1.0),
        Complex::new(-1.0, v + 1.0),
        Complex::new(0.0, -(v + 2.0)),
    ];
    if ndim == 1 {
        vec![full[0]]
    } else {
        full.to_vec()
    }
}

/// `fill_indexing_green!` with 0-based seeds (reference seed 10+q for
/// mat(q) becomes 11+n, etc.).
fn fill_indexing_green(g: &mut ContourGreen) {
    let ndim = g.size1.min(g.size2);
    for n in 0..=(g.ntau as i64) {
        let blk = index_block(11.0 + n as f64, ndim);
        g.mat_raw_block_mut(n).copy_from_slice(&blk);
    }
    for i in 0..=(g.nt as i64) {
        for j in 0..=i {
            let blk = if i == j {
                diagonal_block(101.0 + i as f64, ndim)
            } else {
                index_block(111.0 + 10.0 * i as f64 + j as f64, ndim)
            };
            g.ret_raw_block_mut(i, j).copy_from_slice(&blk);
        }
        for m in 0..=(g.ntau as i64) {
            let blk = index_block(211.0 + 10.0 * i as f64 + m as f64, ndim);
            g.lmix_raw_block_mut(i, m).copy_from_slice(&blk);
        }
        for j in i..=(g.nt as i64) {
            let blk = if i == j {
                diagonal_block(301.0 + i as f64, ndim)
            } else {
                index_block(311.0 + 10.0 * i as f64 + j as f64, ndim)
            };
            g.less_raw_block_mut(i, j).copy_from_slice(&blk);
        }
    }
}

fn filled_block(v: Complex, n: usize) -> Vec<Complex> {
    vec![v; n]
}

/// `indexing_block(seed)` (2x2, row-major; ndim = 1 takes the first
/// element like the reference's `[1:ndim,1:ndim]` slice).
fn index_block(seed: f64, ndim: usize) -> Vec<Complex> {
    let v = seed;
    let full = [
        Complex::new(v, v + 1.0),
        Complex::new(-0.5 * v, v + 2.0),
        Complex::new(v / 3.0, -(v + 3.0)),
        Complex::new(v + 4.0, -(v + 5.0)),
    ];
    if ndim == 1 {
        vec![full[0]]
    } else {
        full.to_vec()
    }
}

fn matrix_equals(m: &DenseMat, want: &[Complex]) -> bool {
    let (r, c) = (m.nrows(), m.ncols());
    r * c == want.len() && (0..want.len()).all(|k| m.get(k / c, k % c) == want[k])
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[test]
fn gmat_getindex_setindex() {
    // reference ntau = 1001 -> ntau = 1000 intervals, 1001 blocks
    let mut m = MatComp::new(1000, 2, 2, V1);
    for k in 0..m.nblocks() {
        assert!(block_equals(m.block(k), &filled_block(V1, 4)));
    }
    for k in [0usize, 1, 1000] {
        m.block_mut(k).copy_from_slice(&filled_block(V2, 4));
    }
    for k in [0usize, 1, 1000] {
        assert!(block_equals(m.block(k), &filled_block(V2, 4)));
    }
    for k in [0usize, 1, 1000] {
        m.block_mut(k).copy_from_slice(&filled_block(V3, 4));
    }
    assert!(block_equals(m.block(1000), &filled_block(V3, 4)));
}

#[test]
fn full_scalar_and_matrix_get_contracts() {
    for ndim in [1usize, 2] {
        let c = Contour::new(3, 4, ndim as i64, ndim as i64, 1.0, 2.0);
        let mut g = ContourGreen::new(&c, Sign::Bose, Complex::ZERO);
        fill_indexing_green(&mut g);
        let ntau = 4i64; // max tau index

        for q in 0..=ntau {
            assert!(
                block_equals(g.mat_raw_block(q), &index_block(11.0 + q as f64, ndim)),
                "q = {q}"
            );
            // matm[q] == mat[ntau - q + 1] with sign = BOSE = +1
            assert_eq!(
                g.get_matminus(q, 0, 0),
                g.get_mat(ntau - q, 0, 0) * Complex::new(1.0, 0.0)
            );
        }
        for i in 0..=3i64 {
            for j in 0..=3i64 {
                let expected_ret = if i >= j {
                    if i == j {
                        diagonal_block(101.0 + i as f64, ndim)
                    } else {
                        index_block(111.0 + 10.0 * i as f64 + j as f64, ndim)
                    }
                } else {
                    negative_adjoint(&index_block(111.0 + 10.0 * j as f64 + i as f64, ndim), ndim)
                };
                let expected_less = if i <= j {
                    if i == j {
                        diagonal_block(301.0 + i as f64, ndim)
                    } else {
                        index_block(311.0 + 10.0 * i as f64 + j as f64, ndim)
                    }
                } else {
                    negative_adjoint(&index_block(311.0 + 10.0 * j as f64 + i as f64, ndim), ndim)
                };
                assert!(
                    matrix_equals(&g.ret_block(i, j), &expected_ret),
                    "ret({i},{j})"
                );
                assert!(
                    matrix_equals(&g.less_block(i, j), &expected_less),
                    "less({i},{j})"
                );
                // adv and gtr identities
                let adv = g.adv_block(i, j);
                let rji = g.ret_block(j, i);
                for a in 0..ndim {
                    for b in 0..ndim {
                        assert_eq!(adv.get(a, b), rji.get(b, a).conj());
                    }
                }
                let gtr = g.gtr_block(i, j);
                for a in 0..ndim {
                    for b in 0..ndim {
                        assert_eq!(
                            gtr.get(a, b),
                            expected_ret[a * ndim + b] + expected_less[a * ndim + b]
                        );
                    }
                }
            }
            for q in 0..=ntau {
                assert!(
                    block_equals(
                        g.lmix_raw_block(i, q),
                        &index_block(211.0 + 10.0 * i as f64 + q as f64, ndim)
                    ),
                    "lmix({i},{q})"
                );
                // rmix[q,i] == -lmix[i, ntau - q + 1]' (sign = BOSE)
                let rm = g.rmix_block(q, i);
                let src = g.lmix_block(i, ntau - q).adjoint();
                for a in 0..ndim {
                    for b in 0..ndim {
                        assert_eq!(rm.get(a, b), -(src.get(a, b)), "rmix({q},{i})");
                    }
                }
            }
        }
    }
}

#[test]
fn nonhermitian_timestep_and_view_contracts() {
    for ndim in [1usize, 2] {
        let c = Contour::new(3, 4, ndim as i64, ndim as i64, 1.0, 2.0);
        let mut g = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        fill_indexing_green(&mut g);
        let tstp = 3i64;
        let slice = timestep_at(&g, tstp);
        for i in 1..=tstp {
            assert!(block_equals(
                slice.ret_raw_block(tstp, i),
                g.ret_raw_block(tstp, i)
            ));
            assert!(block_equals(
                slice.less_raw_block(i, tstp),
                g.less_raw_block(i, tstp)
            ));
            // gtr within the slice and its antisymmetry
            let gtr = slice.gtr_block(i, tstp);
            let gtr_t = slice.gtr_block(tstp, i);
            for a in 0..ndim {
                for b in 0..ndim {
                    assert_eq!(gtr.get(a, b), -gtr_t.get(b, a).conj());
                }
            }
        }
        for q in 0..=(g.ntau as i64) {
            assert!(block_equals(
                slice.lmix_raw_block(tstp, q),
                g.lmix_raw_block(tstp, q)
            ));
            // slice.rmix[q] == G.rmix[q, tstp]
            let rm = slice.rmix_block(q, tstp);
            let want = g.rmix_block(q, tstp);
            for a in 0..ndim {
                for b in 0..ndim {
                    assert_eq!(rm.get(a, b), want.get(a, b), "q = {q}");
                }
            }
        }
    }
}

#[test]
fn member_set_get_and_matminus_contracts() {
    // rectangular 2x3 object; copy-in semantics
    let c = Contour::new(3, 4, 2, 3, 1.0, 2.0);
    let mut g = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
    let block = vec![
        Complex::new(1.0, 2.0),
        Complex::new(3.0, -1.0),
        Complex::new(5.0, 4.0),
        Complex::new(-2.0, 3.0),
        Complex::new(7.0, 1.0),
        Complex::new(-4.0, -2.0),
    ];
    let expected = block.clone();
    g.mat_raw_block_mut(0).copy_from_slice(&block);
    g.ret_raw_block_mut(3, 0).copy_from_slice(&block);
    g.lmix_raw_block_mut(1, 4).copy_from_slice(&block);
    g.less_raw_block_mut(0, 3).copy_from_slice(&block);
    // mutating the source afterwards does not change the green (copies)
    let mut source = block.clone();
    source[0] = Complex::new(99.0, 99.0);
    assert!(block_equals(g.mat_raw_block(0), &expected));
    assert!(block_equals(g.ret_raw_block(3, 0), &expected));
    assert!(block_equals(g.lmix_raw_block(1, 4), &expected));
    assert!(block_equals(g.less_raw_block(0, 3), &expected));
    // scalar fills
    g.mat_raw_block_mut(4)
        .copy_from_slice(&filled_block(Complex::new(0.0, 2.0), 6));
    g.ret_raw_block_mut(3, 3)
        .copy_from_slice(&filled_block(Complex::new(0.0, 3.0), 6));
    g.lmix_raw_block_mut(3, 0)
        .copy_from_slice(&filled_block(Complex::new(0.0, 4.0), 6));
    g.less_raw_block_mut(3, 3)
        .copy_from_slice(&filled_block(Complex::new(0.0, 5.0), 6));
    assert!(block_equals(
        g.mat_raw_block(4),
        &filled_block(Complex::new(0.0, 2.0), 6)
    ));
    assert!(block_equals(
        g.ret_raw_block(3, 3),
        &filled_block(Complex::new(0.0, 3.0), 6)
    ));
    assert!(block_equals(
        g.lmix_raw_block(3, 0),
        &filled_block(Complex::new(0.0, 4.0), 6)
    ));
    assert!(block_equals(
        g.less_raw_block(3, 3),
        &filled_block(Complex::new(0.0, 5.0), 6)
    ));

    // matminus for both signs
    for sign in [Sign::Fermi, Sign::Bose] {
        let c = Contour::new(3, 4, 2, 2, 1.0, 2.0);
        let mut g = ContourGreen::new(&c, sign, Complex::ZERO);
        fill_indexing_green(&mut g);
        let xi = Complex::new(sign.as_i64() as f64, 0.0);
        for q in 0..=(g.ntau as i64) {
            assert_eq!(
                g.get_matminus(q, 0, 0),
                g.get_mat(g.ntau as i64 - q, 0, 0) * xi,
                "q = {q}"
            );
        }
    }
}
