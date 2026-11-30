// Project : KadanoffBaym
// File    : tests/util/fixtures.rs
// Purpose : the deterministic 2x2 test Hamiltonians and the helpers built
//           from them, and the embedding model of the dyson/vie2 tests
//

use kadanoffbaym::equilibrium::from_ham;

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::{Contour, ContourGreen, Sign, TimeFunction};

/// The reference 2 x 2 test Hamiltonian `A`.
pub fn test_hamiltonian_a() -> DenseMat {
    let mut m = DenseMat::zeros(2);
    m.set(0, 0, Complex::new(-1.0, 0.0));
    m.set(0, 1, Complex::new(0.0, 0.3));
    m.set(1, 0, Complex::new(0.0, -0.3));
    m.set(1, 1, Complex::new(0.5, 0.0));
    m
}

/// The reference 2 x 2 test Hamiltonian `B`.
pub fn test_hamiltonian_b() -> DenseMat {
    let mut m = DenseMat::zeros(2);
    m.set(0, 0, Complex::new(1.0, 0.0));
    m.set(0, 1, Complex::new(0.2, 0.1));
    m.set(1, 0, Complex::new(0.2, -0.1));
    m.set(1, 1, Complex::new(1.5, 0.0));
    m
}

/// The reference 2 x 2 interaction matrix `V`.
pub fn test_interaction() -> DenseMat {
    let mut m = DenseMat::zeros(2);
    m.set(0, 0, Complex::new(0.4, 0.0));
    m.set(0, 1, Complex::new(0.0, 0.1));
    m.set(1, 0, Complex::new(-0.2, 0.0));
    m.set(1, 1, Complex::new(0.3, 0.0));
    m
}

/// The pseudo-particle test Hamiltonian: the 2 x 2 form for `d = 2`, and
/// the 1 x 1 matrix holding its (0, 0) element for every other `d`.
pub fn pseudo_hamiltonian(d: usize) -> DenseMat {
    if d == 2 {
        DenseMat::from_vec(
            2,
            2,
            vec![
                Complex::new(0.3, 0.0),
                Complex::new(0.2, -0.1),
                Complex::new(0.2, 0.1),
                Complex::new(-0.4, 0.0),
            ],
        )
    } else {
        DenseMat::from_vec(1, 1, vec![Complex::new(0.3, 0.0)])
    }
}

/// A time function equal to the matrix `m` at the Matsubara slot and at
/// every real time step up to `nt`.
pub fn constant_time_function(nt: i64, m: &DenseMat) -> TimeFunction {
    let d = m.nrows();
    let mut h = TimeFunction::new(nt as usize, d, d, Complex::ZERO);
    for t in -1..=nt {
        for i in 0..d {
            for j in 0..d {
                h.set(t, i, j, m.get(i, j));
            }
        }
    }
    h
}

/// The block matrix `[Ha V; V' Hb]` of an embedded model.
pub fn embedded_hamiltonian(ha: &DenseMat, hb: &DenseMat, v: &DenseMat) -> DenseMat {
    let (da, db) = (ha.nrows(), hb.nrows());
    let dfull = da + db;
    let mut hfull = DenseMat::zeros(dfull);
    for i in 0..dfull {
        for j in 0..dfull {
            let x = if i < da && j < da {
                ha.get(i, j)
            } else if i < da && j >= da {
                v.get(i, j - da)
            } else if i >= da && j < da {
                v.get(j, i - da).conj()
            } else {
                hb.get(i - da, j - da)
            };
            hfull.set(i, j, x);
        }
    }
    hfull
}

// ------------------------------------------------------------------
// embedding model
// ------------------------------------------------------------------

/// Copy the upper-left `d x d` block of every component of the full
/// Green's function `gf` into `gs` (the two grids must agree).
pub fn embed_block(gs: &mut ContourGreen, gf: &ContourGreen, d: usize) {
    let (nt, ntau) = (gs.nt, gs.ntau);
    let dfull = gf.size1;
    for m in 0..=ntau {
        for i in 0..d {
            for j in 0..d {
                gs.mat.block_mut(m)[i * d + j] = gf.mat.block(m)[i * dfull + j];
            }
        }
    }
    for i in 0..=nt {
        for m in 0..=ntau {
            for a in 0..d {
                for b in 0..d {
                    gs.lmix.raw_block_at_mut(i as i64, m as i64)[a * d + b] =
                        gf.lmix.raw_block_at(i as i64, m as i64)[a * dfull + b];
                }
            }
        }
        for j in 0..=i {
            for a in 0..d {
                for b in 0..d {
                    gs.ret.raw_block_at_mut(i as i64, j as i64)[a * d + b] =
                        gf.ret.raw_block_at(i as i64, j as i64)[a * dfull + b];
                    gs.less.raw_block_at_mut(j as i64, i as i64)[a * d + b] =
                        gf.less.raw_block_at(j as i64, i as i64)[a * dfull + b];
                }
            }
        }
    }
}

/// The embedding self-energy `Sigma = V gb V'` on `contour`, where `gb`
/// is the free Green's function of `hb` .
pub fn embed_sigma(
    contour: &Contour,
    hb: &DenseMat,
    v: &DenseMat,
    mu: f64,
    beta: f64,
    h: f64,
    sign: Sign,
) -> ContourGreen {
    let (nt, ntau) = (contour.nt, contour.ntau);
    let db = hb.nrows();
    let cb = Contour::new(nt, ntau, db as i64, db as i64, contour.tmax(), beta);
    let mut gb = ContourGreen::new(&cb, sign, Complex::ZERO);
    from_ham(&mut gb, mu, hb, beta, h);

    let vadj = v.adjoint();
    let mut sigma = ContourGreen::new(contour, sign, Complex::ZERO);
    let put = |blk: &[Complex], out: &mut [Complex]| {
        let src = DenseMat::from_vec(db, db, blk.to_vec());
        let s2 = v.mat_mul(&src).mat_mul(&vadj);
        out.copy_from_slice(s2.raw());
    };
    for m in 0..=(ntau as usize) {
        put(gb.mat.block(m), sigma.mat.block_mut(m));
    }
    for i in 0..=nt {
        for m in 0..=(ntau as usize) {
            put(
                gb.lmix.raw_block_at(i, m as i64),
                sigma.lmix.raw_block_at_mut(i, m as i64),
            );
        }
        for j in 0..=i {
            put(gb.ret.raw_block_at(i, j), sigma.ret.raw_block_at_mut(i, j));
            put(
                gb.less.raw_block_at(j, i),
                sigma.less.raw_block_at_mut(j, i),
            );
        }
    }
    sigma
}
