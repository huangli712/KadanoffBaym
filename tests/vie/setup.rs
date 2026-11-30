// Project : KadanoffBaym
// File    : tests/vie/setup.rs
// Purpose : exact VIE2 fixtures and reference helpers for the VIE2 tests
//

pub(crate) use kadanoffbaym::base::MatsubaraMethod;
pub(crate) use kadanoffbaym::linalg::Adjoint;
pub(crate) use kadanoffbaym::vie2::Vie2SingularWorkspace;
pub(crate) use kadanoffbaym::weights::Integrator;

pub(crate) use kadanoffbaym::convolution::{conv_mat, convolution_ab};
pub(crate) use kadanoffbaym::equilibrium::from_ham;
pub(crate) use kadanoffbaym::linalg::mat_inv;
pub(crate) use kadanoffbaym::storage::timestep_at;
pub(crate) use kadanoffbaym::vie2::{
    vie2, vie2_mat, vie2_start, vie2_timestep, vie2_timestep_less, vie2_timestep_lmix,
    vie2_timestep_ret, vie2_timestep_singular,
};

pub(crate) use super::tutil::{
    check_order_gate, constant_time_function, embed_block, embed_sigma, embedded_hamiltonian,
    is_release, nan_max, test_hamiltonian_a, test_hamiltonian_b, test_interaction,
};

pub(crate) use kadanoffbaym::complex::Complex;
pub(crate) use kadanoffbaym::linalg::DenseMat;
pub(crate) use kadanoffbaym::types::{
    Contour, ContourGreen, MATSUBARA, MatComp, Sign, TimeFunction,
};

// ------------------------------------------------------------------
// helper types
// ------------------------------------------------------------------

pub(crate) struct VtSetup {
    pub(crate) g: ContourGreen,
    pub(crate) f: ContourGreen,
    pub(crate) fcc: ContourGreen,
    pub(crate) q: ContourGreen,
    pub(crate) contour: Contour,
    pub(crate) beta: f64,
    pub(crate) h: f64,
    pub(crate) nt: i64,
    pub(crate) sign: Sign,
}

// ------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------

/// Errors of the ret, tv, and les components per element; the
/// Matsubara component is taken from the exact solution (reference
/// `errors`).
pub(crate) fn vie2_errors(ks: i64, nt: i64, sign: Sign) -> (f64, f64, f64) {
    let s = vie2_setup(nt, ks, sign);
    let mut g = ContourGreen::new(&s.contour, s.sign, Complex::ZERO);
    g.mat.raw_mut().copy_from_slice(s.g.mat.raw());
    let ik = Integrator::new(ks);
    vie2_start(&mut g, &s.f, &s.fcc, &s.q, ks, s.beta, s.h);
    for tstp in (ks + 1)..=s.nt {
        vie2_timestep(
            tstp,
            &mut g,
            &s.f,
            &s.fcc,
            &s.q,
            &ik,
            s.beta,
            s.h,
            MatsubaraMethod::Fixpoint,
        );
    }
    let ntau = g.ntau as i64;
    let mut er = 0.0f64;
    let mut et = 0.0f64;
    let mut el = 0.0f64;
    for n in 0..=s.nt {
        er = nan_max(er, g.distance_ret(&s.g, n) / (n + 1) as f64);
        et = nan_max(et, g.distance_lmix(&s.g, n) / (ntau + 1) as f64);
        el = nan_max(el, g.distance_less(&s.g, n) / (n + 1) as f64);
    }
    (er, et, el)
}

pub(crate) fn same_green(a: &ContourGreen, b: &ContourGreen) -> bool {
    a.mat.raw() == b.mat.raw()
        && a.ret.raw() == b.ret.raw()
        && a.lmix.raw() == b.lmix.raw()
        && a.less.raw() == b.less.raw()
}

/// Exact solution G, kernel F, partner Fcc, and source Q; the kernels
/// are evaluated by the convolution of order `ks` (reference
/// `setup`). `nt` is the number of real time intervals.
pub(crate) fn vie2_setup(nt: i64, ks: i64, sign: Sign) -> VtSetup {
    let (ntau, beta, tmax) = (200i64, 1.0, 2.0);
    let mu = if sign == Sign::Fermi { 0.1 } else { -2.5 };
    let h = tmax / nt as f64;
    let c4 = Contour::new(nt, ntau, 4, 4, tmax, beta);
    let c2 = Contour::new(nt, ntau, 2, 2, tmax, beta);
    let (ha, hb, v) = (
        test_hamiltonian_a(),
        test_hamiltonian_b(),
        test_interaction(),
    );
    let hfull = embedded_hamiltonian(&ha, &hb, &v);
    let mut gf = ContourGreen::new(&c4, sign, Complex::ZERO);
    from_ham(&mut gf, mu, &hfull, beta, h);
    let mut gx = ContourGreen::new(&c2, sign, Complex::ZERO);
    embed_block(&mut gx, &gf, 2);
    let sigma = embed_sigma(&c2, &hb, &v, mu, beta, h, sign);
    let mut qg = ContourGreen::new(&c2, sign, Complex::ZERO);
    from_ham(&mut qg, mu, &ha, beta, h);
    let ik = Integrator::new(ks);
    let mut f = ContourGreen::new(&c2, sign, Complex::ZERO);
    let mut fcc = ContourGreen::new(&c2, sign, Complex::ZERO);
    convolution_ab(&mut f, &qg, &sigma, &ik, beta, h);
    convolution_ab(&mut fcc, &sigma, &qg, &ik, beta, h);
    f.smul(Complex::new(-1.0, 0.0));
    fcc.smul(Complex::new(-1.0, 0.0));
    VtSetup {
        g: gx,
        f,
        fcc,
        q: qg,
        contour: c2,
        beta,
        h,
        nt,
        sign,
    }
}

/// GW-like calling pattern; `nt = 12`.
pub(crate) fn sin_pattern<F>(k: i64, sign: Sign, mut call: F) -> (ContourGreen, TimeFunction)
where
    F: FnMut(
        i64,
        &mut ContourGreen,
        &mut TimeFunction,
        &ContourGreen,
        &ContourGreen,
        &TimeFunction,
        &ContourGreen,
        &TimeFunction,
        &Integrator,
        f64,
        f64,
    ),
{
    let s = vie2_setup(12, k, sign);
    let nt = s.nt;
    let (mut f, mut fcc, mut q) = (s.f.clone(), s.fcc.clone(), s.q.clone());
    let mut fs = TimeFunction::new(nt as usize, 2, 2, Complex::ZERO);
    let mut qs = TimeFunction::new(nt as usize, 2, 2, Complex::ZERO);
    for t in MATSUBARA..=nt {
        let ijl = (t + 1) as f64;
        let fs_blk = [
            Complex::new(0.3 + 0.01 * ijl, 0.0),
            Complex::new(0.0, 0.1),
            Complex::new(0.0, -0.1),
            Complex::new(-0.2, 0.0),
        ];
        let qs_blk = [
            Complex::new(0.5, 0.0),
            Complex::new(0.2 + 0.01 * ijl, 0.0),
            Complex::new(-0.3, 0.0),
            Complex::new(-0.4, 0.0),
        ];
        for a in 0..2usize {
            for b in 0..2usize {
                fs.set(t, a, b, fs_blk[a * 2 + b]);
                qs.set(t, a, b, qs_blk[a * 2 + b]);
            }
        }
    }
    let mut g = ContourGreen::new(&s.contour, sign, Complex::ZERO);
    let mut gs = TimeFunction::new(nt as usize, 2, 2, Complex::ZERO);
    let ik = Integrator::new(k);
    let id = DenseMat::identity(2);

    // repeated calls at tstp = 0 (the Matsubara axis)
    for it in 1..=2i64 {
        for x in [&mut f, &mut fcc, &mut q] {
            x.smul_at(MATSUBARA, Complex::new(1.0 + 0.01 * it as f64, 0.0));
        }
        call(
            MATSUBARA, &mut g, &mut gs, &f, &fcc, &fs, &q, &qs, &ik, s.beta, s.h,
        );
    }
    // repeated start-up with modified inputs at tstp = 1, .., k + 1
    for it in 1..=2i64 {
        for t in 0..=k {
            for x in [&mut f, &mut fcc, &mut q] {
                x.smul_at(t, Complex::new(1.0 + 0.01 * it as f64, 0.0));
            }
        }
        for a in 0..2usize {
            for b in 0..2usize {
                let v =
                    fs.block(k)[a * 2 + b] + Complex::new(0.001 * it as f64, 0.0) * id.get(a, b);
                fs.set(k, a, b, v);
            }
        }
        for tstp in 0..=k {
            call(
                tstp, &mut g, &mut gs, &f, &fcc, &fs, &q, &qs, &ik, s.beta, s.h,
            );
        }
    }
    // repeated calls at each later time step with modified inputs
    for tstp in (k + 1)..=nt {
        for it in 1..=2i64 {
            for x in [&mut f, &mut fcc, &mut q] {
                x.smul_at(tstp, Complex::new(1.0 + 0.01 * it as f64, 0.0));
            }
            for a in 0..2usize {
                for b in 0..2usize {
                    let v = fs.block(tstp)[a * 2 + b]
                        + Complex::new(0.001 * it as f64, 0.0) * id.get(a, b);
                    fs.set(tstp, a, b, v);
                }
            }
            call(
                tstp, &mut g, &mut gs, &f, &fcc, &fs, &q, &qs, &ik, s.beta, s.h,
            );
        }
    }
    (g, gs)
}

/// Full-copy implementation of the singular VIE2 step: F, Fcc, and Q
/// are transformed at the time steps MATSUBARA, .., n2 in every call.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sin_reference(
    tstp: i64,
    g: &mut ContourGreen,
    gsing: &mut TimeFunction,
    f: &ContourGreen,
    fcc: &ContourGreen,
    fsing: &TimeFunction,
    q: &ContourGreen,
    qsing: &TimeFunction,
    ik: &Integrator,
    beta: f64,
    h: f64,
) {
    let k = ik.k;
    let n2 = if tstp == MATSUBARA {
        MATSUBARA
    } else if tstp <= k {
        k + 1
    } else {
        tstp
    };
    let id = DenseMat::identity(2);
    let steps: Vec<i64> = {
        let mut v = Vec::new();
        if n2 >= MATSUBARA {
            v.push(MATSUBARA);
        }
        for i in 0..=n2.max(-1) {
            v.push(i);
        }
        v
    };
    let mut finv_blocks: Vec<(i64, DenseMat)> = Vec::new();
    for &i in &steps {
        let mut d = id.clone();
        for q in 0..4 {
            d.raw_mut()[q] += fsing.block(i)[q];
        }
        let dinv = mat_inv(&d);
        let qs = DenseMat::from_vec(2, 2, qsing.block(i).to_vec());
        let gs = dinv.mat_mul(&qs);
        for a in 0..2usize {
            for b in 0..2usize {
                gsing.set(i, a, b, gs.get(a, b));
            }
        }
        finv_blocks.push((i, dinv));
    }
    let mut tf = f.clone();
    let mut tfcc = fcc.clone();
    let mut tq = q.clone();
    for (i, dinv) in &finv_blocks {
        tf.lmul_at(*i, dinv, Adjoint::No);
        tfcc.rmul_at(*i, dinv, Adjoint::No);
        tq.lmul_at(*i, dinv, Adjoint::No);
    }
    let mut tf1 = tf.clone();
    for &(i, _) in &finv_blocks {
        let gsm = DenseMat::from_vec(2, 2, gsing.block(i).to_vec());
        tf1.rmul_at(i, &gsm, Adjoint::No);
        let step = timestep_at(&tf1, i.max(0));
        tq.incr_by_step(i, &step, Complex::new(-1.0, 0.0));
    }
    vie2_timestep(
        tstp,
        g,
        &tf,
        &tfcc,
        &tq,
        ik,
        beta,
        h,
        MatsubaraMethod::Fixpoint,
    );
}
