// Project : KadanoffBaym
// File    : tests/schema/structure.rs
// Purpose : the container, tool, iteration, and pseudo schema
//           contract tests
//

use std::f64::consts::PI;

use super::support::*;

#[test]
fn herm_matrix_and_weights_schema() {
    let dir = tempdir("structure");
    let hmeta = [
        ("case", "selftest"),
        ("nt", "1"),
        ("ntau", "1"),
        ("size1", "1"),
        ("size2", "1"),
    ];
    let hrows = vec![
        reference_row("mat", 0, -1, 0, 0, 1.0, 2.0),
        reference_row("mat", 1, -1, 0, 0, -1.0 / 3.0, 0.0),
        reference_row("ret", 0, 0, 0, 0, 0.0, -1.0),
        reference_row("ret", 1, 0, 0, 0, 0.1, 0.2),
        reference_row("ret", 1, 1, 0, 0, 0.0, -1.0),
        reference_row("tv", 0, 0, 0, 0, 0.5, 0.5),
        reference_row("tv", 0, 1, 0, 0, PI, 0.0),
        reference_row("tv", 1, 0, 0, 0, 1e-300, 0.0),
        reference_row("tv", 1, 1, 0, 0, -1e300, 0.0),
        reference_row("les", 0, 0, 0, 0, 0.0, 0.3),
        reference_row("les", 0, 1, 0, 0, 0.7, -0.1),
        reference_row("les", 1, 1, 0, 0, 0.0, 0.3),
    ];
    let d = roundtrip(&dir, "ok_herm.dat", "herm_matrix", &hmeta, &hrows);
    assert_eq!(d.metadata["case"], "selftest");

    let wrows = vec![
        reference_row("greg", 1, 0, 0, -1, 5.0 / 12.0, 0.0),
        reference_row("bd", 1, 2, -1, -1, 0.5, 0.0),
        reference_row("pint", 1, 1, 0, 1, 0.5, 0.0),
        reference_row("pdiff", 1, 1, 0, -1, -1.0, 0.0),
        reference_row("rcorr", 2, 1, 2, 0, 0.1, 0.0),
    ];
    roundtrip(
        &dir,
        "ok_weights.dat",
        "weights",
        &[("case", "selftest")],
        &wrows,
    );

    // Bad inputs
    expect_rejected_after_edit(
        &dir,
        "kind.dat",
        "herm_matrix",
        &hmeta,
        &hrows,
        Some(|s| s.replace("data_kind herm_matrix", "data_kind unknown")),
        "unknown data_kind `unknown`",
    );
    expect_rejected_after_edit(
        &dir,
        "version.dat",
        "herm_matrix",
        &hmeta,
        &hrows,
        Some(|s| s.replace("# ref 1", "# ref 2")),
        "first line must be `# ref 1`",
    );
    expect_rejected_after_edit(
        &dir,
        "columns.dat",
        "herm_matrix",
        &hmeta,
        &hrows,
        Some(|s| s.replace("re im", "re im extra")),
        "bad columns specification",
    );
    let mut r = hrows.clone();
    r.pop();
    r.push(reference_row("gtr", 1, 1, 0, 0, 0.0, 0.0));
    expect_rejected(
        &dir,
        "comp.dat",
        "herm_matrix",
        &hmeta,
        &r,
        "unknown component `gtr`",
    );
    expect_rejected_after_edit(
        &dir,
        "ncol6.dat",
        "herm_matrix",
        &hmeta,
        &hrows,
        Some(|s| {
            // drop the last column of the "les 1 1 0 0" line
            let mut out = String::new();
            for line in s.lines() {
                if line.starts_with("les 1 1 0 0") {
                    let f: Vec<&str> = line.split_whitespace().collect();
                    out.push_str(&f[..6].join(" "));
                    out.push('\n');
                } else {
                    out.push_str(line);
                    out.push('\n');
                }
            }
            out
        }),
        "expected 7 columns, got 6",
    );
    expect_rejected_after_edit(
        &dir,
        "ncol8.dat",
        "herm_matrix",
        &hmeta,
        &hrows,
        Some(|s| s.replace("les 1 1 0 0 0.0", "les 1 1 0 0 0.0 0")),
        "expected 7 columns, got 8",
    );
    let mut r = hrows.clone();
    r.push(reference_row("les", 1, 1, 0, 0, 0.0, 0.3));
    expect_rejected(&dir, "dup.dat", "herm_matrix", &hmeta, &r, "duplicated key");
    let mut r = hrows.clone();
    r[2] = reference_row("ret", 0, 1, 0, 0, 0.0, 0.0);
    expect_rejected(
        &dir,
        "ret_upper.dat",
        "herm_matrix",
        &hmeta,
        &r,
        "index out of range for `ret`",
    );
    let mut r = hrows.clone();
    r[11] = reference_row("les", 1, 0, 0, 0, 0.0, 0.0);
    expect_rejected(
        &dir,
        "les_lower.dat",
        "herm_matrix",
        &hmeta,
        &r,
        "index out of range for `les`",
    );
    let mut r = hrows.clone();
    r[11] = reference_row("les", 1, 1, 1, 0, 0.0, 0.0);
    expect_rejected(
        &dir,
        "orbital.dat",
        "herm_matrix",
        &hmeta,
        &r,
        "orbital index out of range",
    );
    let mut r = hrows.clone();
    r[0] = reference_row("mat", 0, 0, 0, 0, 0.0, 0.0);
    expect_rejected(
        &dir,
        "mat_j.dat",
        "herm_matrix",
        &hmeta,
        &r,
        "index out of range for `mat`",
    );
    let mut r = hrows.clone();
    r[11] = reference_row("les", 1, 1, 0, 0, f64::NAN, 0.0);
    expect_rejected(
        &dir,
        "nan.dat",
        "herm_matrix",
        &hmeta,
        &r,
        "non-finite value",
    );
    let mut r = hrows.clone();
    r[11] = reference_row("les", 1, 1, 0, 0, 0.0, f64::INFINITY);
    expect_rejected(
        &dir,
        "inf.dat",
        "herm_matrix",
        &hmeta,
        &r,
        "non-finite value",
    );
    let mut r = hrows.clone();
    r.pop();
    expect_rejected(
        &dir,
        "incomplete.dat",
        "herm_matrix",
        &hmeta,
        &r,
        "incomplete data: 11 rows, expected 12",
    );
    expect_rejected_after_edit(
        &dir,
        "noheader.dat",
        "herm_matrix",
        &hmeta,
        &hrows,
        Some(|s| s.replace("# ref 1\n", "")),
        "first line must be `# ref 1`",
    );
    expect_rejected(
        &dir,
        "w_comp.dat",
        "weights",
        &[("case", "x")],
        &[reference_row("mat", 1, 0, -1, 0, 0.0, 0.0)],
        "unknown component `mat`",
    );
    expect_rejected(
        &dir,
        "w_rcorr_k1.dat",
        "weights",
        &[("case", "x")],
        &[reference_row("rcorr", 1, 0, 0, 0, 0.0, 0.0)],
        "index out of range for `rcorr`",
    );
    expect_rejected(
        &dir,
        "w_rcorr_m0.dat",
        "weights",
        &[("case", "x")],
        &[reference_row("rcorr", 3, 0, 0, 0, 0.0, 0.0)],
        "index out of range for `rcorr`",
    );
    expect_rejected(
        &dir,
        "w_k6.dat",
        "weights",
        &[("case", "x")],
        &[reference_row("bd", 6, 0, -1, -1, 1.0, 0.0)],
        "k = 6 out of range 1:5",
    );
    expect_rejected(
        &dir,
        "w_imag.dat",
        "weights",
        &[("case", "x")],
        &[reference_row("bd", 1, 0, -1, -1, 1.0, 1.0)],
        "weights must be real",
    );

    // Hermitian matrix files must carry a non-negative case_id
    let p2meta: Vec<(&str, &str)> = [
        hmeta.as_slice(),
        &[("generator", "selftest"), ("case_set", "x")],
    ]
    .concat();
    let p = dir.join("ok_herm_p2.dat");
    let mut m = p2meta.clone();
    m.push(("case_id", "3"));
    let m_owned: Vec<(String, String)> = m
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    write_ref(p.to_str().unwrap(), "herm_matrix", &m_owned, &hrows).unwrap();
    assert_eq!(
        read_ref(p.to_str().unwrap()).unwrap().metadata["case_id"],
        "3"
    );
    expect_rejected(
        &dir,
        "herm_nocase.dat",
        "herm_matrix",
        &p2meta,
        &hrows,
        "missing or bad metadata `case_id`",
    );
    let mut m = p2meta.clone();
    m.push(("case_id", "-1"));
    expect_rejected(
        &dir,
        "herm_negcase.dat",
        "herm_matrix",
        &m,
        &hrows,
        "missing or bad metadata `case_id`",
    );
}

#[test]
fn tool_scalar_function_element_labels() {
    let dir = tempdir("p2");
    let base = [("generator", "selftest"), ("case_set", "selftest")];
    let srows = vec![
        reference_row("distance_ret", 0, -1, -1, -1, 1.5, 0.0),
        reference_row("distance_tv", 0, -1, -1, -1, 0.0, 0.0),
        reference_row("distance_les", 0, -1, -1, -1, 2.5e-17, 0.0),
        reference_row("distance_total", 0, -1, -1, -1, 4.0, 0.0),
        reference_row("response", 1, -1, -1, -1, -0.3, 0.7),
    ];
    let fmeta: Vec<(&str, &str)> = [
        base.as_slice(),
        &[("nt", "3"), ("size1", "2"), ("size2", "2")],
    ]
    .concat();
    let mut frows = Vec::new();
    for j in -1i64..=3 {
        for a in 0..2 {
            for b in 0..2 {
                frows.push(reference_row(
                    "extrapolate",
                    2,
                    j,
                    a,
                    b,
                    j as f64,
                    (a + b) as f64,
                ));
            }
        }
    }
    let imeta: Vec<(&str, &str)> = [fmeta.as_slice(), &[("tinter", "1.5")]].concat();
    let mut irows = Vec::new();
    for a in 0..2 {
        for b in 0..2 {
            irows.push(reference_row(
                "interpolate",
                0,
                -1,
                a,
                b,
                a as f64,
                b as f64,
            ));
        }
    }
    let mut erows = Vec::new();
    for c in ["les_timediag", "density_matrix"] {
        for t in -1i64..=3 {
            for a in 0..2 {
                for b in 0..2 {
                    erows.push(reference_row(c, 4, t, a, b, t as f64, 0.5));
                }
            }
        }
    }
    for c in ["startup_less_adv", "startup_lmix_rmix"] {
        for j in 0i64..=3 {
            for a in 0..2 {
                for b in 0..2 {
                    erows.push(reference_row(c, 5, j, a, b, j as f64, -0.5));
                }
            }
        }
    }
    let lrows = vec![
        reference_row("order", 0, -1, -1, -1, 0.0, 0.0),
        reference_row("order", 1, -1, -1, -1, 5.0, 0.0),
        reference_row("alpha", 1, -1, -1, -1, 0.5, -0.25),
    ];
    let cases: Vec<(&str, &str, Vec<RefRow>)> = vec![
        ("ok_scalar.dat", "scalar", srows.clone()),
        ("ok_function.dat", "function", frows.clone()),
        ("ok_interp.dat", "function", irows.clone()),
        ("ok_element.dat", "element", erows.clone()),
        ("ok_labels.dat", "labels", lrows.clone()),
    ];
    for (name, kind, rows) in &cases {
        roundtrip(
            &dir,
            name,
            kind,
            if *kind == "function" || *kind == "element" {
                if name.contains("interp") {
                    &imeta
                } else {
                    &fmeta
                }
            } else {
                &base
            },
            rows,
        );
    }
    // Bad inputs
    expect_rejected(
        &dir,
        "s_comp.dat",
        "scalar",
        &base,
        &[reference_row("distance", 0, -1, -1, -1, 1.0, 0.0)],
        "unknown component `distance`",
    );
    expect_rejected(
        &dir,
        "s_imag.dat",
        "scalar",
        &base,
        &[reference_row("distance_ret", 0, -1, -1, -1, 1.0, 1.0)],
        "distance must be real",
    );
    expect_rejected(
        &dir,
        "s_neg.dat",
        "scalar",
        &base,
        &[reference_row("response", -1, -1, -1, -1, 1.0, 0.0)],
        "negative case_id",
    );
    expect_rejected(
        &dir,
        "s_j.dat",
        "scalar",
        &base,
        &[reference_row("response", 0, 0, -1, -1, 1.0, 0.0)],
        "index out of range for `response`",
    );
    let mut r = srows.clone();
    r.push(reference_row("response", 1, -1, -1, -1, -0.3, 0.7));
    expect_rejected(&dir, "s_dup.dat", "scalar", &base, &r, "duplicated key");
    expect_rejected(
        &dir,
        "s_nan.dat",
        "scalar",
        &base,
        &[reference_row("response", 0, -1, -1, -1, f64::NAN, 0.0)],
        "non-finite value",
    );
    expect_rejected(
        &dir,
        "s_inf.dat",
        "scalar",
        &base,
        &[reference_row(
            "response",
            0,
            -1,
            -1,
            -1,
            0.0,
            f64::NEG_INFINITY,
        )],
        "non-finite value",
    );
    expect_rejected_after_edit(
        &dir,
        "s_ncol.dat",
        "scalar",
        &base,
        &srows,
        Some(|s| s.replace("\nresponse 1 -1 -1 -1 ", "\nresponse 1 -1 -1 -1 1 ")),
        "expected 7 columns, got 8",
    );
    expect_rejected(
        &dir,
        "s_nogen.dat",
        "scalar",
        &[("case_set", "x")],
        &srows,
        "missing metadata `generator`",
    );
    expect_rejected(
        &dir,
        "s_nocaseset.dat",
        "scalar",
        &[("generator", "x")],
        &srows,
        "missing metadata `case_set`",
    );
    expect_rejected(
        &dir,
        "f_orb.dat",
        "function",
        &fmeta,
        &[reference_row("extrapolate", 0, 0, 2, 0, 0.0, 0.0)],
        "orbital index out of range",
    );
    expect_rejected(
        &dir,
        "f_t.dat",
        "function",
        &fmeta,
        &[reference_row("extrapolate", 0, 4, 0, 0, 0.0, 0.0)],
        "index out of range for `extrapolate`",
    );
    expect_rejected(
        &dir,
        "f_t2.dat",
        "function",
        &fmeta,
        &[reference_row("extrapolate", 0, -2, 0, 0, 0.0, 0.0)],
        "index out of range for `extrapolate`",
    );
    expect_rejected(
        &dir,
        "f_nont.dat",
        "function",
        &base,
        &[reference_row("extrapolate", 0, 0, 0, 0, 0.0, 0.0)],
        "missing metadata `nt`",
    );
    expect_rejected(
        &dir,
        "f_notinter.dat",
        "function",
        &fmeta,
        &irows,
        "missing metadata `tinter`",
    );
    expect_rejected(
        &dir,
        "f_interp_j.dat",
        "function",
        &imeta,
        &[reference_row("interpolate", 0, 0, 0, 0, 0.0, 0.0)],
        "index out of range for `interpolate`",
    );
    expect_rejected(
        &dir,
        "f_comp.dat",
        "function",
        &fmeta,
        &[reference_row("ret", 0, 0, 0, 0, 0.0, 0.0)],
        "unknown component `ret`",
    );
    expect_rejected(
        &dir,
        "e_comp.dat",
        "element",
        &fmeta,
        &[reference_row("density", 0, 0, 0, 0, 0.0, 0.0)],
        "unknown component `density`",
    );
    expect_rejected(
        &dir,
        "e_orb.dat",
        "element",
        &fmeta,
        &[reference_row("les_timediag", 0, 0, 0, 2, 0.0, 0.0)],
        "orbital index out of range",
    );
    expect_rejected(
        &dir,
        "e_t.dat",
        "element",
        &fmeta,
        &[reference_row("les_timediag", 0, 4, 0, 0, 0.0, 0.0)],
        "index out of range for `les_timediag`",
    );
    let mut r = erows.clone();
    r.push(erows[0].clone());
    expect_rejected(&dir, "e_dup.dat", "element", &fmeta, &r, "duplicated key");
    expect_rejected(
        &dir,
        "e_startup_neg.dat",
        "element",
        &fmeta,
        &[reference_row("startup_less_adv", 0, -1, 0, 0, 0.0, 0.0)],
        "index out of range for `startup_less_adv`",
    );
    expect_rejected(
        &dir,
        "e_startup_big.dat",
        "element",
        &fmeta,
        &[reference_row("startup_lmix_rmix", 0, 4, 0, 0, 0.0, 0.0)],
        "index out of range for `startup_lmix_rmix`",
    );
    expect_rejected(
        &dir,
        "l_order_frac.dat",
        "labels",
        &base,
        &[reference_row("order", 0, -1, -1, -1, 2.5, 0.0)],
        "bad order label",
    );
    expect_rejected(
        &dir,
        "l_order_big.dat",
        "labels",
        &base,
        &[reference_row("order", 0, -1, -1, -1, 6.0, 0.0)],
        "bad order label",
    );
    expect_rejected(
        &dir,
        "l_order_neg.dat",
        "labels",
        &base,
        &[reference_row("order", 0, -1, -1, -1, -1.0, 0.0)],
        "bad order label",
    );
    expect_rejected(
        &dir,
        "l_order_imag.dat",
        "labels",
        &base,
        &[reference_row("order", 0, -1, -1, -1, 1.0, 1.0)],
        "bad order label",
    );
    let mut r = lrows.clone();
    r.push(lrows[0].clone());
    expect_rejected(&dir, "l_dup.dat", "labels", &base, &r, "duplicated key");
    expect_rejected(
        &dir,
        "l_comp.dat",
        "labels",
        &base,
        &[reference_row("beta", 0, -1, -1, -1, 1.0, 0.0)],
        "unknown component `beta`",
    );
    expect_rejected(
        &dir,
        "l_idx.dat",
        "labels",
        &base,
        &[reference_row("order", 0, 0, -1, -1, 1.0, 0.0)],
        "index out of range for `order`",
    );
}

#[test]
fn iteration_and_single_case_schema() {
    let dir = tempdir("single_case");
    let fmeta = [
        ("generator", "vie2"),
        ("case_set", "selftest"),
        ("case", "fixpoint_selftest"),
        ("sig", "-1"),
        ("algorithm", "fixpoint"),
        ("niter", "1"),
        ("ntau", "1"),
        ("size1", "1"),
        ("size2", "1"),
    ];
    let mut frows = Vec::new();
    for it in 0i64..=1 {
        for r in 0i64..=1 {
            frows.push(reference_row(
                "g",
                it,
                r,
                0,
                0,
                0.1 * it as f64,
                -0.2 * r as f64,
            ));
        }
    }
    let cmeta = [
        ("generator", "vie2"),
        ("case_set", "selftest"),
        ("case", "cg_selftest"),
        ("sig", "1"),
        ("algorithm", "cg"),
        ("niter", "2"),
        ("ntau", "1"),
        ("size1", "1"),
        ("size2", "1"),
    ];
    let mut crows = Vec::new();
    for it in 1i64..=2 {
        for r in 0i64..=1 {
            crows.push(reference_row(
                "g",
                it,
                r,
                0,
                0,
                it as f64 / 3.0,
                r as f64 / 7.0,
            ));
        }
        for (n, c) in REF_CG_SCALARS.iter().enumerate() {
            crows.push(reference_row(
                c,
                it,
                -1,
                -1,
                -1,
                (n + 1) as f64 * it as f64 / 11.0,
                0.0,
            ));
        }
    }
    roundtrip(&dir, "ok_fix.dat", "iteration", &fmeta, &frows);
    roundtrip(&dir, "ok_cg.dat", "iteration", &cmeta, &crows);

    // Reused herm_matrix and element/density_matrix, one case per file
    let hmeta = [
        ("generator", "bubble"),
        ("case", "bubble1_ff_size1"),
        ("sig", "-1"),
        ("nt", "0"),
        ("ntau", "0"),
        ("size1", "1"),
        ("size2", "1"),
    ];
    let hrows = vec![
        reference_row("mat", 0, -1, 0, 0, 0.5, 0.0),
        reference_row("ret", 0, 0, 0, 0, 0.0, -1.0),
        reference_row("tv", 0, 0, 0, 0, 0.0, 0.2),
        reference_row("les", 0, 0, 0, 0, 0.0, 0.3),
    ];
    let d = roundtrip(&dir, "ok_p4_herm.dat", "herm_matrix", &hmeta, &hrows);
    assert_eq!(d.metadata["case"], "bubble1_ff_size1");
    let emeta = [
        ("generator", "observables"),
        ("case_set", "selftest"),
        ("case", "density_equilibrium"),
        ("sig", "1"),
        ("nt", "2"),
        ("size1", "1"),
        ("size2", "1"),
    ];
    let erows = vec![reference_row("density_matrix", 0, -1, 0, 0, 0.4, 0.0)];
    let d = roundtrip(&dir, "ok_p4_elem.dat", "element", &emeta, &erows);
    assert_eq!(d.rows[0].component, "density_matrix");

    // Bad inputs
    expect_rejected_after_edit(
        &dir,
        "i_kind.dat",
        "iteration",
        &fmeta,
        &frows,
        Some(|s| s.replace("data_kind iteration", "data_kind trajectory")),
        "unknown data_kind `trajectory`",
    );
    let mut r = frows.clone();
    r.push(reference_row("residual", 1, -1, -1, -1, 0.0, 0.0));
    expect_rejected(
        &dir,
        "i_comp.dat",
        "iteration",
        &fmeta,
        &r,
        "unknown component `residual`",
    );
    let mut r = hrows.clone();
    r[3] = reference_row("les_bubble1_ff", 0, 0, 0, 0, 0.0, 0.3);
    expect_rejected(
        &dir,
        "i_casecomp.dat",
        "herm_matrix",
        &hmeta,
        &r,
        "unknown component `les_bubble1_ff`",
    );
    expect_rejected(
        &dir,
        "i_densitycomp.dat",
        "element",
        &emeta,
        &[reference_row("density_state", 0, -1, 0, 0, 0.4, 0.0)],
        "unknown component `density_state`",
    );
    let mut m = hmeta.to_vec();
    m.push(("case", "bubble2_ff_size1"));
    expect_rejected(
        &dir,
        "i_twocases.dat",
        "herm_matrix",
        &m,
        &hrows,
        "duplicated metadata `case`",
    );
    expect_rejected(
        &dir,
        "i_nocase.dat",
        "herm_matrix",
        &without_key(&hmeta, "case"),
        &hrows,
        "missing metadata `case`",
    );
    expect_rejected(
        &dir,
        "i_nosig.dat",
        "iteration",
        &without_key(&cmeta, "sig"),
        &crows,
        "missing metadata `sig`",
    );
    let mut m = without_key(&cmeta, "sig");
    m.push(("sig", "0"));
    expect_rejected(
        &dir,
        "i_badsig.dat",
        "iteration",
        &m,
        &crows,
        "bad metadata `sig`",
    );
    expect_rejected(
        &dir,
        "i_noalg.dat",
        "iteration",
        &without_key(&cmeta, "algorithm"),
        &crows,
        "bad metadata `algorithm`",
    );
    expect_rejected_after_edit(
        &dir,
        "i_ncol.dat",
        "iteration",
        &fmeta,
        &frows,
        Some(|s| s.replace("\ng 1 1 0 0 ", "\ng 1 1 0 0 1 ")),
        "expected 7 columns, got 8",
    );
    let mut r = frows.clone();
    r.push(frows[0].clone());
    expect_rejected(&dir, "i_dup.dat", "iteration", &fmeta, &r, "duplicated key");
    let mut r = frows.clone();
    r.pop();
    r.push(reference_row("g", 1, 1, 0, 0, f64::NAN, 0.0));
    expect_rejected(
        &dir,
        "i_nan.dat",
        "iteration",
        &fmeta,
        &r,
        "non-finite value",
    );
    let mut r = crows.clone();
    r.pop();
    r.push(reference_row("beta_cg", 2, -1, -1, -1, f64::INFINITY, 0.0));
    expect_rejected(
        &dir,
        "i_inf.dat",
        "iteration",
        &cmeta,
        &r,
        "non-finite value",
    );
    let mut r = frows.clone();
    r.push(reference_row("g", -1, 0, 0, 0, 0.0, 0.0));
    expect_rejected(
        &dir,
        "i_negiter.dat",
        "iteration",
        &fmeta,
        &r,
        "index out of range for `g`",
    );
    let mut r = frows.clone();
    r.push(reference_row("g", 2, 0, 0, 0, 0.0, 0.0));
    expect_rejected(
        &dir,
        "i_bigiter.dat",
        "iteration",
        &fmeta,
        &r,
        "index out of range for `g`",
    );
    let mut r = crows.clone();
    r.push(reference_row("g", 0, 0, 0, 0, 0.0, 0.0));
    expect_rejected(
        &dir,
        "i_cgiter0.dat",
        "iteration",
        &cmeta,
        &r,
        "index out of range for `g`",
    );
    let mut r = frows.clone();
    r.push(reference_row("g", 1, 2, 0, 0, 0.0, 0.0));
    expect_rejected(
        &dir,
        "i_gtau.dat",
        "iteration",
        &fmeta,
        &r,
        "index out of range for `g`",
    );
    let mut r = frows.clone();
    r.push(reference_row("g", 1, 0, 1, 0, 0.0, 0.0));
    expect_rejected(
        &dir,
        "i_gorb.dat",
        "iteration",
        &fmeta,
        &r,
        "index out of range for `g`",
    );
    let mut r = crows.clone();
    r.pop();
    r.push(reference_row("beta_cg", 2, 0, -1, -1, 0.1, 0.0));
    expect_rejected(
        &dir,
        "i_scalar_idx.dat",
        "iteration",
        &cmeta,
        &r,
        "index out of range for `beta_cg`",
    );
    let mut r = crows.clone();
    r.pop();
    r.push(reference_row("beta_cg", 2, -1, -1, -1, 0.1, 0.1));
    expect_rejected(
        &dir,
        "i_scalar_imag.dat",
        "iteration",
        &cmeta,
        &r,
        "iteration scalar must be real",
    );
    let mut r = frows.clone();
    r.push(reference_row("alpha", 1, -1, -1, -1, 0.1, 0.0));
    expect_rejected(
        &dir,
        "i_scalar_fix.dat",
        "iteration",
        &fmeta,
        &r,
        "scalar `alpha` is only allowed for cg",
    );
    let r: Vec<RefRow> = crows
        .iter()
        .filter(|x| !(x.component == "c2" && x.i == 2))
        .cloned()
        .collect();
    expect_rejected(
        &dir,
        "i_missing_scalar.dat",
        "iteration",
        &cmeta,
        &r,
        "incomplete iteration data `c2`",
    );
    let mut r = crows.clone();
    r.push(reference_row("rsnew", 1, -1, -1, -1, 0.5, 0.0));
    expect_rejected(
        &dir,
        "i_dup_scalar.dat",
        "iteration",
        &cmeta,
        &r,
        "duplicated key",
    );
    let mut r = frows.clone();
    r.pop();
    expect_rejected(
        &dir,
        "i_missing_g.dat",
        "iteration",
        &fmeta,
        &r,
        "incomplete iteration data `g`",
    );
}

#[test]
fn pseudo_schema() {
    // NOTE: the `ref_to_pseudo` rebuild assertions need `PseudoGreen`;
    // the schema contract is fully covered here.
    let dir = tempdir("p6");
    let pmeta = [
        ("generator", "pseudo_reference"),
        ("case", "selftest"),
        ("sig", "-1"),
        ("nt", "1"),
        ("ntau", "1"),
        ("size1", "2"),
        ("size2", "2"),
        ("k", "2"),
    ];
    let mut prows = Vec::new();
    let mut n = 0i64;
    let v = |n: &mut i64| {
        *n += 1;
        Complex::new(*n as f64 / 7.0, -(*n as f64) / 11.0)
    };
    for q in 0..2i64 {
        for a in 0..2 {
            for b in 0..2 {
                let val = v(&mut n);
                prows.push(reference_row("mat", q, -1, a, b, val.re, val.im));
            }
        }
    }
    for i in 0..2i64 {
        for j in 0..=i {
            for a in 0..2 {
                for b in 0..2 {
                    let val = v(&mut n);
                    prows.push(reference_row("gtr", i, j, a, b, val.re, val.im));
                }
            }
        }
    }
    for i in 0..2i64 {
        for q in 0..2i64 {
            for a in 0..2 {
                for b in 0..2 {
                    let val = v(&mut n);
                    prows.push(reference_row("tv", i, q, a, b, val.re, val.im));
                }
            }
        }
    }
    for i in 0..2i64 {
        for j in i..2i64 {
            for a in 0..2 {
                for b in 0..2 {
                    let val = v(&mut n);
                    prows.push(reference_row("les", i, j, a, b, val.re, val.im));
                }
            }
        }
    }
    for i in -1i64..=1 {
        for a in 0..2 {
            for b in 0..2 {
                let val = v(&mut n);
                prows.push(reference_row("density", i, -1, a, b, val.re, val.im));
            }
        }
    }
    for i in 1..=2i64 {
        for j in 0..i {
            for a in 0..2 {
                for b in 0..2 {
                    let val = v(&mut n);
                    prows.push(reference_row(
                        "les_start_source",
                        i,
                        j,
                        a,
                        b,
                        val.re,
                        val.im,
                    ));
                }
            }
        }
    }
    roundtrip(&dir, "ok_pseudo.dat", "pseudo", &pmeta, &prows);
    // Storage rows are optional, but complete if present
    let srows: Vec<RefRow> = prows
        .iter()
        .filter(|r| r.component == "density" || r.component == "les_start_source")
        .cloned()
        .collect();
    let p = dir.join("ok_pseudo_src.dat");
    let m: Vec<(String, String)> = pmeta
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    write_ref(p.to_str().unwrap(), "pseudo", &m, &srows).unwrap();
    assert_eq!(
        read_ref(p.to_str().unwrap()).unwrap().rows.len(),
        srows.len()
    );

    // Bad inputs
    expect_rejected_after_edit(
        &dir,
        "p_ncol.dat",
        "pseudo",
        &pmeta,
        &prows,
        Some(|s| s.replace("\nmat 0 -1 0 0 ", "\nmat 0 -1 0 0 1 ")),
        "expected 7 columns, got 8",
    );
    let mut r = prows.clone();
    r.push(reference_row("ret", 0, 0, 0, 0, 0.0, 0.0));
    expect_rejected(
        &dir,
        "p_comp.dat",
        "pseudo",
        &pmeta,
        &r,
        "unknown component `ret`",
    );
    let mut r = prows.clone();
    r.push(reference_row("gtr", 0, 1, 0, 0, 0.0, 0.0));
    expect_rejected(
        &dir,
        "p_gtr_tri.dat",
        "pseudo",
        &pmeta,
        &r,
        "index out of range for `gtr`",
    );
    let mut r = prows.clone();
    r.push(reference_row("les", 1, 0, 0, 0, 0.0, 0.0));
    expect_rejected(
        &dir,
        "p_les_tri.dat",
        "pseudo",
        &pmeta,
        &r,
        "index out of range for `les`",
    );
    let mut r = prows.clone();
    r.push(reference_row("density", 0, 0, 0, 0, 0.0, 0.0));
    expect_rejected(
        &dir,
        "p_dens_j.dat",
        "pseudo",
        &pmeta,
        &r,
        "index out of range for `density`",
    );
    let mut r = prows.clone();
    r.push(reference_row("les_start_source", 1, 1, 0, 0, 0.0, 0.0));
    expect_rejected(
        &dir,
        "p_src_low.dat",
        "pseudo",
        &pmeta,
        &r,
        "index out of range for `les_start_source`",
    );
    let mut r = prows.clone();
    r.push(reference_row("les_start_source", 3, 0, 0, 0, 0.0, 0.0));
    expect_rejected(
        &dir,
        "p_src_high.dat",
        "pseudo",
        &pmeta,
        &r,
        "index out of range for `les_start_source`",
    );
    let mut r = prows.clone();
    r.push(reference_row("density", 0, -1, 2, 0, 0.0, 0.0));
    expect_rejected(
        &dir,
        "p_orb.dat",
        "pseudo",
        &pmeta,
        &r,
        "orbital index out of range",
    );
    let mut r = prows.clone();
    r.push(prows[0].clone());
    expect_rejected(&dir, "p_dup.dat", "pseudo", &pmeta, &r, "duplicated key");
    let mut r: Vec<RefRow> = prows.clone();
    r.pop();
    r.push(reference_row("les_start_source", 2, 1, 1, 1, f64::NAN, 0.0));
    expect_rejected(&dir, "p_nan.dat", "pseudo", &pmeta, &r, "non-finite value");
    let r: Vec<RefRow> = prows
        .iter()
        .enumerate()
        .filter(|(idx, _)| *idx != 2)
        .map(|(_, x)| x.clone())
        .collect();
    expect_rejected(
        &dir,
        "p_incomplete.dat",
        "pseudo",
        &pmeta,
        &r,
        "incomplete pseudo storage",
    );
    expect_rejected(
        &dir,
        "p_nok.dat",
        "pseudo",
        &without_key(&pmeta, "k"),
        &prows,
        "missing metadata `k`",
    );
    expect_rejected(
        &dir,
        "p_nocase.dat",
        "pseudo",
        &without_key(&pmeta, "case"),
        &prows,
        "missing metadata `case`",
    );
    let mut m = without_key(&pmeta, "sig");
    m.push(("sig", "0"));
    expect_rejected(
        &dir,
        "p_badsig.dat",
        "pseudo",
        &m,
        &prows,
        "bad metadata `sig`",
    );
}
