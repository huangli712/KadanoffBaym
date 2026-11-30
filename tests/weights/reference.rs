// Project : KadanoffBaym
// File    : tests/weights/reference.rs
// Purpose : point-wise comparison of the integration weights with the
//           reference data
//

use std::collections::{BTreeMap, BTreeSet};

use kadanoffbaym::weights::Integrator;

use super::util::RefRow;

use super::tutil::nan_max;
use super::util::read_ref;

// ------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------

fn data_path(name: &str) -> String {
    format!("{}/data/test/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn is_close(v: f64, w: f64, atol: f64, rtol: f64) -> bool {
    (v - w).abs() <= atol + rtol * w.abs()
}

/// Weight value of a ref row .
fn weight_value(row: &RefRow) -> f64 {
    let integ = Integrator::new(row.i);
    match row.component.as_str() {
        "greg" => integ.giw.at(row.j as usize, row.a as usize),
        "bd" => integ.bdw.at(row.j as usize),
        "pint" => integ.xiw.at(row.j as usize, row.a as usize, row.b as usize),
        "pdiff" => integ.pdw.at(row.j as usize, row.a as usize),
        "rcorr" => integ.bcw.at(row.j as usize, row.a as usize, row.b as usize),
        c => panic!("ref: unknown component {c}"),
    }
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[test]
fn metadata() {
    let ref_data = read_ref(&data_path("weights_k1_k5.dat")).expect("read ref");
    assert_eq!(ref_data.metadata["data_kind"], "weights");
    let comps: BTreeSet<&str> = ref_data.rows.iter().map(|r| r.component.as_str()).collect();
    assert_eq!(
        comps,
        ["bd", "greg", "pdiff", "pint", "rcorr"]
            .into_iter()
            .collect::<BTreeSet<_>>()
    );
    // rcorr exists only for k = 2:5 and m = 1:k-1
    for r in ref_data.rows.iter().filter(|r| r.component == "rcorr") {
        assert!(
            r.i >= 2 && 1 <= r.j && r.j < r.i,
            "rcorr k={} m={}",
            r.i,
            r.j
        );
    }
    let ks: BTreeSet<i64> = ref_data
        .rows
        .iter()
        .filter(|r| r.component != "rcorr")
        .map(|r| r.i)
        .collect();
    assert_eq!(ks, [1, 2, 3, 4, 5].into_iter().collect::<BTreeSet<_>>());
}

#[test]
fn point_wise_comparison() {
    let ref_data = read_ref(&data_path("weights_k1_k5.dat")).expect("read ref");
    let (atol, rtol) = (2e-12, 2e-12);
    // The bd, greg and rcorr tables derive from exact rational weights and
    // must be bit-identical to the reference, which stores the correctly
    // rounded exact values. The pdiff and pint reference values carry the
    // round-off of the reference's own evaluation.
    let exact = ["bd", "greg", "rcorr"];
    let mut errs: BTreeMap<String, f64> = BTreeMap::new();
    let mut nfail = 0usize;
    let mut bad: Vec<String> = Vec::new();
    for row in &ref_data.rows {
        let v = weight_value(row);
        let w = row.value.re;
        let e = errs.entry(row.component.clone()).or_insert(0.0);
        *e = nan_max(*e, (v - w).abs());
        let close = if exact.contains(&row.component.as_str()) {
            v == w
        } else {
            is_close(v, w, atol, rtol)
        };
        if !close {
            nfail += 1;
            if bad.len() < 10 {
                bad.push(format!(
                    "{} k={} ({},{},{}): want {w}, got {v}",
                    row.component, row.i, row.j, row.a, row.b
                ));
            }
        }
    }
    assert_eq!(
        nfail,
        0,
        "{nfail} weight entries mismatch: {}",
        bad.join("; ")
    );
    let max_err = errs.values().cloned().fold(0.0, nan_max);
    let summary = || -> String {
        errs.iter()
            .map(|(c, e)| format!("{c} {e:.3e}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    assert!(
        max_err <= 2e-12,
        "max err {max_err:.3e} (per component: {})",
        summary()
    );
}
