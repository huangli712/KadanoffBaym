// Project : KadanoffBaym
// File    : tests/config_parser.rs
// Purpose : the tutor config-parser validation helpers and the all-TOML
//           fixture pass
//

use std::cell::RefCell;
use std::path::{Path, PathBuf};

use std::f64::consts::PI;

use std::fs::{create_dir_all, read, read_dir, read_to_string};

use eutil::{ExampleConfig, GreenRow};

use eutil::{
    contour_params, fmt_e12, iterate_bootstrap, iterate_matsubara, load_example_config,
    load_tvector, parse_example_args, parse_toml_file, propagate_timesteps, solver_params,
    write_green_components, write_table,
};
use tutil::{tmpdir, write_file};

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::MATSUBARA;

#[path = "../examples/util/mod.rs"]
mod eutil;
#[path = "util/mod.rs"]
mod tutil;

// ------------------------------------------------------------------
// constants
// ------------------------------------------------------------------

const P5EX_BASE: &str = r#"
[contour]
nt = 6
ntau = 20
h = 0.05
beta = 4.0
solve_order = 3

[solver]
mats_max_iter = 10
mats_max_error = 1e-8
bootstrap_max_iter = 10
bootstrap_max_error = 1e-8
corrector_steps = 2

[model]
U = 1.0
Nsites = 2

[output]
dir = "."
prefix = "ex"

[profile.quick]
contour = { nt = 4 }

[profile.release]
"#;

// ------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------

fn load_config(p: &str, profile: &str) -> Result<ExampleConfig, String> {
    load_example_config(p, profile, &["U", "Nsites"], &[], &[], &[])
}

fn walk_dir(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if dir.is_dir() {
        for e in read_dir(dir).unwrap() {
            let e = e.unwrap();
            if e.path().is_dir() {
                out.extend(walk_dir(&e.path()));
            } else {
                out.push(e.path());
            }
        }
    }
    out
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[test]
fn config_schema_and_contour_mapping() {
    let dir = tmpdir("schema");
    let p = write_file(&dir, "ex.toml", P5EX_BASE);
    let cq = load_config(&p, "quick").unwrap();
    let cr = load_config(&p, "release").unwrap();
    let c = contour_params(&cq).unwrap();
    assert_eq!(cq.profile, "quick");
    assert_eq!(c.nt, 4);
    assert_eq!(c.ntau, 20);
    assert_eq!(c.k, 3);
    assert_eq!(c.h, 0.05);
    assert_eq!(c.beta, 4.0);
    assert_eq!(contour_params(&cr).unwrap().nt, 6);
    let s = solver_params(&cq).unwrap();
    assert_eq!(s.output_every, 1);
    assert_eq!(s.corrector_steps, 2);
    assert_eq!(cq.output["save_green_components"].as_bool(), Some(false));
    // bad configurations: each one is rejected with its own message
    let bad = |txt: &str, msg: &str| {
        let e = load_config(&write_file(&dir, "bad.toml", txt), "quick")
            .err()
            .unwrap_or_else(|| panic!("must be rejected: {msg}"));
        assert!(e.contains(msg), "{e}");
    };
    bad(
        &P5EX_BASE.replace("solve_order = 3", "solve_order = 6"),
        "[contour] solve_order must be in 1:5, got 6",
    );
    bad(
        &P5EX_BASE.replace("solve_order = 3", "solve_order = 0"),
        "[contour] solve_order must be in 1:5, got 0",
    );
    bad(
        &P5EX_BASE.replace("U = 1.0", "U = 1.0\nV = 2.0"),
        "unknown key `V` in [model]",
    );
    bad(
        &P5EX_BASE.replace("U = 1.0\n", ""),
        "missing key `U` in [model]",
    );
    bad(
        &P5EX_BASE.replace("U = 1.0", "U = nan"),
        "[model] U must be finite",
    );
    bad(
        &P5EX_BASE.replace("h = 0.05", "h = inf"),
        "[contour] h must be finite",
    );
    bad(
        &format!("{P5EX_BASE}\n[extra]\nx = 1\n"),
        "unknown section [extra]",
    );
    bad(
        &P5EX_BASE.replace("[profile.release]\n", ""),
        "missing [profile.release]",
    );
    bad(
        &P5EX_BASE.replace("contour = { nt = 4 }", "contour = { nq = 4 }"),
        "unknown key `nq` in [contour]",
    );
    // nt < solve_order through the quick override
    bad(
        &P5EX_BASE.replace("contour = { nt = 4 }", "contour = { nt = 2 }"),
        "[contour] nt must be >= solve_order",
    );
    bad(
        &P5EX_BASE.replace("prefix = \"ex\"", "prefix = \"ex.h5\""),
        "[output] bad prefix `ex.h5`",
    );
    bad(
        &P5EX_BASE.replace("ntau = 20", "ntau = 20.5"),
        "[contour] ntau must be an integer",
    );
    assert_eq!(
        load_config(&p, "fast").err().as_deref(),
        Some("profile must be quick or release, got fast")
    );
}

#[test]
fn config_time_dependent_parameters() {
    let dir = tmpdir("drive");
    let txt = format!(
        "{P5EX_BASE}\n[drive.J]\nmode = \"constant\"\nvalue = 0.5\n\n[drive.g]\nmode = \"file\"\npath = \"g.dat\"\n"
    );
    let p = write_file(&dir, "drive.toml", &txt);
    // nt = 4 (quick): nt + 2 = 6 values, the first is reference tstp = -1
    write_file(&dir, "g.dat", "# comment\n1.0 2.0\n3.0\n4.0 5.0 6.0\n");
    let cfg =
        load_example_config(&p, "quick", &["U", "Nsites"], &[], &["J", "g"], &["J", "g"]).unwrap();
    let j = load_tvector(&cfg, "J").unwrap();
    for i in MATSUBARA..=4 {
        assert_eq!(j.block(i)[0], Complex::new(0.5, 0.0));
    }
    let g = load_tvector(&cfg, "g").unwrap();
    assert_eq!(g.block(MATSUBARA)[0], Complex::new(1.0, 0.0));
    for i in 0..=4i64 {
        assert_eq!(g.block(i)[0], Complex::new((i + 2) as f64, 0.0));
    }
    // one value short
    write_file(&dir, "g.dat", "1 2 3 4 5\n");
    let e = load_tvector(&cfg, "g").err().unwrap();
    assert!(
        e.ends_with(&format!(
            "[drive.g] {dir}/g.dat must hold nt + 2 = 6 values, got 5"
        )),
        "{e}"
    );
    // relative paths resolve from the TOML directory
    let sub = format!("{dir}/sub");
    create_dir_all(&sub).unwrap();
    write_file(&sub, "g.dat", "1 2 3 4 5 6\n");
    let p2 = write_file(&sub, "drive.toml", &txt);
    let cfg2 = load_example_config(
        &p2,
        "quick",
        &["U", "Nsites"],
        &[],
        &["J", "g"],
        &["J", "g"],
    )
    .unwrap();
    let g2 = load_tvector(&cfg2, "g").unwrap();
    assert_eq!(g2.block(4)[0], Complex::new(6.0, 0.0));
    // unknown drive and bad mode
    let e = load_example_config(&p, "quick", &["U", "Nsites"], &[], &["J"], &["J"])
        .err()
        .unwrap();
    assert!(e.ends_with("unknown drive `g`"), "{e}");
    let bm = write_file(
        &dir,
        "bm.toml",
        &txt.replace("mode = \"constant\"", "mode = \"ramp\""),
    );
    let e = load_example_config(
        &bm,
        "quick",
        &["U", "Nsites"],
        &[],
        &["J", "g"],
        &["J", "g"],
    )
    .err()
    .unwrap();
    assert!(
        e.ends_with("[drive.J] mode must be constant, file, or sin2"),
        "{e}"
    );
    // the sin2 pulse
    let txt2 = format!("{P5EX_BASE}\n[drive.p]\nmode = \"sin2\"\namplitude = 2.0\nend = 0.1\n");
    let p3 = write_file(&dir, "sin2.toml", &txt2);
    let cfg3 = load_example_config(&p3, "quick", &["U", "Nsites"], &[], &["p"], &["p"]).unwrap();
    let v = load_tvector(&cfg3, "p").unwrap();
    assert_eq!(v.block(MATSUBARA)[0], Complex::ZERO);
    assert_eq!(v.block(0)[0], Complex::ZERO); // t = 0
    // h = 0.05, tend = 0.1: only t = 0.05 is inside the pulse
    let want = 2.0 * (0.05 * PI / 0.1).sin() * (0.05 * PI / 0.1).sin();
    assert_eq!(v.block(1)[0], Complex::new(want, 0.0));
}

#[test]
fn config_deterministic_text_output() {
    let dir = tmpdir("output");
    let a = format!("{dir}/a.dat");
    let b = format!("{dir}/b.dat");
    let rows = vec![vec![0.0, 0.1, 1.0 / 3.0], vec![0.05, -2.5e-17, PI]];
    write_table(&a, &["t", "x", "y"], &rows).unwrap();
    write_table(&b, &["t", "x", "y"], &rows).unwrap();
    assert_eq!(read(&a).unwrap(), read(&b).unwrap());
    let lines: Vec<String> = read_to_string(&a)
        .unwrap()
        .lines()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(lines[0], "# 1:t 2:x 3:y");
    let parsed: Vec<f64> = lines[2]
        .split_whitespace()
        .map(|w| w.parse().unwrap())
        .collect();
    assert_eq!(parsed, rows[1]);
    // a failing row leaves no partial file
    let c = format!("{dir}/c.dat");
    let nan = "non-finite value in the output";
    assert_eq!(
        write_table(&c, &["x", "y"], &[vec![1.0, 2.0], vec![f64::NAN, 0.0]])
            .err()
            .as_deref(),
        Some(nan)
    );
    assert!(!Path::new(&c).exists());
    assert_eq!(
        write_table(&c, &["x"], &[vec![f64::NAN]]).err().as_deref(),
        Some(nan)
    );
    assert!(!Path::new(&c).exists());
    // no temporary leftovers
    let names: Vec<String> = read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    assert!(!names.iter().any(|f| f.starts_with(".tmp_")));
    // Green's function components
    let g = format!("{dir}/g_green.dat");
    write_green_components(
        &g,
        &[
            GreenRow {
                component: "mat",
                i: 0,
                j: -1,
                a: 0,
                b: 0,
                value: Complex::new(0.5, -0.25),
            },
            GreenRow {
                component: "les",
                i: 1,
                j: 3,
                a: 0,
                b: 0,
                value: Complex::new(1e-20, 2.0),
            },
        ],
    )
    .unwrap();
    let gt = read_to_string(&g).unwrap();
    let gl: Vec<&str> = gt.lines().collect();
    assert_eq!(gl[0], "# component i j a b re im");
    let f1: Vec<&str> = gl[1].split_whitespace().collect();
    assert_eq!(&f1[..5], &["mat", "0", "-1", "0", "0"]);
    let f2: Vec<&str> = gl[2].split_whitespace().collect();
    assert_eq!(f2[6].parse::<f64>().unwrap(), 2.0);
}

#[test]
fn config_fmt_e12_matches_c_printout() {
    // Values and their C printf("%.12e") outputs (gcc probe)
    assert_eq!(fmt_e12(0.0), "0.000000000000e+00");
    assert_eq!(fmt_e12(-0.0), "-0.000000000000e+00");
    assert_eq!(fmt_e12(0.5), "5.000000000000e-01");
    assert_eq!(fmt_e12(1.0 / 3.0), "3.333333333333e-01");
    assert_eq!(fmt_e12(1.0), "1.000000000000e+00");
    assert_eq!(fmt_e12(-2.5), "-2.500000000000e+00");
    // one-digit positive exponents: a former defect wrote e10 for e+01 here
    assert_eq!(fmt_e12(10.0), "1.000000000000e+01");
    assert_eq!(fmt_e12(16.7946375318295), "1.679463753183e+01");
    assert_eq!(fmt_e12(123_456.789), "1.234567890000e+05");
    assert_eq!(fmt_e12(9.99e9), "9.990000000000e+09");
    assert_eq!(fmt_e12(1.0e10), "1.000000000000e+10");
    assert_eq!(fmt_e12(6.02e23), "6.020000000000e+23");
    assert_eq!(fmt_e12(-16.79), "-1.679000000000e+01");
    assert_eq!(fmt_e12(0.1), "1.000000000000e-01");
    assert_eq!(fmt_e12(1.0e-7), "1.000000000000e-07");
    assert_eq!(fmt_e12(5.0e-324), "4.940656458412e-324");
    assert_eq!(fmt_e12(1.7976931348623157e308), "1.797693134862e+308");
    assert_eq!(fmt_e12(1.0e100), "1.000000000000e+100");
    assert_eq!(fmt_e12(PI), "3.141592653590e+00");
    assert_eq!(fmt_e12(4.9e-320), "4.900143075453e-320");
    // the non-finite values keep the spelling of Rust's `{:e}`
    assert_eq!(fmt_e12(f64::NAN), "NaN");
    assert_eq!(fmt_e12(f64::INFINITY), "inf");
    assert_eq!(fmt_e12(f64::NEG_INFINITY), "-inf");
}

#[test]
fn config_three_stage_loop() {
    // Matsubara: converged after the error drops below tol
    let errs = [1.0, 0.1, 1e-9, 1e-12];
    let r = iterate_matsubara(|i| errs[i as usize], 3, 1e-8, |_| {}).unwrap();
    assert_eq!(r.0, 3);
    let e = iterate_matsubara(|_| 1.0, 2, 1e-8, |_| {}).err().unwrap();
    assert_eq!((e.stage, e.iterations, e.err), ("matsubara", 3, 1.0));
    // min_iterations = 0 exits after the first iteration
    let mut n = 0;
    let r = iterate_bootstrap(
        |_| {
            n += 1;
            0.0
        },
        5,
        1e-8,
        0,
        |_| {},
    )
    .unwrap();
    assert_eq!(n, 1);
    assert_eq!(r.0, 1);
    // min_iterations = 3 does not exit earlier
    n = 0;
    let r = iterate_bootstrap(
        |_| {
            n += 1;
            0.0
        },
        5,
        1e-8,
        3,
        |_| {},
    )
    .unwrap();
    assert_eq!(n, 4);
    assert_eq!(r.0, 4);
    let e = iterate_bootstrap(|_| 1.0, 2, 1e-8, 0, |_| {})
        .err()
        .unwrap();
    assert_eq!((e.stage, e.iterations, e.err), ("bootstrap", 3, 1.0));
    // propagation: predictor once, then the correctors
    let seq = RefCell::new(Vec::new());
    propagate_timesteps(
        |n| seq.borrow_mut().push(format!("p{n}")),
        |n, i| seq.borrow_mut().push(format!("c{n}i{i}")),
        5,
        6,
        2,
        0.1,
        |_| {},
    );
    assert_eq!(*seq.borrow(), ["p5", "c5i0", "c5i1", "p6", "c6i0", "c6i1"]);
    // command line
    let a = parse_example_args(&[
        "x.toml".to_string(),
        "--profile".to_string(),
        "release".to_string(),
        "--validate-only".to_string(),
    ])
    .unwrap();
    assert_eq!(a.profile, "release");
    assert!(a.validate_only);
    assert_eq!(
        parse_example_args(&["x.toml".to_string()]).unwrap().profile,
        "quick"
    );
    assert_eq!(
        parse_example_args(&["x.toml".to_string(), "--bogus".to_string()])
            .err()
            .as_deref(),
        Some("unknown argument `--bogus`")
    );
}

/// Every example TOML parses; the configurations load with both profiles
/// and the quick/release overrides merge correctly.
#[test]
fn config_all_tutor_tomls() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/examples");
    let mut all = Vec::new();
    for entry in walk_dir(Path::new(root)) {
        let f = entry.to_string_lossy().to_string();
        if f.ends_with(".toml") {
            all.push(f);
        }
    }
    all.sort();
    assert!(!all.is_empty(), "no example TOML file under {root}");
    // the parser accepts every file
    for f in &all {
        parse_toml_file(f).unwrap_or_else(|e| panic!("{f}: {e}"));
    }
    // the example configurations load through the config layer with the
    // model keys taken from the file itself
    let p5: Vec<String> = all
        .iter()
        .filter(|f| {
            f.contains("/hubbard/chain.toml")
                || f.contains("falicov_kimball")
                || f.contains("/holstein/bethe_")
                || f.contains("/holstein/impurity_")
        })
        .cloned()
        .collect();
    assert!(!p5.is_empty());
    for f in &p5 {
        let raw = parse_toml_file(f).unwrap();
        let model_keys: Vec<&str> = raw["model"]
            .as_table()
            .unwrap()
            .keys()
            .map(|k| k.as_str())
            .collect();
        let drive_keys: Vec<&str> = raw
            .get("drive")
            .and_then(|d| d.as_table())
            .map(|t| t.keys().map(|k| k.as_str()).collect())
            .unwrap_or_default();
        for profile in ["quick", "release"] {
            load_example_config(f, profile, &[], &model_keys, &drive_keys, &drive_keys)
                .unwrap_or_else(|e| panic!("{f} ({profile}): {e}"));
        }
    }
    // quick/release merge semantics of the chain configuration
    let hc = format!("{root}/hubbard/chain.toml");
    let cq = load_example_config(
        &hc,
        "quick",
        &[],
        &[
            "Nsites", "HoppingT", "HubbardU", "MuChem", "RampSite", "RampW0",
        ],
        &[],
        &[],
    )
    .unwrap();
    let cr = load_example_config(
        &hc,
        "release",
        &[],
        &[
            "Nsites", "HoppingT", "HubbardU", "MuChem", "RampSite", "RampW0",
        ],
        &[],
        &[],
    )
    .unwrap();
    let q = contour_params(&cq).unwrap();
    let r = contour_params(&cr).unwrap();
    assert_eq!((q.nt, q.ntau, q.k), (10, 40, 3));
    assert_eq!((r.nt, r.ntau, r.k), (399, 400, 5));
}
