// Project : KadanoffBaym
// File    : examples/util/config.rs
// Purpose : example configuration: TOML profiles and the
//           contour/solver parameter loading
//
// Layout: the accepted TOML surface and the types, the table merge of
// one profile level, the loader (base tables, both profiles, the
// selected profile, then the required-key checks), the validated
// parameters, the time-dependent drive, and the command line.
//

use std::collections::BTreeMap;
use std::path::Path;

use std::f64::consts::PI;

use std::fs::{canonicalize, read_to_string};

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::TimeFunction;

use kadanoffbaym::types::MATSUBARA;

use super::toml::TomlValue;

use super::toml::parse_toml_file;

// ------------------------------------------------------------------
// the accepted TOML surface and the types
// ------------------------------------------------------------------

// the key lists document the accepted TOML surface; not every binary
// uses them
pub const EXAMPLE_SECTIONS: [&str; 6] =
    ["contour", "solver", "model", "drive", "output", "profile"];
pub const EXAMPLE_CONTOUR_KEYS: [&str; 5] = ["nt", "ntau", "h", "beta", "solve_order"];
pub const EXAMPLE_SOLVER_KEYS: [&str; 5] = [
    "mats_max_iter",
    "mats_max_error",
    "bootstrap_max_iter",
    "bootstrap_max_error",
    "corrector_steps",
];
pub const EXAMPLE_SOLVER_OPTIONAL: [&str; 1] = ["output_every"];
pub const EXAMPLE_OUTPUT_KEYS: [&str; 3] = ["dir", "prefix", "save_green_components"];
pub const EXAMPLE_PROFILES: [&str; 2] = ["quick", "release"];
pub const DRIVE_KEYS: [&str; 5] = ["mode", "value", "path", "amplitude", "end"];

/// Validated configuration of an example.
#[derive(Clone, Debug)]
pub struct ExampleConfig {
    pub path: String,
    pub dir: String,
    pub profile: String,
    pub contour: BTreeMap<String, TomlValue>,
    pub solver: BTreeMap<String, TomlValue>,
    pub model: BTreeMap<String, TomlValue>,
    pub drive: BTreeMap<String, BTreeMap<String, TomlValue>>,
    pub output: BTreeMap<String, TomlValue>,
}

/// Parsed command line of an example entry.
#[derive(Clone, Debug)]
pub struct ExampleArgs {
    pub cfgfile: String,
    pub profile: String,
    pub validate_only: bool,
}

/// Contour parameters (the reference `nt`/`ntau` are my library counts).
#[derive(Clone, Copy, Debug)]
pub struct ContourParams {
    pub nt: i64,
    pub ntau: i64,
    pub h: f64,
    pub beta: f64,
    pub k: i64,
}

/// Solver parameters.
#[derive(Clone, Copy, Debug)]
pub struct SolverParams {
    pub mats_max_iter: i64,
    pub mats_max_error: f64,
    pub bootstrap_max_iter: i64,
    pub bootstrap_max_error: f64,
    pub corrector_steps: i64,
    pub output_every: i64,
}

// ------------------------------------------------------------------
// the table merge of one profile level
// ------------------------------------------------------------------

fn check_value(v: &TomlValue) -> Result<(), String> {
    match v {
        TomlValue::Int(_) | TomlValue::Float(_) => {
            if let Some(x) = v.as_f64()
                && !x.is_finite()
            {
                return Err("must be finite".to_string());
            }
            Ok(())
        }
        TomlValue::Array(items) => {
            for x in items {
                check_value(x)?;
            }
            Ok(())
        }
        TomlValue::Str(_) | TomlValue::Bool(_) => Ok(()),
        TomlValue::Table(_) => Err("unsupported type".to_string()),
    }
}

fn merge_table(
    dst: &mut BTreeMap<String, TomlValue>,
    src: &BTreeMap<String, TomlValue>,
    sec: &str,
    allowed: &[&str],
    path: &str,
) -> Result<(), String> {
    for (k, v) in src {
        if !allowed.contains(&k.as_str()) {
            return Err(format!("{path}: unknown key `{k}` in [{sec}]"));
        }
        check_value(v).map_err(|e| format!("{path}: [{sec}] {k} {e}"))?;
        dst.insert(k.clone(), v.clone());
    }
    Ok(())
}

fn merge_drive(
    dst: &mut BTreeMap<String, BTreeMap<String, TomlValue>>,
    src: &BTreeMap<String, TomlValue>,
    allowed: &[&str],
    path: &str,
) -> Result<(), String> {
    for (name, t) in src {
        if !allowed.contains(&name.as_str()) {
            return Err(format!("{path}: unknown drive `{name}`"));
        }
        let table = t
            .as_table()
            .ok_or_else(|| format!("{path}: [drive.{name}] must be a table"))?;
        let mut d = BTreeMap::new();
        merge_drive_table(&mut d, table, path, name)?;
        dst.insert(name.clone(), d);
    }
    Ok(())
}

fn merge_drive_table(
    d: &mut BTreeMap<String, TomlValue>,
    t: &BTreeMap<String, TomlValue>,
    path: &str,
    name: &str,
) -> Result<(), String> {
    for (k, v) in t {
        if !DRIVE_KEYS.contains(&k.as_str()) {
            return Err(format!("{path}: unknown key `{k}` in [drive.{name}]"));
        }
        check_value(v).map_err(|e| format!("{path}: [drive.{name}] {k} {e}"))?;
        d.insert(k.clone(), v.clone());
    }
    let mode = d.get("mode").and_then(|v| v.as_str()).unwrap_or("");
    match mode {
        "constant" => {
            let ok =
                d.get("value").map(|v| v.is_real()).unwrap_or(false) && !d.contains_key("path");
            if !ok {
                return Err(format!(
                    "{path}: [drive.{name}] constant mode needs a numeric `value`"
                ));
            }
        }
        "file" => {
            let ok = d.get("path").map(|v| v.as_str().is_some()).unwrap_or(false)
                && !d.contains_key("value");
            if !ok {
                return Err(format!("{path}: [drive.{name}] file mode needs a `path`"));
            }
        }
        "sin2" => {
            let ok = d.get("amplitude").map(|v| v.is_real()).unwrap_or(false)
                && d.get("end")
                    .map(|v| v.as_f64().map(|e| e > 0.0).unwrap_or(false))
                    .unwrap_or(false);
            if !ok {
                return Err(format!(
                    "{path}: [drive.{name}] sin2 mode needs a numeric `amplitude` and a positive `end`"
                ));
            }
        }
        _ => {
            return Err(format!(
                "{path}: [drive.{name}] mode must be constant, file, or sin2"
            ));
        }
    }
    Ok(())
}

fn get_table<'a>(
    root: &'a BTreeMap<String, TomlValue>,
    key: &str,
) -> Option<&'a BTreeMap<String, TomlValue>> {
    root.get(key).and_then(|v| v.as_table())
}

// ------------------------------------------------------------------
// the loader
// ------------------------------------------------------------------

/// The merged tables of a configuration: the base tables overridden by
/// the tables of one profile.
#[derive(Default)]
struct Sections {
    contour: BTreeMap<String, TomlValue>,
    solver: BTreeMap<String, TomlValue>,
    model: BTreeMap<String, TomlValue>,
    output: BTreeMap<String, TomlValue>,
    drive: BTreeMap<String, BTreeMap<String, TomlValue>>,
}

impl Sections {
    /// Merge one level of tables (the base tables or the overrides of
    /// one profile) on top of `self`.
    fn apply(
        &mut self,
        tables: &BTreeMap<String, TomlValue>,
        model_keys: &[&str],
        drives: &[&str],
        path: &str,
    ) -> Result<(), String> {
        for (sec, v) in tables {
            let table = v
                .as_table()
                .ok_or_else(|| format!("{path}: [{sec}] must be a table"))?;
            match sec.as_str() {
                "drive" => merge_drive(&mut self.drive, table, drives, path)?,
                "contour" => {
                    merge_table(&mut self.contour, table, sec, &EXAMPLE_CONTOUR_KEYS, path)?
                }
                "solver" => {
                    let mut allowed = EXAMPLE_SOLVER_KEYS.to_vec();
                    allowed.extend_from_slice(&EXAMPLE_SOLVER_OPTIONAL);
                    merge_table(&mut self.solver, table, sec, &allowed, path)?
                }
                "model" => merge_table(&mut self.model, table, sec, model_keys, path)?,
                "output" => merge_table(&mut self.output, table, sec, &EXAMPLE_OUTPUT_KEYS, path)?,
                _ => return Err(format!("{path}: unknown section [{sec}] in the profile")),
            }
        }
        Ok(())
    }
}

/// Read and validate the TOML file and merge the profile overrides (the
/// `load_example_config`).
pub fn load_example_config(
    path: &str,
    profile: &str,
    model_required: &[&str],
    model_optional: &[&str],
    drives: &[&str],
    drives_required: &[&str],
) -> Result<ExampleConfig, String> {
    if !Path::new(path).is_file() {
        return Err(format!("{path}: no such file"));
    }
    if !EXAMPLE_PROFILES.contains(&profile) {
        return Err(format!("profile must be quick or release, got {profile}"));
    }
    let raw = parse_toml_file(path).map_err(|e| e.to_string())?;
    for k in raw.keys() {
        if !EXAMPLE_SECTIONS.contains(&k.as_str()) {
            return Err(format!("{path}: unknown section [{k}]"));
        }
    }
    let mut model_keys: Vec<&str> = model_required.to_vec();
    model_keys.extend_from_slice(model_optional);
    let mut sections = Sections::default();
    // the base tables (everything but [profile])
    let base: BTreeMap<String, TomlValue> = raw
        .iter()
        .filter(|(k, _)| k.as_str() != "profile")
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    sections.apply(&base, &model_keys, drives, path)?;
    // both profiles must be present and validate
    let prof = match get_table(&raw, "profile") {
        Some(t) => t,
        None => return Err(format!("{path}: missing [profile]")),
    };
    for p in prof.keys() {
        if !EXAMPLE_PROFILES.contains(&p.as_str()) {
            return Err(format!("{path}: unknown profile `{p}`"));
        }
    }
    for p in EXAMPLE_PROFILES {
        let t = prof
            .get(p)
            .and_then(|v| v.as_table())
            .ok_or_else(|| format!("{path}: missing [profile.{p}]"))?;
        Sections::default().apply(t, &model_keys, drives, path)?;
    }
    // the selected profile's overrides
    let selected = prof
        .get(profile)
        .and_then(|v| v.as_table())
        .ok_or_else(|| format!("{path}: missing [profile.{profile}]"))?;
    sections.apply(selected, &model_keys, drives, path)?;
    let cfg = build_config(sections, path, profile, model_required, drives_required)?;
    contour_params(&cfg)?;
    Ok(cfg)
}

/// The required keys and their types, the defaults of the optional
/// keys, the required drives, and the directory of the file.
fn build_config(
    sections: Sections,
    path: &str,
    profile: &str,
    model_required: &[&str],
    drives_required: &[&str],
) -> Result<ExampleConfig, String> {
    let Sections {
        contour,
        mut solver,
        model,
        mut output,
        drive,
    } = sections;
    // required keys
    for (sec, d, keys) in [
        ("contour", &contour, EXAMPLE_CONTOUR_KEYS.as_slice()),
        ("solver", &solver, EXAMPLE_SOLVER_KEYS.as_slice()),
        ("model", &model, model_required),
        ("output", &output, ["dir", "prefix"].as_slice()),
    ] {
        for k in keys {
            if !d.contains_key(*k) {
                return Err(format!("{path}: missing key `{k}` in [{sec}]"));
            }
        }
    }
    for k in ["nt", "ntau", "solve_order"] {
        if contour.get(k).and_then(|v| v.as_i64()).is_none() {
            return Err(format!("{path}: [contour] {k} must be an integer"));
        }
    }
    for k in ["mats_max_iter", "bootstrap_max_iter", "corrector_steps"] {
        if solver.get(k).and_then(|v| v.as_i64()).is_none() {
            return Err(format!("{path}: [solver] {k} must be an integer"));
        }
    }
    solver
        .entry("output_every".to_string())
        .or_insert(TomlValue::Int(1));
    output
        .entry("save_green_components".to_string())
        .or_insert(TomlValue::Bool(false));
    if output
        .get("save_green_components")
        .and_then(|v| v.as_bool())
        .is_none()
    {
        return Err(format!(
            "{path}: [output] save_green_components must be a boolean"
        ));
    }
    let p = output
        .get("prefix")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("{path}: [output] prefix must be a string"))?;
    if p.is_empty() || p.ends_with(".h5") {
        return Err(format!("{path}: [output] bad prefix `{p}`"));
    }
    for d in drives_required {
        if !drive.contains_key(*d) {
            return Err(format!("{path}: missing [drive.{d}]"));
        }
    }
    let dir = Path::new(path)
        .parent()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
    let dir = if dir.is_empty() { ".".to_string() } else { dir };
    Ok(ExampleConfig {
        path: canonicalize(path)
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|_| path.to_string()),
        dir,
        profile: profile.to_string(),
        contour,
        solver,
        model,
        drive,
        output,
    })
}

// ------------------------------------------------------------------
// the validated parameters
// ------------------------------------------------------------------

/// Contour parameters (validated).
pub fn contour_params(cfg: &ExampleConfig) -> Result<ContourParams, String> {
    let nt = cfg.contour["nt"].as_i64().unwrap();
    let ntau = cfg.contour["ntau"].as_i64().unwrap();
    let k = cfg.contour["solve_order"].as_i64().unwrap();
    let h = cfg.contour["h"].as_f64().unwrap();
    let beta = cfg.contour["beta"].as_f64().unwrap();
    if !(1..=5).contains(&k) {
        return Err(format!(
            "{}: [contour] solve_order must be in 1:5, got {k}",
            cfg.path
        ));
    }
    if nt < k {
        return Err(format!("{}: [contour] nt must be >= solve_order", cfg.path));
    }
    if ntau < 2 {
        return Err(format!("{}: [contour] ntau must be >= 2", cfg.path));
    }
    if h <= 0.0 || beta <= 0.0 {
        return Err(format!(
            "{}: [contour] h and beta must be positive",
            cfg.path
        ));
    }
    Ok(ContourParams {
        nt,
        ntau,
        h,
        beta,
        k,
    })
}

/// Solver parameters (validated).
pub fn solver_params(cfg: &ExampleConfig) -> Result<SolverParams, String> {
    let s = &cfg.solver;
    let v = SolverParams {
        mats_max_iter: s["mats_max_iter"].as_i64().unwrap(),
        mats_max_error: s["mats_max_error"].as_f64().unwrap(),
        bootstrap_max_iter: s["bootstrap_max_iter"].as_i64().unwrap(),
        bootstrap_max_error: s["bootstrap_max_error"].as_f64().unwrap(),
        corrector_steps: s["corrector_steps"].as_i64().unwrap(),
        output_every: s["output_every"].as_i64().unwrap(),
    };
    if !(v.mats_max_iter >= 0
        && v.bootstrap_max_iter >= 0
        && v.corrector_steps >= 1
        && v.mats_max_error > 0.0
        && v.bootstrap_max_error > 0.0)
    {
        return Err(format!("{}: [solver] invalid values", cfg.path));
    }
    Ok(v)
}

// ------------------------------------------------------------------
// the time-dependent drive
// ------------------------------------------------------------------

/// Fill the 1x1 single-time function with the drive `[drive.<name>]`
/// (the `load_tvector!`).
pub fn load_tvector(cfg: &ExampleConfig, name: &str) -> Result<TimeFunction, String> {
    let d = cfg
        .drive
        .get(name)
        .ok_or_else(|| format!("{}: missing [drive.{name}]", cfg.path))?;
    let cp = contour_params(cfg)?;
    let ntime = cp.nt + 1; // the KB time points
    let mut f = TimeFunction::new(cp.nt as usize, 1, 1, Complex::ZERO);
    // the values in the reference step order -1, 0, .., nt
    let v: Vec<f64> = match d["mode"].as_str().unwrap() {
        "constant" => tvector_constant(d, ntime),
        "sin2" => tvector_sin2(d, cp.h, ntime),
        _ => tvector_file(d, ntime, name, cfg)?,
    };
    // the reference step -1 is the Matsubara value, the steps 0..nt follow
    f.block_mut(MATSUBARA)[0] = Complex::new(v[0], 0.0);
    for i in 0..=cp.nt {
        f.block_mut(i)[0] = Complex::new(v[(i + 1) as usize], 0.0);
    }
    Ok(f)
}

/// The `constant` drive: the same value on every step.
fn tvector_constant(d: &BTreeMap<String, TomlValue>, ntime: i64) -> Vec<f64> {
    vec![d["value"].as_f64().unwrap(); (ntime + 1) as usize]
}

/// The `sin2` drive: the sin^2 pulse of the reference Holstein demos,
/// evaluated at t = 0, h, .., (ntime - 1) h; the Matsubara point is
/// zero; the multiplication order follows the Python reference.
fn tvector_sin2(d: &BTreeMap<String, TomlValue>, h: f64, ntime: i64) -> Vec<f64> {
    let a = d["amplitude"].as_f64().unwrap();
    let tend = d["end"].as_f64().unwrap();
    let mut v = vec![0.0f64; (ntime + 1) as usize];
    // v[i] (i >= 1) is the real time t = (i - 1) h (KB step i)
    for (i, vi) in v.iter_mut().enumerate().skip(1).take(ntime as usize) {
        let t = (i as i64 - 1) as f64 * h;
        *vi = if t > 0.0 && t < tend {
            a * (t * PI / tend).sin() * (t * PI / tend).sin()
        } else {
            0.0
        };
    }
    v
}

/// The `file` drive: the values in the reference step order read from the
/// file (absolute, or relative to the directory of the configuration).
fn tvector_file(
    d: &BTreeMap<String, TomlValue>,
    ntime: i64,
    name: &str,
    cfg: &ExampleConfig,
) -> Result<Vec<f64>, String> {
    let p = d["path"].as_str().unwrap();
    let full = if Path::new(p).is_absolute() {
        p.to_string()
    } else {
        format!("{}/{}", cfg.dir, p)
    };
    if !Path::new(&full).is_file() {
        return Err(format!("{}: [drive.{name}] no such file {full}", cfg.path));
    }
    let mut v = Vec::new();
    for line in read_to_string(&full)
        .map_err(|e| format!("{}: {full}: {e}", cfg.path))?
        .lines()
    {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        for w in s.split_whitespace() {
            let x: f64 = w
                .parse()
                .map_err(|_| format!("{}: [drive.{name}] bad value `{w}` in {full}", cfg.path))?;
            if !x.is_finite() {
                return Err(format!(
                    "{}: [drive.{name}] bad value `{w}` in {full}",
                    cfg.path
                ));
            }
            v.push(x);
        }
    }
    if v.len() != (ntime + 1) as usize {
        return Err(format!(
            "{}: [drive.{name}] {full} must hold nt + 2 = {} values, got {}",
            cfg.path,
            ntime + 1,
            v.len()
        ));
    }
    Ok(v)
}

// ------------------------------------------------------------------
// the command line
// ------------------------------------------------------------------

/// Parse `<config.toml> [--profile quick|release] [--validate-only]`.
pub fn parse_example_args(args: &[String]) -> Result<ExampleArgs, String> {
    if args.is_empty() {
        return Err("usage: <config.toml> [--profile quick|release] [--validate-only]".to_string());
    }
    let cfgfile = args[0].clone();
    let mut profile = "quick".to_string();
    let mut validate = false;
    let mut i = 1;
    while i < args.len() {
        let a = &args[i];
        if a == "--profile" {
            if i + 1 >= args.len() {
                return Err("--profile needs a value".to_string());
            }
            profile = args[i + 1].clone();
            i += 2;
        } else if let Some(v) = a.strip_prefix("--profile=") {
            profile = v.to_string();
            i += 1;
        } else if a == "--validate-only" {
            validate = true;
            i += 1;
        } else {
            return Err(format!("unknown argument `{a}`"));
        }
    }
    Ok(ExampleArgs {
        cfgfile,
        profile,
        validate_only: validate,
    })
}
