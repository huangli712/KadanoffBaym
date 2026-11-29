// Project : KadanoffBaym
// File    : examples/util/format.rs
// Purpose : the `%.12e` float formatting of the example outputs
//

/// `%.12e` formatting of a float (C style two-digit exponent with sign).
pub fn fmt_e12(x: f64) -> String {
    let s = format!("{x:.12e}");
    // Rust writes e1 where C writes e+01, and e-4 where C writes e-04
    let Some((mant, exp)) = s.split_once('e') else {
        // NaN and the infinities carry no exponent
        return s;
    };
    let e: i32 = exp.parse().expect("{:e} exponent is an integer");
    let esign = if e < 0 { '-' } else { '+' };
    format!("{mant}e{esign}{:02}", e.abs())
}
