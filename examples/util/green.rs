// Project : KadanoffBaym
// File    : examples/util/green.rs
// Purpose : the KB step mapping of the example programs and the
//           Bethe lattice equilibrium
//

use kadanoffbaym::math::BetheDos;
use kadanoffbaym::types::ContourGreen;

use kadanoffbaym::types::MATSUBARA;

use kadanoffbaym::equilibrium::from_dos_mat;

// ------------------------------------------------------------------
// KB step mapping
// ------------------------------------------------------------------

/// Map a KB step number (0 = Matsubara) to the library step.
pub fn matsubara_step(n: i64) -> i64 {
    if n == 0 { MATSUBARA } else { n - 1 }
}

// ------------------------------------------------------------------
// Bethe lattice equilibrium
// ------------------------------------------------------------------

/// The noninteracting equilibrium Green's function of the Bethe lattice
/// of half width 2 at `mu = 0` (the reference `from_dos_mat_bethe!`, `V = 1`
/// and `E0 = 0`), on the whole contour of `g` at the inverse temperature
/// `beta`.
pub fn bethe_lattice_equilibrium(g: &mut ContourGreen, beta: f64) {
    let rho = BetheDos::new(-2.0, 2.0);
    from_dos_mat(
        g,
        &|eps: f64| rho.at(eps),
        rho.lo,
        rho.hi,
        beta,
        0.0,
        100,
        20,
    );
}
