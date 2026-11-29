//
// Project : SuDi (苏堤)
// File    : src/types/steady.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the steady-state types
//

//!
//! *Remarks* : *Steady-State Grid*
//!
//! The steady-state functions depend on the relative time ``t`` only.
//! They are stored on a periodic grid of `Nft` points. The mode `m` (0-based)
//! corresponds to the time ``t_m = m h`` for ``m < N_{ft}/2``
//! and ``t_m = (m - N_{ft}) h`` otherwise, and to the frequency ``\omega_m``
//! with ``\Delta\omega = \pi/((N_{ft}/2) h) = 2\pi/(N_{ft} h)``.
//!
//! The storage layout of the steady-state functions is `(size1, size2, Nft)`,
//! with the mode running slowest, so that the orbital matrix of every mode is
//! contiguous and the Fourier transforms run along the last dimension.
//!

use std::f64::consts::PI;

use crate::complex::Complex;

/// Domain of the steady-state data.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FftDomain {
    /// Time domain.
    Time,

    /// Frequency domain.
    Freq,
}

/// Grid of the steady-state functions. It is an
/// immutable value and not a contour function.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SteadyGrid {
    /// Number of the grid points, an even number >= 4.
    pub nft: i64,

    /// Time step.
    pub h: f64,

    /// Frequency step, `pi / ((Nft/2) h)`.
    pub dw: f64,
}

impl SteadyGrid {
    /// Constructor with the frequency step `pi / ((Nft/2) h)`.
    ///
    /// `nft` is the number of grid points.
    pub fn new(nft: i64, h: f64) -> SteadyGrid {
        assert!(h > 0.0, "h must be positive, got {h}");
        SteadyGrid::new_full(nft, h, PI / ((nft / 2) as f64 * h))
    }

    /// Constructor with all three fields.
    ///
    /// `nft` is the number of grid points, `h` the time step and `dw` the
    /// frequency step.
    pub fn new_full(nft: i64, h: f64, dw: f64) -> SteadyGrid {
        assert!(
            nft >= 4 && nft % 2 == 0,
            "Nft must be an even number >= 4, got {nft}"
        );
        assert!(h > 0.0, "h must be positive, got {h}");
        assert!(dw > 0.0, "dw must be positive, got {dw}");
        SteadyGrid { nft, h, dw }
    }

    /// A new grid with the time step `h`, the frequency step is updated
    /// accordingly.
    pub fn set_h(&self, h: f64) -> SteadyGrid {
        assert!(h > 0.0, "h must be positive, got {h}");
        SteadyGrid::new_full(self.nft, h, PI / ((self.nft / 2) as f64 * h))
    }

    /// A new grid with the frequency step `dw`, the time step is
    /// updated accordingly.
    pub fn set_dw(&self, dw: f64) -> SteadyGrid {
        assert!(dw > 0.0, "dw must be positive, got {dw}");
        SteadyGrid::new_full(self.nft, PI / ((self.nft / 2) as f64 * dw), dw)
    }

    /// Relative time of the storage mode `m` (0-based, `0 <= m < Nft`).
    /// The second half of the grid represents the negative times.
    pub fn time_at(&self, m: i64) -> f64 {
        assert!(
            (0..self.nft).contains(&m),
            "time_at: mode {m} out of 0..{}",
            self.nft
        );
        self.time_mode(m)
    }

    /// Frequency of the storage mode `m` (0-based). The second half of
    /// the grid represents the negative frequencies.
    pub fn freq_at(&self, m: i64) -> f64 {
        assert!(
            (0..self.nft).contains(&m),
            "freq_at: mode {m} out of 0..{}",
            self.nft
        );
        self.freq_mode(m)
    }

    /// Relative time of the signed mode `m` (0-based, periodic).
    pub(crate) fn time_mode(&self, m: i64) -> f64 {
        let n = m.rem_euclid(self.nft);
        if n < self.nft / 2 {
            n as f64 * self.h
        } else {
            (n - self.nft) as f64 * self.h
        }
    }

    /// Frequency of the signed mode `m` (0-based, periodic).
    pub(crate) fn freq_mode(&self, m: i64) -> f64 {
        let n = m.rem_euclid(self.nft);
        if n < self.nft / 2 {
            n as f64 * self.dw
        } else {
            (n - self.nft) as f64 * self.dw
        }
    }
}

/// Time and frequency data of a steady-state matrix function on the
/// steady-state grid. A plain numerical storage, not a contour function.
#[derive(Clone)]
pub struct SteadyFunction {
    /// Number of grid points.
    pub nft: i64,

    /// Number of rows of one block.
    pub size1: usize,

    /// Number of columns of one block.
    pub size2: usize,

    /// Time data, the matrix of the mode `m` is `time[m*block..]`.
    pub time: Vec<Complex>,

    /// Frequency data, the matrix of the mode `m` is `freq[m*block..]`.
    pub freq: Vec<Complex>,
}

impl SteadyFunction {
    /// Constructor with zero time and frequency data, `nft` blocks of
    /// `size1 x size1`.
    pub fn new(nft: i64, size1: usize) -> SteadyFunction {
        assert!(nft >= 1, "Nft must be positive, got {nft}");
        assert!(size1 >= 1, "size1 must be positive, got {size1}");
        let block = size1 * size1;
        let total = nft as usize * block;
        SteadyFunction {
            nft,
            size1,
            size2: size1,
            time: vec![Complex::ZERO; total],
            freq: vec![Complex::ZERO; total],
        }
    }

    /// Number of elements of one block.
    fn block_len(&self) -> usize {
        self.size1 * self.size2
    }

    /// The matrix of the mode `m` (0-based) in the domain `dom`.
    pub fn block(&self, dom: FftDomain, m: i64) -> &[Complex] {
        assert!(
            (0..self.nft).contains(&m),
            "mode {m} out of 0..{}",
            self.nft
        );
        let data = if dom == FftDomain::Time {
            &self.time
        } else {
            &self.freq
        };
        let b = self.block_len();
        &data[m as usize * b..(m as usize + 1) * b]
    }

    /// The mutable matrix of the mode `m` in the domain `dom`.
    pub fn block_mut(&mut self, dom: FftDomain, m: i64) -> &mut [Complex] {
        assert!(
            (0..self.nft).contains(&m),
            "mode {m} out of 0..{}",
            self.nft
        );
        let b = self.block_len();
        let data = if dom == FftDomain::Time {
            &mut self.time
        } else {
            &mut self.freq
        };
        &mut data[m as usize * b..(m as usize + 1) * b]
    }

    /// Zero one domain of the data.
    pub(crate) fn zeros_domain(&mut self, dom: FftDomain) {
        let data = if dom == FftDomain::Time {
            &mut self.time
        } else {
            &mut self.freq
        };
        data.fill(Complex::ZERO);
    }
}

/// Hermitian Green's function on the steady-state grid.
/// Only the retarded and the lesser components are stored, both in the
/// time and in the frequency domain. The lesser component at negative
/// times is not reconstructed automatically, the algorithms keep the
/// relation `G^<(-t) = -G^<(t)^dagger` explicitly.
#[derive(Clone)]
pub struct SteadyGreen {
    /// The grid.
    pub grid: SteadyGrid,

    /// Retarded component.
    pub ret: SteadyFunction,

    /// Lesser component.
    pub les: SteadyFunction,
}

impl SteadyGreen {
    /// Constructor with zero values.
    ///
    /// `grid` is the frequency-time grid and `size1` the block size.
    pub fn new(grid: SteadyGrid, size1: usize) -> SteadyGreen {
        let ret = SteadyFunction::new(grid.nft, size1);
        let les = SteadyFunction::new(grid.nft, size1);
        SteadyGreen { grid, ret, les }
    }

    /// Same grid and matrix sizes.
    pub(crate) fn is_compatible(&self, other: &SteadyGreen) -> bool {
        self.grid == other.grid
            && self.ret.size1 == other.ret.size1
            && self.ret.size2 == other.ret.size2
            && self.ret.nft == other.ret.nft
    }

    /// A copy of the retarded matrix at the mode `m`.
    ///
    /// `dom` is the domain of the modes.
    pub fn get_ret(&self, m: i64, dom: FftDomain) -> Vec<Complex> {
        self.ret.block(dom, m).to_vec()
    }

    /// A copy of the lesser matrix at the mode `m`.
    ///
    /// `dom` is the domain of the modes.
    pub fn get_les(&self, m: i64, dom: FftDomain) -> Vec<Complex> {
        self.les.block(dom, m).to_vec()
    }

    /// Copy the matrix `M` to the retarded component at the mode `m`.
    ///
    /// `dom` is the domain of the modes and `mm` the source matrix.
    pub fn set_ret(&mut self, m: i64, dom: FftDomain, mm: &[Complex]) {
        self.ret.block_mut(dom, m).copy_from_slice(mm);
    }

    /// Copy the matrix `M` to the lesser component at the mode `m`.
    ///
    /// `dom` is the domain of the modes and `mm` the source matrix.
    pub fn set_les(&mut self, m: i64, dom: FftDomain, mm: &[Complex]) {
        self.les.block_mut(dom, m).copy_from_slice(mm);
    }

    /// Zero one domain of both components.
    pub(crate) fn zeros_domain(&mut self, dom: FftDomain) {
        self.ret.zeros_domain(dom);
        self.les.zeros_domain(dom);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::FRAC_PI_2;

    /// Times and frequencies of the storage modes follow the grid steps, also
    /// after `set_h` and `set_dw`.
    #[test]
    fn steady_grid_time_freq_mapping() {
        let (nt, h1, h2, dw2) = (1000i64, 0.1f64, 0.01, 0.1);
        let g = SteadyGrid::new(nt, h1);
        assert!(g.h == h1 && g.nft == nt);
        assert!((g.dw - PI / ((nt / 2) as f64 * h1)).abs() < 1e-10);
        // every grid: the first half of the modes runs forward, the second
        // half holds the negative ones, with the step derived from the
        // setting (not read back from the object)
        let expect = |m: i64, s: f64| (if m < nt / 2 { m } else { m - nt }) as f64 * s;
        // grid, (time step, frequency step)
        let dw1 = PI / ((nt / 2) as f64 * h1);
        for (gg, (hs, fs)) in [
            (g, (h1, dw1)),
            (g.set_h(h2), (h2, PI / ((nt / 2) as f64 * h2))),
            (g.set_dw(dw2), (PI / ((nt / 2) as f64 * dw2), dw2)),
        ] {
            let mut st = 0.0;
            let mut sf = 0.0;
            for m in 0..nt {
                st += (gg.time_at(m) - expect(m, hs)).abs();
                sf += (gg.freq_at(m) - expect(m, fs)).abs();
            }
            assert!((st / nt as f64) < 1e-10, "time step {hs}");
            assert!((sf / nt as f64) < 1e-10, "frequency step {fs}");
        }
        assert!(g.set_h(h2).h == h2);
        assert!(g.set_dw(dw2).dw == dw2);
        assert!((g.set_dw(dw2).h - PI / ((nt / 2) as f64 * dw2)).abs() < 1e-14);
        // storage modes
        let g = SteadyGrid::new(16, 0.25);
        assert!((g.dw - FRAC_PI_2).abs() < 1e-12);
        assert_eq!(g.time_at(0), 0.0);
        assert_eq!(g.time_at(7), 7.0 * 0.25);
        assert_eq!(g.time_at(8), -8.0 * 0.25);
        assert_eq!(g.time_at(15), -0.25);
        assert_eq!(g.freq_at(8), -8.0 * g.dw);
    }

    /// The time and frequency data hold `nft` blocks of `size1 x size2`.
    #[test]
    fn steady_function_layout() {
        let a = SteadyFunction::new(16, 2);
        assert!(a.nft == 16 && a.size1 == 2 && a.size2 == 2);
        assert_eq!(a.time.len(), 2 * 2 * 16);
        assert_eq!(a.freq.len(), 2 * 2 * 16);
    }

    /// A block slice spans the orbital block of the mode and aliases the
    /// storage.
    #[test]
    fn steady_function_block_slices() {
        let mut a = SteadyFunction::new(4, 2);
        // the block slices span the 2x2 orbital block and alias the storage
        assert_eq!(a.block(FftDomain::Time, 3).len(), 4);
        assert_eq!(a.block(FftDomain::Freq, 0).len(), 4);
        a.block_mut(FftDomain::Time, 0)
            .copy_from_slice(&[Complex::ONE; 4]);
        assert!(a.time[..4].iter().all(|z| *z == Complex::ONE));
        assert_eq!(a.block(FftDomain::Time, 0)[3], Complex::ONE);
    }

    /// A negative mode index is rejected.
    #[test]
    #[should_panic(expected = "freq_at: mode -1 out of 0..16")]
    fn rejects_negative_freq_index() {
        let _ = SteadyGrid::new(16, 0.25).freq_at(-1);
    }

    /// A time index out of range is rejected.
    #[test]
    #[should_panic(expected = "time_at: mode 16 out of 0..16")]
    fn rejects_time_index_out_of_range() {
        let _ = SteadyGrid::new(16, 0.25).time_at(16);
    }

    /// An odd number of grid points is rejected.
    #[test]
    #[should_panic(expected = "Nft must be an even number >= 4, got 15")]
    fn rejects_odd_size() {
        let _ = SteadyGrid::new(15, 0.1);
    }

    /// A number of grid points below 4 is rejected.
    #[test]
    #[should_panic(expected = "Nft must be an even number >= 4, got 2")]
    fn rejects_size_below_minimum() {
        let _ = SteadyGrid::new(2, 0.1);
    }

    /// A zero time step is rejected.
    #[test]
    #[should_panic(expected = "h must be positive, got 0")]
    fn rejects_zero_step() {
        let _ = SteadyGrid::new(16, 0.0);
    }

    /// A negative time step is rejected.
    #[test]
    #[should_panic(expected = "h must be positive, got -1")]
    fn rejects_negative_step() {
        let _ = SteadyGrid::new(16, 0.25).set_h(-1.0);
    }

    /// A zero frequency step is rejected.
    #[test]
    #[should_panic(expected = "dw must be positive, got 0")]
    fn rejects_zero_freq_step() {
        let _ = SteadyGrid::new(16, 0.25).set_dw(0.0);
    }

    /// A mode index out of range is rejected.
    #[test]
    #[should_panic(expected = "out of 0..")]
    fn rejects_mode_out_of_range() {
        let a = SteadyFunction::new(4, 2);
        let _ = a.block(FftDomain::Time, 4);
    }
}
