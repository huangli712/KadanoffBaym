//
// Project : SuDi (苏堤)
// File    : src/weights/backward.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : backward differentiation (BDF) weight calculator
//

/// Backward differentiation weights `Wb[j] = -Wi[a=1][j]` of order `k` from the
/// interpolation weights `wi`, length `k + 1`.
pub(super) fn calc_backward_differentiation(k: i64, wi: &[f64]) -> Vec<f64> {
    let n = (k + 1) as usize;
    assert_eq!(wi.len(), n * n);
    (0..n).map(|j| -wi[n + j]).collect()
}
