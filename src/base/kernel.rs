//
// Project : SuDi (苏堤)
// File    : src/base/kernel.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : retarded kernel blocks shared by the Dyson and VIE2 start-up
//

use crate::complex::Complex;
use crate::types::ContourGreen;

use crate::types::adjoint_block_into;

/// Return `(K^R(n, l), sign)` for 0-based indices: for `n >= l` the
/// stored block `K^R(n, l)` with the sign `1`, otherwise the adjoint of
/// the block `Kcc^R(l, n)` with the sign `-1`. `kcc` is the
/// hermitian-conjugate partner container of `k`: the Dyson start-up
/// passes the self-energy twice, the VIE2 start-up `F` and `Fcc`.
pub(crate) fn kernel_ret(
    k: &ContourGreen,
    kcc: &ContourGreen,
    n: i64,
    l: i64,
) -> (Vec<Complex>, f64) {
    if n >= l {
        (k.ret.raw_block_at(n, l).to_vec(), 1.0)
    } else {
        let mut out = vec![Complex::ZERO; kcc.ret.size1 * kcc.ret.size2];
        adjoint_block_into(
            kcc.ret.raw_block_at(l, n),
            &mut out,
            kcc.ret.size2,
            kcc.ret.size1,
        );
        (out, -1.0)
    }
}
