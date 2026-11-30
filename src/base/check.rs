//
// Project : SuDi (苏堤)
// File    : src/base/check.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : moving-window preconditions shared by the truncated solvers
//           and the observables
//

use crate::types::MovingGreen;

/// Check the preconditions of the moving-window solvers: the solve order
/// `k` is in 1 to 5, every object is initialized, all share the cut-off
/// `tc` and the block size, `tstp` is the leading time step of every
/// object, and `tc >= 2k + 2`.
pub(crate) fn check_moving_solver(tstp: i64, k: i64, objs: &[&MovingGreen]) {
    assert!((1..=5).contains(&k), "solve_order must be in 1:5, got {k}");
    for x in objs {
        assert!(x.is_initialized(), "the moving object is not initialized");
        assert!(x.tc == objs[0].tc, "the cut-offs differ");
        assert!(
            x.tstp == tstp,
            "tstp = {tstp} is not the leading time step {}",
            x.tstp
        );
        assert!(
            x.ret.size1 == objs[0].ret.size1 && x.ret.size2 == objs[0].ret.size2,
            "the matrix sizes differ"
        );
    }
    assert!(
        objs[0].tc >= 2 * k + 2,
        "the truncated solver of order {k} requires tc >= {}, got {}",
        2 * k + 2,
        objs[0].tc
    );
}
