// Project : KadanoffBaym
// File    : examples/util/support.rs
// Purpose : the workspace root lookup of the example drivers
//

use std::path::PathBuf;

use std::env::current_exe;

/// The workspace root: the nearest ancestor with `Cargo.toml` and `data/tutor`.
pub fn workspace_root() -> PathBuf {
    let exe = current_exe().expect("current exe");
    let mut dir = exe.parent().expect("exe dir").to_path_buf();
    loop {
        if dir.join("Cargo.toml").is_file() && dir.join("data").join("tutor").is_dir() {
            return dir;
        }
        dir = match dir.parent() {
            Some(p) => p.to_path_buf(),
            None => panic!("workspace root with data/tutor not found"),
        };
    }
}
