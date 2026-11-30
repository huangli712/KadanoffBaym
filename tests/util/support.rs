// Project : KadanoffBaym
// File    : tests/util/support.rs
// Purpose : the small helpers shared by the integration tests (panic
//           checks with an expected message, the NaN-aware maximum,
//           fresh temporary directories and file writing)
//

use std::any::Any;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

use std::time::UNIX_EPOCH;

use std::env::temp_dir;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::fs::{create_dir_all, remove_dir_all, write};
use std::ops::Deref;
use std::panic::catch_unwind;
use std::path::Path;
use std::process::id;

/// Whether `f` panics with a message that contains `expected`.
pub fn panics_with<F: FnOnce() -> R, R>(f: F, expected: &str) -> bool {
    match catch_unwind(AssertUnwindSafe(f)) {
        Err(e) => payload(e.as_ref()).contains(expected),
        Ok(_) => false,
    }
}

/// The message of a panic payload (a `&str` or a `String`).
fn payload(e: &(dyn Any + Send)) -> String {
    if let Some(s) = e.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = e.downcast_ref::<String>() {
        s.clone()
    } else {
        String::new()
    }
}

/// `f64::max` that lets a NaN operand win: an error made of NaN must fail
/// its gate instead of being dropped by the reduction.
pub fn nan_max(a: f64, b: f64) -> f64 {
    if b.is_nan() || b > a { b } else { a }
}

/// A fresh temporary directory tagged with `tag`, removed when dropped.
pub fn tmpdir(tag: &str) -> TempDir {
    TempDir {
        path: fresh_dir(tag),
    }
}

/// The path of a new, empty directory `kb-<tag>-<pid>-<nanos>-<counter>`
/// in the system temporary directory.
fn fresh_dir(tag: &str) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = temp_dir().join(format!(
        "kb-{tag}-{}-{nanos}-{}",
        id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    create_dir_all(&dir).unwrap();
    dir.to_string_lossy().into_owned()
}

/// A temporary directory of the tests: it is removed when the value is
/// dropped, also when the test panics. It behaves as its path.
#[derive(Debug)]
pub struct TempDir {
    path: String,
}

impl Display for TempDir {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(&self.path)
    }
}

impl Deref for TempDir {
    type Target = str;

    fn deref(&self) -> &str {
        &self.path
    }
}

impl AsRef<Path> for TempDir {
    fn as_ref(&self) -> &Path {
        Path::new(&self.path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = remove_dir_all(&self.path);
    }
}

/// Write `text` to `<dir>/<name>` and return the path.
pub fn write_file(dir: &str, name: &str, text: &str) -> String {
    let path = format!("{dir}/{name}");
    write(&path, text).unwrap();
    path
}
