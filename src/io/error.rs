//
// Project : SuDi (苏堤)
// File    : src/io/error.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : parse/IO error type with the 1-based line number
//

use std::error::Error;
use std::fmt::{Display, Formatter, Result};

/// Parse/IO error with the 1-based line number.
#[derive(Clone, Debug, PartialEq)]
pub struct IoError {
    /// The line number (1-based; 0 for a file access error).
    pub line: usize,

    /// The cause.
    pub msg: String,
}

impl Display for IoError {
    /// Writes `io: line <line>: <msg>`.
    ///
    /// `f` is the formatter.
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        write!(f, "io: line {}: {}", self.line, self.msg)
    }
}

impl Error for IoError {}
