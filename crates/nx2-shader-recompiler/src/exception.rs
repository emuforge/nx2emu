//! Error and exception types for the shader recompiler (ported from upstream `exception.h`).

use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Error produced during shader translation, optimization, or backend emission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShaderError {
    /// Internal invariant failure.
    LogicError(String),
    /// Runtime error encountered during compilation.
    RuntimeError(String),
    /// Feature or instruction not implemented.
    NotImplemented(String),
    /// Invalid argument passed to an IR or emitter operation.
    InvalidArgument(String),
}

/// Result alias for shader recompiler operations.
pub type Result<T> = std::result::Result<T, ShaderError>;

impl ShaderError {
    /// Creates a [`ShaderError::LogicError`].
    #[must_use]
    pub fn logic(message: impl Into<String>) -> Self {
        Self::LogicError(message.into())
    }

    /// Creates a [`ShaderError::RuntimeError`].
    #[must_use]
    pub fn runtime(message: impl Into<String>) -> Self {
        Self::RuntimeError(message.into())
    }

    /// Creates a [`ShaderError::NotImplemented`] with `" is not implemented"` appended.
    #[must_use]
    pub fn not_implemented(message: impl Into<String>) -> Self {
        let mut s = message.into();
        s.push_str(" is not implemented");
        Self::NotImplemented(s)
    }

    /// Creates a [`ShaderError::InvalidArgument`].
    #[must_use]
    pub fn invalid_argument(message: impl Into<String>) -> Self {
        Self::InvalidArgument(message.into())
    }

    /// Returns the error message text.
    #[must_use]
    pub fn message(&self) -> &str {
        match self {
            Self::LogicError(s)
            | Self::RuntimeError(s)
            | Self::NotImplemented(s)
            | Self::InvalidArgument(s) => s,
        }
    }

    /// Prepends a string to the error message.
    pub fn prepend(&mut self, prefix: &str) {
        match self {
            Self::LogicError(s)
            | Self::RuntimeError(s)
            | Self::NotImplemented(s)
            | Self::InvalidArgument(s) => s.insert_str(0, prefix),
        }
    }

    /// Appends a string to the error message.
    pub fn append(&mut self, suffix: &str) {
        match self {
            Self::LogicError(s)
            | Self::RuntimeError(s)
            | Self::NotImplemented(s)
            | Self::InvalidArgument(s) => s.push_str(suffix),
        }
    }
}

impl fmt::Display for ShaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for ShaderError {}

const PREFIX_LOGIC: &str = "[Shader::LogicError] ";
const PREFIX_RUNTIME: &str = "[Shader::RuntimeError] ";
const PREFIX_NOT_IMPL: &str = "[Shader::NotImplemented] ";
const PREFIX_INVALID_ARG: &str = "[Shader::InvalidArgument] ";

/// Panics with a formatted logic error caught cleanly by [`catch_shader_error`].
#[track_caller]
pub fn throw_logic_error(message: impl fmt::Display) -> ! {
    panic!("{PREFIX_LOGIC}{message}");
}

/// Panics with a formatted runtime error caught cleanly by [`catch_shader_error`].
#[track_caller]
pub fn throw_runtime_error(message: impl fmt::Display) -> ! {
    panic!("{PREFIX_RUNTIME}{message}");
}

/// Panics with a formatted not-implemented error caught cleanly by [`catch_shader_error`].
#[track_caller]
pub fn throw_not_implemented(message: impl fmt::Display) -> ! {
    panic!("{PREFIX_NOT_IMPL}{message} is not implemented");
}

/// Panics with a formatted invalid-argument error caught cleanly by [`catch_shader_error`].
#[track_caller]
pub fn throw_invalid_argument(message: impl fmt::Display) -> ! {
    panic!("{PREFIX_INVALID_ARG}{message}");
}

fn parse_panic_string(msg: String) -> ShaderError {
    if let Some(rest) = msg.strip_prefix(PREFIX_LOGIC) {
        ShaderError::LogicError(rest.to_owned())
    } else if let Some(rest) = msg.strip_prefix(PREFIX_RUNTIME) {
        ShaderError::RuntimeError(rest.to_owned())
    } else if let Some(rest) = msg.strip_prefix(PREFIX_NOT_IMPL) {
        ShaderError::NotImplemented(rest.to_owned())
    } else if let Some(rest) = msg.strip_prefix(PREFIX_INVALID_ARG) {
        ShaderError::InvalidArgument(rest.to_owned())
    } else {
        ShaderError::RuntimeError(msg)
    }
}

/// Executes `f`, converting any shader recompiler panic into `Err(ShaderError)`.
pub fn catch_shader_error<T>(f: impl FnOnce() -> T) -> Result<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(val) => Ok(val),
        Err(payload) => {
            if let Some(err) = payload.downcast_ref::<ShaderError>() {
                Err(err.clone())
            } else if let Some(s) = payload.downcast_ref::<String>() {
                Err(parse_panic_string(s.clone()))
            } else if let Some(s) = payload.downcast_ref::<&str>() {
                Err(parse_panic_string((*s).to_owned()))
            } else {
                Err(ShaderError::RuntimeError("unknown shader recompiler panic".to_owned()))
            }
        }
    }
}
