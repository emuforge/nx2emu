//! The console's result codes.

use std::fmt;

/// What a system call or a service answers: a module (9 bits) and a description (13 bits). Zero is success.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
#[must_use]
pub struct ResultCode(pub u32);

impl ResultCode {
    /// Success.
    pub const SUCCESS: Self = Self(0);

    /// The code of `description` in `module`.
    pub const fn new(module: u32, description: u32) -> Self {
        Self((module & 0x1ff) | ((description & 0x1fff) << 9))
    }
    /// The module that answers.
    #[must_use]
    pub const fn module(self) -> u32 {
        self.0 & 0x1ff
    }
    /// The module's own number for it.
    #[must_use]
    pub const fn description(self) -> u32 {
        (self.0 >> 9) & 0x1fff
    }
    /// Whether this is success.
    #[must_use]
    pub const fn is_success(self) -> bool {
        self.0 == 0
    }
}

impl fmt::Debug for ResultCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04}-{:04}", 2000 + self.module(), self.description())
    }
}
impl fmt::Display for ResultCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use super::ResultCode;

    #[test]
    fn a_code_has_its_module_and_description() {
        let invalid_handle = ResultCode::new(1, 114);
        assert_eq!(invalid_handle.0, 0xe401);
        assert_eq!((invalid_handle.module(), invalid_handle.description()), (1, 114));
        assert_eq!(invalid_handle.to_string(), "2001-0114");
    }
}
