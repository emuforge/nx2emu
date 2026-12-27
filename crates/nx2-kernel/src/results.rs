//! The kernel's result codes, as the reference `svc_results.h` has them.

use nx2_types::ResultCode;

/// What a system call gives back.
pub type Result<T> = std::result::Result<T, ResultCode>;

const fn kernel(description: u32) -> ResultCode {
    ResultCode::new(1, description)
}

pub const NOT_IMPLEMENTED: ResultCode = kernel(33);
pub const INVALID_SIZE: ResultCode = kernel(101);
pub const INVALID_ADDRESS: ResultCode = kernel(102);
pub const OUT_OF_MEMORY: ResultCode = kernel(104);
pub const OUT_OF_HANDLES: ResultCode = kernel(105);
pub const INVALID_CURRENT_MEMORY: ResultCode = kernel(106);
pub const INVALID_NEW_PERMISSION: ResultCode = kernel(108);
pub const INVALID_MEMORY_REGION: ResultCode = kernel(110);
pub const INVALID_PRIORITY: ResultCode = kernel(112);
pub const INVALID_CORE: ResultCode = kernel(113);
pub const INVALID_HANDLE: ResultCode = kernel(114);
pub const INVALID_POINTER: ResultCode = kernel(115);
pub const INVALID_COMBINATION: ResultCode = kernel(116);
pub const TIMED_OUT: ResultCode = kernel(117);
pub const CANCELLED: ResultCode = kernel(118);
pub const OUT_OF_RANGE: ResultCode = kernel(119);
pub const INVALID_ENUM_VALUE: ResultCode = kernel(120);
pub const NOT_FOUND: ResultCode = kernel(121);
pub const SESSION_CLOSED: ResultCode = kernel(123);
pub const INVALID_STATE: ResultCode = kernel(125);
pub const BUSY: ResultCode = kernel(126);
pub const LIMIT_REACHED: ResultCode = kernel(132);

/// `Err(error)` unless `good`.
pub fn check(good: bool, error: ResultCode) -> Result<()> {
    if good { Ok(()) } else { Err(error) }
}
