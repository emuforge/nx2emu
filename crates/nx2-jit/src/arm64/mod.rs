//! ARM64-on-ARM64 passthrough recompiler for macOS Apple Silicon, Linux ARM64, and Android.
//!
//! Keeps all 32 NEON/FP registers (`V0..V31`), `NZCV`, `FPCR`, `FPSR`, and 21 hot GPRs
//! (`X0..X15`, `X19..X23`) directly in hardware registers so arithmetic, FP, FP16, NEON, and
//! crypto instructions run natively at hardware speed with 1:1 passthrough and minimal register
//! remapping for spilled GPRs (`X16..X18`, `X24..X30`, guest `SP`).

pub mod cache;
pub mod core;
pub mod encode;
pub mod fault;
pub mod translate;

use std::sync::OnceLock;

/// Optional ARMv8.x extensions supported by the host processor.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostFeatures {
    pub crc32: bool,
    #[cfg(not(target_os = "macos"))]
    pub lse2: bool,
    pub rdm: bool,
    pub dotprod: bool,
    pub flagm: bool,
    pub flagm2: bool,
    pub aes: bool,
    pub pmull: bool,
    pub sha1: bool,
    pub sha256: bool,
    pub fp16: bool,
}

impl HostFeatures {
    /// Returns cached host processor features.
    pub fn get() -> Self {
        static FEATURES: OnceLock<HostFeatures> = OnceLock::new();
        *FEATURES.get_or_init(Self::detect)
    }

    #[cfg(target_os = "macos")]
    fn detect() -> Self {
        fn has(feature: &str) -> bool {
            let Ok(name) = std::ffi::CString::new(format!("hw.optional.arm.{feature}")) else {
                return false;
            };
            let (mut value, mut size) = (0_u64, size_of::<u64>());
            // SAFETY: `name` is NUL-terminated, `value` holds `size` writable bytes, and newp is null.
            let rc = unsafe {
                libc::sysctlbyname(
                    name.as_ptr(),
                    (&raw mut value).cast(),
                    &raw mut size,
                    std::ptr::null_mut(),
                    0,
                )
            };
            rc == 0 && value != 0
        }
        Self {
            crc32: has("FEAT_CRC32"),
            rdm: has("FEAT_RDM"),
            dotprod: has("FEAT_DotProd"),
            flagm: has("FEAT_FlagM"),
            flagm2: has("FEAT_FlagM2"),
            aes: has("FEAT_AES"),
            pmull: has("FEAT_PMULL"),
            sha1: has("FEAT_SHA1"),
            sha256: has("FEAT_SHA256"),
            fp16: has("FEAT_FP16"),
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn detect() -> Self {
        // Linux kernel arch/arm64/include/uapi/asm/hwcap.h bit positions.
        const HWCAP_AES: u64 = 1 << 3;
        const HWCAP_PMULL: u64 = 1 << 4;
        const HWCAP_SHA1: u64 = 1 << 5;
        const HWCAP_SHA2: u64 = 1 << 6;
        const HWCAP_CRC32: u64 = 1 << 7;
        const HWCAP_FPHP: u64 = 1 << 9;
        const HWCAP_ASIMDHP: u64 = 1 << 10;
        const HWCAP_ASIMDRDM: u64 = 1 << 12;
        const HWCAP_ASIMDDP: u64 = 1 << 20;
        const HWCAP_USCAT: u64 = 1 << 25;
        const HWCAP_FLAGM: u64 = 1 << 27;
        const HWCAP2_FLAGM2: u64 = 1 << 7;

        // SAFETY: `getauxval` reads the kernel auxiliary vector without side effects.
        let (hwcap, hwcap2) = unsafe {
            (libc::getauxval(libc::AT_HWCAP) as u64, libc::getauxval(libc::AT_HWCAP2) as u64)
        };
        Self {
            crc32: hwcap & HWCAP_CRC32 != 0,
            lse2: hwcap & HWCAP_USCAT != 0,
            rdm: hwcap & HWCAP_ASIMDRDM != 0,
            dotprod: hwcap & HWCAP_ASIMDDP != 0,
            flagm: hwcap & HWCAP_FLAGM != 0,
            flagm2: hwcap2 & HWCAP2_FLAGM2 != 0,
            aes: hwcap & HWCAP_AES != 0,
            pmull: hwcap & HWCAP_PMULL != 0,
            sha1: hwcap & HWCAP_SHA1 != 0,
            sha256: hwcap & HWCAP_SHA2 != 0,
            fp16: hwcap & (HWCAP_FPHP | HWCAP_ASIMDHP) == (HWCAP_FPHP | HWCAP_ASIMDHP),
        }
    }
}

/// Returns true on supported AArch64 hosts (base ARMv8.0 is sufficient; optional features are gated).
pub fn host_can() -> bool {
    let _ = HostFeatures::get();
    true
}
