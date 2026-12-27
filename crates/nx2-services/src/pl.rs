//! `pl:u` and `nx2:pl:font`: Switch and Switch 2 shared fonts (after the reference `platform_service_manager.cpp`).
//!
//! Uses open-source replacement TrueType fonts carried by the upstream reference (`src/core/file_sys/system_archive/data/`):
//! - `fonts/standard.ttf`: Open Sans Regular (Apache-2.0, via the upstream reference `font_standard.cpp`, GPL-2.0-or-later)
//! - `fonts/extended.ttf`: YuzuOSSExtension controller button glyphs (via the upstream reference `font_nintendo_extended.cpp`,
//!   GPL-2.0-or-later)
//!
//! No proprietary console firmware dump is needed.

use std::sync::{Arc, Mutex};

use nx2_kernel::ipc::{Give, KernelCalls, MemoryId, Object, Reply};
use nx2_mem::PhysicalMemory;
use nx2_types::{PAGE_SIZE, PAddr, ResultCode};

use crate::font_merge::merge_glyphs;
use crate::framework::{Answer, Call, Command, Interface, Out, done, fixed, named, real};
use crate::saves::lock;

/// Open Sans Regular replacement standard font (from the upstream reference `font_standard.cpp`).
const FONT_STANDARD: &[u8] = include_bytes!("fonts/standard.ttf");
/// YuzuOSSExtension replacement Nintendo Extended button-icon font (from the upstream reference `font_nintendo_extended.cpp`).
const FONT_EXTENDED: &[u8] = include_bytes!("fonts/extended.ttf");

/// Switch 1 BFTTF encrypted magic (upstream `EXPECTED_MAGIC`).
const BFTTF_MAGIC: u32 = 0x36f8_1a1e;
/// Switch 1 BFTTF decrypted magic (upstream `EXPECTED_RESULT`).
const BFTTF_RESULT: u32 = 0x7f9a_0218;
/// Switch 1 shared font memory size expected by `nn::pl` when calling `svcMapSharedMemory` (17 MiB).
const SHARED_FONT_MEM_SIZE: u64 = 0x110_0000;
/// Six standard shared font types (0..=5).
const FONT_TYPES: usize = 6;
/// Index of `SharedFontType::NintendoExtended`.
const EXTENSION_FONT_TYPE: usize = 5;
/// Controller button icons from the extension font that Switch 2 titles look up in the standard font
/// (upstream `BUTTON_GLYPHS`).
const BUTTON_GLYPHS: [u32; 24] = [
    0xE0A0, 0xE0A1, 0xE0A2, 0xE0A3, 0xE0A4, 0xE0A5, 0xE0A6, 0xE0A7, 0xE0A8, 0xE0A9, 0xE0B3, 0xE0B4,
    0xE0E0, 0xE0E1, 0xE0E2, 0xE0E3, 0xE0E4, 0xE0E5, 0xE0E6, 0xE0E7, 0xE0E8, 0xE0E9, 0xE0EF, 0xE0F0,
];
/// Kernel InvalidHandle / InvalidSize codes for `RequestLoadNxFont`.
const INVALID_HANDLE: ResultCode = ResultCode::new(1, 114);
const INVALID_SIZE: ResultCode = ResultCode::new(1, 101);

#[derive(Clone, Copy, Debug, Default)]
struct FontRegion {
    offset: u32,
    size: u32,
}

/// Shared state across `pl:u` connections: decrypted Switch 1 shared font buffer + page-aligned Switch 2 TTF buffer.
pub(crate) struct SharedFonts {
    /// Populated prefix of the 17 MiB Switch 1 shared font memory (8-byte decrypted BFTTF header + plain TTF per entry).
    shared_data: Vec<u8>,
    shared_regions: [FontRegion; FONT_TYPES],
    /// Switch 2 built-in plain TTF buffer (page-aligned per font type; type 0 includes merged controller button icons).
    builtin_data: Vec<u8>,
    builtin_regions: [FontRegion; FONT_TYPES],
    /// Lazily allocated kernel shared memories.
    handles: Mutex<FontHandles>,
}

#[derive(Default)]
struct FontHandles {
    shared: Option<MemoryId>,
    builtin: Option<MemoryId>,
}

impl SharedFonts {
    pub(crate) fn new() -> Arc<Self> {
        let mut shared_data = Vec::new();
        let mut shared_regions = [FontRegion::default(); FONT_TYPES];
        for (index, region) in shared_regions.iter_mut().enumerate() {
            let ttf = if index == EXTENSION_FONT_TYPE { FONT_EXTENDED } else { FONT_STANDARD };
            *region = append_decrypted_bfttf(&mut shared_data, ttf);
        }
        debug_assert!((shared_data.len() as u64) <= SHARED_FONT_MEM_SIZE);

        // Switch 2 titles look up controller button icons (0xE0A0..=0xE0F0) in the standard font (type 0).
        let merged_standard = merge_glyphs(FONT_STANDARD, FONT_EXTENDED, &BUTTON_GLYPHS);

        let mut builtin_data = Vec::new();
        let mut builtin_regions = [FontRegion::default(); FONT_TYPES];
        for (index, region) in builtin_regions.iter_mut().enumerate() {
            let ttf: &[u8] = if index == 0 {
                merged_standard.as_deref().unwrap_or(FONT_STANDARD)
            } else if index == EXTENSION_FONT_TYPE {
                FONT_EXTENDED
            } else {
                FONT_STANDARD
            };
            let offset = builtin_data.len() as u32;
            let size = ttf.len() as u32;
            builtin_data.extend_from_slice(ttf);
            let aligned = builtin_data.len().next_multiple_of(PAGE_SIZE as usize);
            builtin_data.resize(aligned, 0);
            *region = FontRegion { offset, size };
        }
        if builtin_data.is_empty() {
            builtin_data.resize(PAGE_SIZE as usize, 0);
        }

        Arc::new(Self {
            shared_data,
            shared_regions,
            builtin_data,
            builtin_regions,
            handles: Mutex::default(),
        })
    }

    fn copy_to_pieces(memory: &PhysicalMemory, pieces: &[(PAddr, u64)], src: &[u8]) {
        let mut done = 0usize;
        for &(addr, len) in pieces {
            if done >= src.len() {
                break;
            }
            let take = (src.len() - done).min(len as usize);
            memory.copy_in(addr, &src[done..done + take]);
            done += take;
        }
    }

    fn ensure_shared(&self, kernel: &mut dyn KernelCalls) -> Result<MemoryId, ResultCode> {
        let mut handles = lock(&self.handles);
        if let Some(id) = handles.shared {
            return Ok(id);
        }
        let id = kernel.create_shared_memory(SHARED_FONT_MEM_SIZE, false)?;
        let pieces = kernel.memory_pieces(id);
        Self::copy_to_pieces(kernel.memory().memory(), &pieces, &self.shared_data);
        handles.shared = Some(id);
        Ok(id)
    }

    fn ensure_builtin(&self, kernel: &mut dyn KernelCalls) -> Result<MemoryId, ResultCode> {
        let mut handles = lock(&self.handles);
        if let Some(id) = handles.builtin {
            return Ok(id);
        }
        let id = kernel.create_shared_memory(self.builtin_data.len() as u64, false)?;
        let pieces = kernel.memory_pieces(id);
        Self::copy_to_pieces(kernel.memory().memory(), &pieces, &self.builtin_data);
        handles.builtin = Some(id);
        Ok(id)
    }
}

/// Appends a Switch 1 shared-font entry matching upstream `DecryptSharedFont`:
/// an 8-byte decrypted BFTTF header followed immediately by the plain TTF bytes (4-byte padded).
///
/// The returned `FontRegion` points past the 8-byte header directly to the plain TTF payload.
fn append_decrypted_bfttf(out: &mut Vec<u8>, ttf: &[u8]) -> FontRegion {
    let start = out.len() as u32;
    let padded_len = ttf.len().next_multiple_of(4);
    let key = BFTTF_MAGIC ^ BFTTF_RESULT;
    out.extend_from_slice(&BFTTF_RESULT.to_be_bytes());
    out.extend_from_slice(&((padded_len as u32) ^ key).to_le_bytes());
    out.extend_from_slice(ttf);
    out.resize(out.len() + (padded_len - ttf.len()), 0);
    FontRegion { offset: start + 8, size: padded_len as u32 }
}

/// Shared implementation of `GetBuiltInFontDataSet` (pl:u 2020) and `nx2:pl:font::GetFontDataSet` (1).
fn reply_font_data_set(call: &mut Call<'_>, regions: &[FontRegion]) -> Answer {
    let types = if call.input_size(0) > 0 { call.read(0)? } else { Vec::new() };
    let capacity = call.output_size(0) / 12;
    let mut descriptors = Vec::new();
    for ty in types {
        if descriptors.len() == capacity {
            break;
        }
        if let Some(region) = regions.get(usize::from(ty))
            && region.size != 0
        {
            let mut raw = [0u8; 12];
            raw[4..8].copy_from_slice(&region.offset.to_le_bytes());
            raw[8..12].copy_from_slice(&region.size.to_le_bytes());
            descriptors.push(raw);
        }
    }
    if !descriptors.is_empty() {
        call.write(0, descriptors.as_flattened())?;
    }
    Out::new().u32(u32::from(!descriptors.is_empty())).u32(descriptors.len() as u32).reply()
}

/// `pl:u` (`IPlatformServiceManager`).
pub struct PlatformServiceManager(pub(crate) Arc<SharedFonts>);

impl PlatformServiceManager {
    fn region(&self, index: u32) -> FontRegion {
        self.0.shared_regions.get(index as usize).copied().unwrap_or_default()
    }

    fn request_load(&mut self, call: &mut Call<'_>) -> Answer {
        let _type = call.params().u32()?;
        done()
    }

    fn get_load_state(&mut self, call: &mut Call<'_>) -> Answer {
        let _type = call.params().u32()?;
        Out::new().u32(1).reply() // LoadState::Loaded
    }

    fn get_size(&mut self, call: &mut Call<'_>) -> Answer {
        let index = call.params().u32()?;
        Out::new().u32(self.region(index).size).reply()
    }

    fn get_offset(&mut self, call: &mut Call<'_>) -> Answer {
        let index = call.params().u32()?;
        Out::new().u32(self.region(index).offset).reply()
    }

    fn get_shared_memory(&mut self, call: &mut Call<'_>) -> Answer {
        let mem = self.0.ensure_shared(call.kernel)?;
        Ok(Reply { copies: vec![Give::Memory(mem)], ..Reply::ok() })
    }

    fn get_in_order(&mut self, call: &mut Call<'_>) -> Answer {
        let _language = call.params().u64()?;
        let cap = (call.output_size(0) / 4)
            .min(call.output_size(1) / 4)
            .min(call.output_size(2) / 4)
            .min(FONT_TYPES);
        let mut codes = Vec::with_capacity(cap);
        let mut offsets = Vec::with_capacity(cap);
        let mut sizes = Vec::with_capacity(cap);
        for (i, region) in self.0.shared_regions.iter().enumerate().take(cap) {
            if region.size != 0 {
                codes.push((i as u32).to_le_bytes());
                offsets.push(region.offset.to_le_bytes());
                sizes.push(region.size.to_le_bytes());
            }
        }
        if !codes.is_empty() {
            call.write(0, codes.as_flattened())?;
            call.write(1, offsets.as_flattened())?;
            call.write(2, sizes.as_flattened())?;
        }
        Out::new().bool(true).u32(codes.len() as u32).reply()
    }

    fn get_builtin_shared_memory(&mut self, call: &mut Call<'_>) -> Answer {
        let mem = self.0.ensure_builtin(call.kernel)?;
        let size = self.0.builtin_data.len() as u32;
        Ok(Reply {
            copies: vec![Give::Memory(mem)],
            data: Out::new().u32(size).into_bytes(),
            ..Reply::ok()
        })
    }

    fn get_builtin_font_data(&mut self, call: &mut Call<'_>) -> Answer {
        let args = call.params().u32()?;
        let ty = (args & 0xff) as usize;
        let region = self.0.builtin_regions.get(ty).copied().unwrap_or_default();
        let found = u32::from(region.size != 0);
        Out::new().u32(found).u32(0).u32(region.offset).u32(region.size).reply()
    }

    fn get_builtin_font_data_set(&mut self, call: &mut Call<'_>) -> Answer {
        reply_font_data_set(call, &self.0.builtin_regions)
    }

    fn request_load_nx_font(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let _flags = params.u32()?;
        let requested_size = params.u32()? as u64;
        let Some(Object::Memory(transfer)) = call.request.copied.first().copied() else {
            return Err(INVALID_HANDLE.into());
        };
        let pieces = call.kernel.memory_pieces(transfer);
        let transfer_size: u64 = pieces.iter().map(|(_, len)| *len).sum();
        let needed = self.0.builtin_data.len() as u64;
        if requested_size > transfer_size || requested_size < needed {
            return Err(INVALID_SIZE.into());
        }
        SharedFonts::copy_to_pieces(call.memory().memory(), &pieces, &self.0.builtin_data);
        call.kernel.keep_memory(transfer);
        call.session(Nx2FontService { memory: transfer, regions: self.0.builtin_regions })
    }
}

impl Interface for PlatformServiceManager {
    const NAME: &'static str = "pl:u";
    const CMIF: &'static [Command<Self>] = &[
        fixed(0, "RequestLoad", 4, 0, Self::request_load),
        fixed(1, "GetLoadState", 4, 4, Self::get_load_state),
        real(2, "GetSize", 4, 4, Self::get_size),
        real(3, "GetSharedMemoryAddressOffset", 4, 4, Self::get_offset),
        real(4, "GetSharedMemoryNativeHandle", 0, 0, Self::get_shared_memory),
        real(5, "GetSharedFontInOrderOfPriority", 8, 8, Self::get_in_order),
        real(6, "GetSharedFontInOrderOfPriorityForSystem", 8, 8, Self::get_in_order),
        named(100, "RequestApplicationFunctionAuthorization"),
        named(101, "RequestApplicationFunctionAuthorizationByProcessId"),
        named(102, "RequestApplicationFunctionAuthorizationByApplicationId"),
        named(103, "RefreshApplicationFunctionBlackListDebugRecord"),
        named(104, "RequestApplicationFunctionAuthorizationByProgramId"),
        named(105, "GetFunctionBlackListSystemVersionToAuthorize"),
        named(106, "GetFunctionBlackListVersion"),
        named(1000, "LoadNgWordDataForPlatformRegionChina"),
        named(1001, "GetNgWordDataSizeForPlatformRegionChina"),
        real(2000, "GetBuiltInFontSharedMemory (Switch 2)", 0, 4, Self::get_builtin_shared_memory),
        real(2010, "GetBuiltInFontData (Switch 2)", 4, 16, Self::get_builtin_font_data),
        real(2020, "GetBuiltInFontDataSet (Switch 2)", 0, 8, Self::get_builtin_font_data_set),
        real(2100, "RequestLoadNxFont", 8, 0, Self::request_load_nx_font),
    ];
}

/// `nx2:pl:font`: Switch 2 font service returned by `pl:u` 2100 (`RequestLoadNxFont`).
pub struct Nx2FontService {
    memory: MemoryId,
    regions: [FontRegion; FONT_TYPES],
}

impl Nx2FontService {
    fn get_font_data(&mut self, call: &mut Call<'_>) -> Answer {
        let ty = (call.params().u32()? & 0xff) as usize;
        let region = self.regions.get(ty).copied().unwrap_or_default();
        let found = u32::from(region.size != 0);
        Out::new().u32(found).u32(0).u32(region.offset).u32(region.size).reply()
    }

    fn get_font_data_set(&mut self, call: &mut Call<'_>) -> Answer {
        reply_font_data_set(call, &self.regions)
    }
}

impl Interface for Nx2FontService {
    const NAME: &'static str = "nx2:pl:font";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetFontData", 4, 16, Self::get_font_data),
        real(1, "GetFontDataSet", 0, 8, Self::get_font_data_set),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        kernel.release_memory(self.memory);
    }
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction::{In, Out as Write};
    use nx2_types::VAddr;

    use super::*;
    use crate::font_merge::{checksum, read_cmap};
    use crate::testing::{AT, FakeKernel, Probe, buffer, memory};

    fn parse_tables(ttf: &[u8]) -> std::collections::BTreeMap<[u8; 4], &[u8]> {
        assert_eq!(&ttf[..4], &[0x00, 0x01, 0x00, 0x00], "valid TrueType sfnt version");
        let count = usize::from(u16::from_be_bytes([ttf[4], ttf[5]]));
        let mut tables = std::collections::BTreeMap::new();
        for i in 0..count {
            let entry = 12 + i * 16;
            let tag: [u8; 4] = ttf[entry..entry + 4].try_into().unwrap();
            let offset =
                u32::from_be_bytes(ttf[entry + 8..entry + 12].try_into().unwrap()) as usize;
            let length =
                u32::from_be_bytes(ttf[entry + 12..entry + 16].try_into().unwrap()) as usize;
            tables.insert(tag, &ttf[offset..offset + length]);
        }
        tables
    }

    fn glyph_outline(ttf: &[u8], codepoint: u32) -> &[u8] {
        let tables = parse_tables(ttf);
        let cmap = read_cmap(tables[b"cmap"]).expect("cmap parses");
        let gid = *cmap.get(&codepoint).expect("codepoint mapped");
        assert_ne!(gid, 0, "codepoint {codepoint:#x} must not map to .notdef");
        let head = tables[b"head"];
        let loca = tables[b"loca"];
        let glyf = tables[b"glyf"];
        let long_loca = u16::from_be_bytes([head[50], head[51]]) != 0;
        let loc = |idx: usize| -> usize {
            if long_loca {
                u32::from_be_bytes(loca[idx * 4..idx * 4 + 4].try_into().unwrap()) as usize
            } else {
                usize::from(u16::from_be_bytes([loca[idx * 2], loca[idx * 2 + 1]])) * 2
            }
        };
        &glyf[loc(usize::from(gid))..loc(usize::from(gid) + 1)]
    }

    #[test]
    fn embedded_and_merged_fonts_contain_real_visible_glyphs() {
        let fonts = SharedFonts::new();

        // Switch 1 shared memory contains decrypted plain TTF right at each region's offset.
        for (ty, region) in fonts.shared_regions.iter().enumerate() {
            let start = region.offset as usize;
            let end = start + region.size as usize;
            assert_eq!(&fonts.shared_data[start - 8..start - 4], &BFTTF_RESULT.to_be_bytes());
            let ttf = &fonts.shared_data[start..end];
            assert_eq!(&ttf[..4], &[0x00, 0x01, 0x00, 0x00], "font type {ty} is plain TTF");
            if ty == EXTENSION_FONT_TYPE {
                for cp in BUTTON_GLYPHS {
                    assert!(glyph_outline(ttf, cp).len() >= 10, "button {cp:#x} has outline");
                }
            } else {
                for ch in ['A', 'Z', 'a', 'z', '0', '9', 'O', 'c', 'N', 'e', 'w'] {
                    assert!(glyph_outline(ttf, u32::from(ch)).len() >= 10, "'{ch}' has outline");
                }
            }
        }

        // Switch 2 standard font (type 0) merges all 24 button icons and maintains valid checksum.
        let r0 = fonts.builtin_regions[0];
        let merged = &fonts.builtin_data[r0.offset as usize..(r0.offset + r0.size) as usize];
        assert_eq!(checksum(merged), 0xb1b0_afba, "merged TTF checkSumAdjustment is valid");
        for ch in ['A', 'Z', 'a', 'z', '0', '9', 'T', 'h', 'e', 'L', 'g', 'd'] {
            assert!(glyph_outline(merged, u32::from(ch)).len() >= 10, "'{ch}' has outline");
        }
        for cp in BUTTON_GLYPHS {
            let outline = glyph_outline(merged, cp);
            assert!(outline.len() >= 10, "merged button {cp:#x} has outline");
            let contours = i16::from_be_bytes([outline[0], outline[1]]);
            assert!(contours > 0, "merged button {cp:#x} is a simple glyph");
        }
    }

    #[test]
    fn shared_and_switch2_builtin_fonts_are_served() {
        let kernel = &mut FakeKernel::new();
        let fonts = SharedFonts::new();
        let mut pl = Probe::new(PlatformServiceManager(fonts.clone()));
        pl.gives(kernel, 0, &0u32.to_le_bytes(), &[]);
        pl.gives(kernel, 1, &0u32.to_le_bytes(), &1u32.to_le_bytes());
        let size_reply = pl.call(kernel, 2, &0u32.to_le_bytes());
        let size = u32::from_le_bytes(size_reply.data[..4].try_into().unwrap());
        assert_eq!(size as usize, FONT_STANDARD.len());
        let offset_reply = pl.call(kernel, 3, &0u32.to_le_bytes());
        assert_eq!(u32::from_le_bytes(offset_reply.data[..4].try_into().unwrap()), 8);
        let shm = pl.call(kernel, 4, &[]);
        assert_eq!(shm.result, ResultCode::SUCCESS);
        let [Give::Memory(shared_id)] = shm.copies[..] else {
            panic!("expected shared memory handle");
        };
        let shared_total: u64 = kernel.memory_pieces(shared_id).iter().map(|(_, n)| *n).sum();
        assert_eq!(shared_total, SHARED_FONT_MEM_SIZE);

        // Priority order (5 and 6).
        let bufs = [
            buffer(0x0, 24, Write, false),
            buffer(0x100, 24, Write, false),
            buffer(0x200, 24, Write, false),
        ];
        let expected_order = Out::new().bool(true).u32(FONT_TYPES as u32).into_bytes();
        pl.gives_with(kernel, 5, &[0; 8], &bufs, &expected_order);
        pl.gives_with(kernel, 6, &[0; 8], &bufs, &expected_order);

        // Switch 2 GetBuiltInFontSharedMemory (2000), GetBuiltInFontData (2010), GetBuiltInFontDataSet (2020).
        let bshm = pl.call(kernel, 2000, &[]);
        assert_eq!(bshm.result, ResultCode::SUCCESS);
        let bsize = u32::from_le_bytes(bshm.data[..4].try_into().unwrap());
        assert_eq!(bsize as usize, fonts.builtin_data.len());
        let bdata = pl.call(kernel, 2010, &0u32.to_le_bytes());
        assert_eq!(u32::from_le_bytes(bdata.data[..4].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(bdata.data[8..12].try_into().unwrap()), 0);
        assert_eq!(
            u32::from_le_bytes(bdata.data[12..16].try_into().unwrap()),
            fonts.builtin_regions[0].size
        );

        kernel.space.copy_in(VAddr(AT), &[0, 5]).unwrap();
        let set_bufs = [buffer(0, 2, In, false), buffer(0x100, 24, Write, false)];
        pl.gives_with(kernel, 2020, &[], &set_bufs, &Out::new().u32(1).u32(2).into_bytes());
        let raw_descs = memory(kernel, 0x100, 24);
        assert_eq!(u32::from_le_bytes(raw_descs[4..8].try_into().unwrap()), 0);
        assert_eq!(
            u32::from_le_bytes(raw_descs[16..20].try_into().unwrap()),
            fonts.builtin_regions[5].offset
        );
        assert_eq!(
            u32::from_le_bytes(raw_descs[20..24].try_into().unwrap()),
            FONT_EXTENDED.len() as u32
        );

        // Switch 2 RequestLoadNxFont (2100) -> nx2:pl:font session.
        let transfer = kernel.game_memory(fonts.builtin_data.len() as u64);
        let req = Out::new().u32(0).u32(fonts.builtin_data.len() as u32).into_bytes();
        let mut reply = pl.full(kernel, 2100, &req, &[], &[Object::Memory(transfer)]);
        assert_eq!(reply.result, ResultCode::SUCCESS);
        let mut font_svc: Probe<Nx2FontService> =
            Probe::over(reply.sessions.remove(0), pl.journal.clone());
        let fdata = font_svc.call(kernel, 0, &0u32.to_le_bytes());
        assert_eq!(u32::from_le_bytes(fdata.data[..4].try_into().unwrap()), 1);
        font_svc.gives_with(kernel, 1, &[], &set_bufs, &Out::new().u32(1).u32(2).into_bytes());
        font_svc.session.close(kernel);
        font_svc.all_tried(kernel);
        pl.all_tried(kernel);
        assert_eq!(&fonts.builtin_data[..4], &[0x00, 0x01, 0x00, 0x00]);
    }
}
