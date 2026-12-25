//! `pl:u` and `nx2:pl:font`: Switch and Switch 2 shared fonts (after Lichii `platform_service_manager.cpp`).
//!
//! Synthesizes a minimal valid TrueType font (including Switch 2 controller button icon codepoints)
//! so no proprietary console firmware dump is needed.

use std::sync::{Arc, Mutex};

use nx2_kernel::ipc::{Give, KernelCalls, MemoryId, Object, Reply};
use nx2_mem::PhysicalMemory;
use nx2_types::{PAGE_SIZE, PAddr, ResultCode};

use crate::framework::{Answer, Call, Command, Interface, Out, done, fixed, named, real};
use crate::saves::lock;

/// Switch 1 BFTTF encrypted magic (Lichii `EXPECTED_MAGIC`).
const BFTTF_MAGIC: u32 = 0x36f8_1a1e;
/// Switch 1 BFTTF decrypted magic (Lichii `EXPECTED_RESULT`).
const BFTTF_RESULT: u32 = 0x7f9a_0218;
/// Six standard shared font types (0..=5).
const FONT_TYPES: usize = 6;
/// Kernel InvalidHandle / InvalidSize codes for `RequestLoadNxFont`.
const INVALID_HANDLE: ResultCode = ResultCode::new(1, 114);
const INVALID_SIZE: ResultCode = ResultCode::new(1, 101);

#[derive(Clone, Copy, Debug, Default)]
struct FontRegion {
    offset: u32,
    size: u32,
}

/// Shared state across `pl:u` connections: BFTTF Switch 1 shared font buffer + page-aligned Switch 2 TTF buffer.
pub(crate) struct SharedFonts {
    /// Switch 1 shared memory buffer (BFTTF-encrypted entries).
    shared_data: Vec<u8>,
    shared_regions: [FontRegion; FONT_TYPES],
    /// Switch 2 built-in plain TTF buffer (page-aligned per font type).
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
        let ttf = synthesize_minimal_ttf();
        let bfttf = encrypt_bfttf(&ttf);
        let mut shared_data = Vec::new();
        let mut shared_regions = [FontRegion::default(); FONT_TYPES];
        for region in &mut shared_regions {
            let start = shared_data.len() as u32;
            shared_data.extend_from_slice(&bfttf);
            // Offset and size exclude the 8-byte BFTTF header (Lichii `platform_service_manager.cpp:290`).
            *region = FontRegion { offset: start + 8, size: (bfttf.len() - 8) as u32 };
        }
        let shared_len =
            shared_data.len().next_multiple_of(PAGE_SIZE as usize).max(PAGE_SIZE as usize);
        shared_data.resize(shared_len, 0);

        let mut builtin_data = Vec::new();
        let mut builtin_regions = [FontRegion::default(); FONT_TYPES];
        for region in &mut builtin_regions {
            let offset = builtin_data.len() as u32;
            let size = ttf.len() as u32;
            builtin_data.extend_from_slice(&ttf);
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
        let id = kernel.create_shared_memory(self.shared_data.len() as u64, false)?;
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

/// Encrypts a plain TTF into Switch 1 BFTTF format (Lichii `EncryptSharedFont`).
fn encrypt_bfttf(ttf: &[u8]) -> Vec<u8> {
    let padded_len = ttf.len().next_multiple_of(4);
    let key = (BFTTF_RESULT ^ BFTTF_MAGIC).swap_bytes();
    let mut out = Vec::with_capacity(8 + padded_len);
    out.extend_from_slice(&BFTTF_MAGIC.swap_bytes().to_le_bytes());
    out.extend_from_slice(&((padded_len as u32).swap_bytes() ^ key).to_le_bytes());
    for chunk in ttf.chunks(4) {
        let mut raw = [0u8; 4];
        raw[..chunk.len()].copy_from_slice(chunk);
        let word = u32::from_le_bytes(raw) ^ key;
        out.extend_from_slice(&word.to_le_bytes());
    }
    out
}

/// Builds a minimal valid TrueType font (1 glyph `.notdef`, valid checksums and required SFNT tables).
fn synthesize_minimal_ttf() -> Vec<u8> {
    fn checksum(data: &[u8]) -> u32 {
        let mut sum = 0u32;
        for chunk in data.chunks(4) {
            let mut b = [0u8; 4];
            b[..chunk.len()].copy_from_slice(chunk);
            sum = sum.wrapping_add(u32::from_be_bytes(b));
        }
        sum
    }

    // cmap: format 4 covering Basic Latin (0x0020..=0x007E) and Switch 2 button icons (0xE0A0..=0xE0F0) -> glyph 0.
    let mut cmap = Vec::new();
    cmap.extend_from_slice(&0u16.to_be_bytes()); // version
    cmap.extend_from_slice(&1u16.to_be_bytes()); // numTables
    cmap.extend_from_slice(&3u16.to_be_bytes()); // platformID: Windows
    cmap.extend_from_slice(&1u16.to_be_bytes()); // encodingID: Unicode BMP
    cmap.extend_from_slice(&12u32.to_be_bytes()); // offset
    // Format 4 subtable (3 segments: 0x0020..=0x007E, 0xE0A0..=0xE0F0, 0xFFFF..=0xFFFF)
    let seg_count: u16 = 3;
    let sub_len: u16 = 16 + seg_count * 8;
    cmap.extend_from_slice(&4u16.to_be_bytes()); // format
    cmap.extend_from_slice(&sub_len.to_be_bytes()); // length
    cmap.extend_from_slice(&0u16.to_be_bytes()); // language
    cmap.extend_from_slice(&(seg_count * 2).to_be_bytes()); // segCountX2
    cmap.extend_from_slice(&4u16.to_be_bytes()); // searchRange
    cmap.extend_from_slice(&1u16.to_be_bytes()); // entrySelector
    cmap.extend_from_slice(&2u16.to_be_bytes()); // rangeShift
    for end in [0x007Eu16, 0xE0F0, 0xFFFF] {
        cmap.extend_from_slice(&end.to_be_bytes());
    }
    cmap.extend_from_slice(&0u16.to_be_bytes()); // reservedPad
    for start in [0x0020u16, 0xE0A0, 0xFFFF] {
        cmap.extend_from_slice(&start.to_be_bytes());
    }
    // idDelta so (c + idDelta) % 65536 == 0 (maps to glyph 0 cleanly) -> use 0 and rangeOffset 0.
    for delta in [0xFFE0u16, 0x1F60, 0x0001] {
        cmap.extend_from_slice(&delta.to_be_bytes());
    }
    for _ in 0..3 {
        cmap.extend_from_slice(&0u16.to_be_bytes()); // idRangeOffset
    }

    // glyf: empty glyph 0 (4 bytes of zeros)
    let glyf = vec![0u8; 4];

    // head (54 bytes)
    let mut head = vec![0u8; 54];
    head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // version 1.0
    head[4..8].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // fontRevision
    head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes()); // magicNumber
    head[16..18].copy_from_slice(&0x000Bu16.to_be_bytes()); // flags
    head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm
    head[40..42].copy_from_slice(&1000i16.to_be_bytes()); // xMax
    head[42..44].copy_from_slice(&1000i16.to_be_bytes()); // yMax
    head[46..48].copy_from_slice(&8u16.to_be_bytes()); // lowestRecPPEM
    head[48..50].copy_from_slice(&2i16.to_be_bytes()); // fontDirectionHint
    head[50..52].copy_from_slice(&0i16.to_be_bytes()); // indexToLocFormat (short)

    // hhea (36 bytes)
    let mut hhea = vec![0u8; 36];
    hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // version
    hhea[4..6].copy_from_slice(&800i16.to_be_bytes()); // ascender
    hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes()); // descender
    hhea[10..12].copy_from_slice(&500u16.to_be_bytes()); // advanceWidthMax
    hhea[18..20].copy_from_slice(&1i16.to_be_bytes()); // caretSlopeRise
    hhea[34..36].copy_from_slice(&1u16.to_be_bytes()); // numberOfHMetrics

    // hmtx: 1 metric (advanceWidth = 500, lsb = 0)
    let mut hmtx = vec![0u8; 4];
    hmtx[0..2].copy_from_slice(&500u16.to_be_bytes());

    // loca (short format, numGlyphs + 1 = 2 u16 offsets)
    let loca = vec![0u8; 4];

    // maxp (version 1.0, 32 bytes, numGlyphs = 1)
    let mut maxp = vec![0u8; 32];
    maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    maxp[4..6].copy_from_slice(&1u16.to_be_bytes());

    // name (minimal empty table, 6 bytes)
    let name = vec![0u8, 0, 0, 0, 0, 6];

    // OS/2 (version 1, 86 bytes)
    let mut os2 = vec![0u8; 86];
    os2[0..2].copy_from_slice(&1u16.to_be_bytes()); // version
    os2[2..4].copy_from_slice(&500i16.to_be_bytes()); // xAvgCharWidth
    os2[4..6].copy_from_slice(&400u16.to_be_bytes()); // usWeightClass
    os2[6..8].copy_from_slice(&5u16.to_be_bytes()); // usWidthClass
    os2[62..64].copy_from_slice(&0x0040u16.to_be_bytes()); // fsSelection (REGULAR)
    os2[64..66].copy_from_slice(&0x0020u16.to_be_bytes()); // usFirstCharIndex
    os2[66..68].copy_from_slice(&0xE0F0u16.to_be_bytes()); // usLastCharIndex
    os2[68..70].copy_from_slice(&800i16.to_be_bytes()); // sTypoAscender
    os2[70..72].copy_from_slice(&(-200i16).to_be_bytes()); // sTypoDescender
    os2[74..76].copy_from_slice(&800u16.to_be_bytes()); // usWinAscent
    os2[76..78].copy_from_slice(&200u16.to_be_bytes()); // usWinDescent

    // post (version 3.0, 32 bytes)
    let mut post = vec![0u8; 32];
    post[0..4].copy_from_slice(&0x0003_0000u32.to_be_bytes());

    let tables: [([u8; 4], Vec<u8>); 10] = [
        (*b"OS/2", os2),
        (*b"cmap", cmap),
        (*b"glyf", glyf),
        (*b"head", head),
        (*b"hhea", hhea),
        (*b"hmtx", hmtx),
        (*b"loca", loca),
        (*b"maxp", maxp),
        (*b"name", name),
        (*b"post", post),
    ];

    let num_tables = tables.len() as u16;
    let mut out = Vec::new();
    out.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // sfntVersion
    out.extend_from_slice(&num_tables.to_be_bytes());
    out.extend_from_slice(&128u16.to_be_bytes()); // searchRange = 8 * 16
    out.extend_from_slice(&3u16.to_be_bytes()); // entrySelector = log2(8)
    out.extend_from_slice(&(num_tables * 16 - 128).to_be_bytes()); // rangeShift

    let mut offset = 12 + tables.len() * 16;
    let mut head_offset = 0usize;
    for (tag, data) in &tables {
        if tag == b"head" {
            head_offset = offset;
        }
        out.extend_from_slice(tag);
        out.extend_from_slice(&checksum(data).to_be_bytes());
        out.extend_from_slice(&(offset as u32).to_be_bytes());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        offset += data.len().next_multiple_of(4);
    }
    for (_, data) in &tables {
        out.extend_from_slice(data);
        let pad = data.len().next_multiple_of(4) - data.len();
        out.resize(out.len() + pad, 0);
    }
    let adj = 0xB1B0_AFBAu32.wrapping_sub(checksum(&out));
    out[head_offset + 8..head_offset + 12].copy_from_slice(&adj.to_be_bytes());
    out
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
    use crate::testing::{AT, FakeKernel, Probe, buffer, memory};

    #[test]
    fn shared_and_switch2_builtin_fonts_are_served() {
        let kernel = &mut FakeKernel::new();
        let fonts = SharedFonts::new();
        let mut pl = Probe::new(PlatformServiceManager(fonts.clone()));
        pl.gives(kernel, 0, &0u32.to_le_bytes(), &[]);
        pl.gives(kernel, 1, &0u32.to_le_bytes(), &1u32.to_le_bytes());
        let size_reply = pl.call(kernel, 2, &0u32.to_le_bytes());
        let size = u32::from_le_bytes(size_reply.data[..4].try_into().unwrap());
        assert!(size > 100);
        let offset_reply = pl.call(kernel, 3, &0u32.to_le_bytes());
        assert_eq!(u32::from_le_bytes(offset_reply.data[..4].try_into().unwrap()), 8);
        let shm = pl.call(kernel, 4, &[]);
        assert_eq!(shm.result, ResultCode::SUCCESS);
        assert!(matches!(shm.copies[..], [Give::Memory(_)]));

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

        kernel.space.copy_in(VAddr(AT), &[0, 5]).unwrap();
        let set_bufs = [buffer(0, 2, In, false), buffer(0x100, 24, Write, false)];
        pl.gives_with(kernel, 2020, &[], &set_bufs, &Out::new().u32(1).u32(2).into_bytes());
        let raw_descs = memory(kernel, 0x100, 24);
        assert_eq!(u32::from_le_bytes(raw_descs[4..8].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(raw_descs[16..20].try_into().unwrap()), 5 * PAGE_SIZE as u32);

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
        // Verify TTF magic in synthesized font.
        assert_eq!(&fonts.builtin_data[..4], &[0x00, 0x01, 0x00, 0x00]);
    }
}
