//! NVIDIA Shader Program Header (SPH) representation (ported from upstream `program_header.h`).

/// Geometry shader output primitive topology from the SPH.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u32)]
pub enum OutputTopology {
    #[default]
    PointList = 1,
    LineStrip = 6,
    TriangleStrip = 7,
}

impl OutputTopology {
    /// Decodes a 4-bit SPH output topology value.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            1 => Self::PointList,
            6 => Self::LineStrip,
            7 => Self::TriangleStrip,
            _ => Self::PointList,
        }
    }
}

/// Pixel shader per-component input interpolation mode from the SPH.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u8)]
pub enum PixelImap {
    #[default]
    Unused = 0,
    Constant = 1,
    Perspective = 2,
    ScreenLinear = 3,
}

impl PixelImap {
    /// Decodes a 2-bit pixel input map entry.
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw & 3 {
            0 => Self::Unused,
            1 => Self::Constant,
            2 => Self::Perspective,
            _ => Self::ScreenLinear,
        }
    }
}

/// 80-byte (`0x50`) NVIDIA Shader Program Header stored as 20 little-endian `u32` words.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProgramHeader {
    /// Raw 20 words (`common0..common4` in `[0..5]`, stage-specific map in `[5..20]`).
    pub words: [u32; 20],
}

impl ProgramHeader {
    /// Size of the header in bytes.
    pub const SIZE_BYTES: usize = 0x50;

    /// Constructs a header from 20 little-endian 32-bit words.
    #[must_use]
    pub const fn from_words(words: [u32; 20]) -> Self {
        Self { words }
    }

    /// Constructs a header from 80 little-endian bytes.
    #[must_use]
    pub fn from_bytes(bytes: &[u8; Self::SIZE_BYTES]) -> Self {
        let mut words = [0u32; 20];
        for (i, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
            words[i] = u32::from_le_bytes(*chunk);
        }
        Self { words }
    }

    /// Reads byte `offset` (relative to byte 0 of the 0x50-byte header).
    #[must_use]
    pub const fn byte_at(&self, offset: usize) -> u8 {
        ((self.words[offset / 4] >> ((offset % 4) * 8)) & 0xff) as u8
    }

    /// Reads little-endian `u16` at byte `offset` (must be 2-byte aligned).
    #[must_use]
    pub const fn u16_at(&self, offset: usize) -> u16 {
        (self.byte_at(offset) as u16) | ((self.byte_at(offset + 1) as u16) << 8)
    }

    // ---- common0 (word 0) ----
    #[must_use]
    pub const fn sph_type(&self) -> u32 {
        self.words[0] & 0x1f
    }
    #[must_use]
    pub const fn version(&self) -> u32 {
        (self.words[0] >> 5) & 0x1f
    }
    #[must_use]
    pub const fn shader_type(&self) -> u32 {
        (self.words[0] >> 10) & 0xf
    }
    #[must_use]
    pub const fn mrt_enable(&self) -> bool {
        ((self.words[0] >> 14) & 1) != 0
    }
    #[must_use]
    pub const fn kills_pixels(&self) -> bool {
        ((self.words[0] >> 15) & 1) != 0
    }
    #[must_use]
    pub const fn does_global_store(&self) -> bool {
        ((self.words[0] >> 16) & 1) != 0
    }
    #[must_use]
    pub const fn sass_version(&self) -> u32 {
        (self.words[0] >> 17) & 0xf
    }
    #[must_use]
    pub const fn geometry_passthrough(&self) -> bool {
        ((self.words[0] >> 24) & 1) != 0
    }
    #[must_use]
    pub const fn does_load_or_store(&self) -> bool {
        ((self.words[0] >> 26) & 1) != 0
    }
    #[must_use]
    pub const fn does_fp64(&self) -> bool {
        ((self.words[0] >> 27) & 1) != 0
    }
    #[must_use]
    pub const fn stream_out_mask(&self) -> u32 {
        (self.words[0] >> 28) & 0xf
    }

    // ---- common1 (word 1) ----
    #[must_use]
    pub const fn shader_local_memory_low_size(&self) -> u32 {
        self.words[1] & 0x00ff_ffff
    }
    #[must_use]
    pub const fn per_patch_attribute_count(&self) -> u32 {
        (self.words[1] >> 24) & 0xff
    }

    // ---- common2 (word 2) ----
    #[must_use]
    pub const fn shader_local_memory_high_size(&self) -> u32 {
        self.words[2] & 0x00ff_ffff
    }
    #[must_use]
    pub const fn threads_per_input_primitive(&self) -> u32 {
        (self.words[2] >> 24) & 0xff
    }

    // ---- common3 (word 3) ----
    #[must_use]
    pub const fn shader_local_memory_crs_size(&self) -> u32 {
        self.words[3] & 0x00ff_ffff
    }
    #[must_use]
    pub const fn output_topology(&self) -> OutputTopology {
        OutputTopology::from_raw((self.words[3] >> 24) & 0xf)
    }

    // ---- common4 (word 4) ----
    #[must_use]
    pub const fn max_output_vertices(&self) -> u32 {
        self.words[4] & 0xfff
    }
    #[must_use]
    pub const fn store_req_start(&self) -> u32 {
        (self.words[4] >> 12) & 0xff
    }
    #[must_use]
    pub const fn store_req_end(&self) -> u32 {
        (self.words[4] >> 24) & 0xff
    }

    /// Total local memory size in bytes.
    #[must_use]
    pub const fn local_memory_size(&self) -> u64 {
        (self.shader_local_memory_low_size() as u64)
            | ((self.shader_local_memory_high_size() as u64) << 24)
    }

    // ---- VTG section (starts at byte offset 0x14 = 20) ----
    // Layout of vtg:
    // +0..+3: ImapSystemValuesA (3 bytes)
    // +3:     imap_systemb (1 byte)
    // +4..+20: imap_generic_vector[16]
    // +20..+22: ImapColor (2 bytes)
    // +22..+24: imap_systemc (u16)
    // +24..+29: ImapFixedFncTexture (5 bytes)
    // +29: ImapReserved (1 byte)
    // +30..+33: OmapSystemValuesA (3 bytes)
    // +33: omap_systemb (1 byte)
    // +34..+50: omap_generic_vector[16]
    // +50..+52: OmapColor (2 bytes)
    // +52..+54: omap_systemc (u16)
    // +54..+59: OmapFixedFncTexture (5 bytes)
    // +59: OmapReserved (1 byte)

    #[must_use]
    pub const fn vtg_imap_systemb_raw(&self) -> u8 {
        self.byte_at(0x14 + 3)
    }

    #[must_use]
    pub const fn vtg_imap_systemc_raw(&self) -> u16 {
        self.u16_at(0x14 + 22)
    }

    #[must_use]
    pub const fn vtg_omap_systemb_raw(&self) -> u8 {
        self.byte_at(0x14 + 33)
    }

    #[must_use]
    pub const fn vtg_omap_systemc_raw(&self) -> u16 {
        self.u16_at(0x14 + 52)
    }

    #[must_use]
    pub const fn vtg_omap_systemc_clip_distances(&self) -> u16 {
        self.vtg_omap_systemc_raw() & 0xff
    }
    #[must_use]
    pub const fn vtg_omap_systemc_point_sprite_s(&self) -> bool {
        ((self.vtg_omap_systemc_raw() >> 8) & 1) != 0
    }
    #[must_use]
    pub const fn vtg_omap_systemc_point_sprite_t(&self) -> bool {
        ((self.vtg_omap_systemc_raw() >> 9) & 1) != 0
    }
    #[must_use]
    pub const fn vtg_omap_systemc_fog_coordinate(&self) -> bool {
        ((self.vtg_omap_systemc_raw() >> 10) & 1) != 0
    }
    #[must_use]
    pub const fn vtg_omap_systemc_tess_u(&self) -> bool {
        ((self.vtg_omap_systemc_raw() >> 12) & 1) != 0
    }
    #[must_use]
    pub const fn vtg_omap_systemc_tess_v(&self) -> bool {
        ((self.vtg_omap_systemc_raw() >> 13) & 1) != 0
    }
    #[must_use]
    pub const fn vtg_omap_systemc_instance_id(&self) -> bool {
        ((self.vtg_omap_systemc_raw() >> 14) & 1) != 0
    }
    #[must_use]
    pub const fn vtg_omap_systemc_vertex_id(&self) -> bool {
        ((self.vtg_omap_systemc_raw() >> 15) & 1) != 0
    }

    #[must_use]
    pub const fn vtg_input_generic(&self, index: usize) -> [bool; 4] {
        let byte = self.byte_at(0x14 + 4 + (index >> 1));
        let data = byte >> ((index % 2) * 4);
        [(data & 1) != 0, (data & 2) != 0, (data & 4) != 0, (data & 8) != 0]
    }

    #[must_use]
    pub const fn vtg_output_generic(&self, index: usize) -> [bool; 4] {
        let byte = self.byte_at(0x14 + 34 + (index >> 1));
        let data = byte >> ((index % 2) * 4);
        [(data & 1) != 0, (data & 2) != 0, (data & 4) != 0, (data & 8) != 0]
    }

    // ---- PS section (starts at byte offset 0x14 = 20) ----
    // Layout of ps:
    // +0..+3: ImapSystemValuesA (3 bytes)
    // +3:     imap_systemb (1 byte)
    // +4..+36: imap_generic_vector[32] (32 bytes, 1 byte per generic)
    // +36..+38: ImapColor (2 bytes)
    // +38..+40: ImapSystemValuesC (2 bytes)
    // +40..+50: ImapFixedFncTexture (10 bytes)
    // +50..+52: ImapReserved (2 bytes)
    // +52..+56: omap.target (u32, word 18)
    // +56..+60: omap flags (u32, word 19): bit 0 = sample_mask, bit 1 = depth

    #[must_use]
    pub const fn ps_imap_systemb_raw(&self) -> u8 {
        self.byte_at(0x14 + 3)
    }

    #[must_use]
    pub const fn ps_omap_target(&self) -> u32 {
        self.words[18]
    }

    #[must_use]
    pub const fn ps_omap_sample_mask(&self) -> bool {
        (self.words[19] & 1) != 0
    }

    #[must_use]
    pub const fn ps_omap_depth(&self) -> bool {
        ((self.words[19] >> 1) & 1) != 0
    }

    #[must_use]
    pub const fn ps_enabled_output_components(&self, rt: u32) -> [bool; 4] {
        let bits = self.ps_omap_target() >> (rt * 4);
        [(bits & 1) != 0, (bits & 2) != 0, (bits & 4) != 0, (bits & 8) != 0]
    }

    #[must_use]
    pub const fn ps_has_output_components(&self, rt: u32) -> bool {
        let bits = self.ps_omap_target() >> (rt * 4);
        (bits & 0xf) != 0
    }

    #[must_use]
    pub const fn ps_generic_input_map(&self, attribute: u32) -> [PixelImap; 4] {
        let raw = self.byte_at(0x14 + 4 + attribute as usize);
        [
            PixelImap::from_raw(raw & 3),
            PixelImap::from_raw((raw >> 2) & 3),
            PixelImap::from_raw((raw >> 4) & 3),
            PixelImap::from_raw((raw >> 6) & 3),
        ]
    }

    #[must_use]
    pub const fn ps_is_generic_vector_active(&self, index: usize) -> bool {
        self.byte_at(0x14 + 4 + index) != 0
    }
}
