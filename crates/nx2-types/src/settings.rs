//! What a player can set, from the front end to the services and the renderer.

/// The player's settings. The defaults are the reference. A running console takes changes of [`Settings::docked`] and
/// [`Settings::fps_limit`]; the others are read when it is turned on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    /// In its dock the console draws for a TV, and else for its own screen (`use_docked_mode`).
    pub docked: bool,
    /// The most pictures a second that a game can show, or 0 for no limit (`fps_limit`).
    pub fps_limit: u32,
    /// The size of what the game draws, against what it asks for (`resolution_setup`).
    pub resolution: Resolution,
    /// The filter for textures that are seen at an angle (`max_anisotropy`).
    pub anisotropy: Anisotropy,
    /// What becomes of ASTC textures on a card that cannot read them (`astc_recompression`).
    pub texture_compression: TextureCompression,
    /// How much of the card's memory is used (`vram_usage_mode`).
    pub memory_use: MemoryUse,
    /// Draws whose program is not compiled yet are left out after a short wait (`use_asynchronous_shaders`).
    pub asynchronous_shaders: bool,
    /// How strictly GPU fences wait for the host GPU (`gpu_accuracy`).
    pub gpu_accuracy: GpuAccuracy,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            docked: true,
            fps_limit: 0,
            resolution: Resolution::default(),
            anisotropy: Anisotropy::default(),
            texture_compression: TextureCompression::default(),
            memory_use: MemoryUse::default(),
            asynchronous_shaders: true,
            gpu_accuracy: GpuAccuracy::default(),
        }
    }
}

/// The choices of [`Settings::resolution`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Resolution {
    /// 1/4 of the width and of the height.
    Quarter,
    /// 1/2 of both.
    Half,
    /// 3/4 of both.
    ThreeQuarters,
    /// As the game asks for.
    #[default]
    Native,
    /// 5/4 of both.
    FiveQuarters,
    /// 3/2 of both.
    OneAndAHalf,
    /// Twice both.
    Double,
    /// Three times both.
    Triple,
    /// Four times both.
    Quadruple,
    /// Five times both.
    Quintuple,
    /// Six times both.
    Sextuple,
    /// Seven times both.
    Septuple,
    /// Eight times both.
    Octuple,
}

impl Resolution {
    /// Those that the app offers, from small to large. `nx2emu-dev` takes all. From twice on, a card of 8 GB can run out of
    /// memory, and its driver does not come back from that.
    pub const ALL: [Self; 4] = [Self::Half, Self::ThreeQuarters, Self::Native, Self::OneAndAHalf];

    /// `up_scale` and `down_shift`: a length is multiplied by the first, then shifted right by the second.
    #[must_use]
    pub const fn scale(self) -> (u32, u32) {
        match self {
            Self::Quarter => (1, 2),
            Self::Half => (1, 1),
            Self::ThreeQuarters => (3, 2),
            Self::Native => (1, 0),
            Self::FiveQuarters => (5, 2),
            Self::OneAndAHalf => (3, 1),
            Self::Double => (2, 0),
            Self::Triple => (3, 0),
            Self::Quadruple => (4, 0),
            Self::Quintuple => (5, 0),
            Self::Sextuple => (6, 0),
            Self::Septuple => (7, 0),
            Self::Octuple => (8, 0),
        }
    }
}

/// The choices of [`Settings::anisotropy`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Anisotropy {
    /// What the game asks for, and more at resolutions above the native one.
    #[default]
    Automatic,
    /// What the game asks for.
    Game,
    /// Twice what the game asks for.
    X2,
    /// Four times.
    X4,
    /// Eight times.
    X8,
    /// Sixteen times.
    X16,
}

impl Anisotropy {
    /// All, from the default on.
    pub const ALL: [Self; 6] =
        [Self::Automatic, Self::Game, Self::X2, Self::X4, Self::X8, Self::X16];
}

/// The choices of [`Settings::texture_compression`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextureCompression {
    /// Four bytes a pixel, with the exact colours.
    Uncompressed,
    /// BC1: half a byte a pixel. Where a texture's alpha is below one half, its colour is lost.
    Bc1,
    /// BC3: a byte a pixel.
    #[default]
    Bc3,
}

impl TextureCompression {
    /// Those that the app offers. `nx2emu-dev` takes all.
    pub const ALL: [Self; 2] = [Self::Uncompressed, Self::Bc3];
}

/// The choices of [`Settings::memory_use`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MemoryUse {
    /// Leaves room for other programs.
    #[default]
    Conservative,
    /// Takes nearly all that there is.
    Aggressive,
}

impl MemoryUse {
    /// Both, the default first.
    pub const ALL: [Self; 2] = [Self::Conservative, Self::Aggressive];
}

/// The choices of [`Settings::gpu_accuracy`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuAccuracy {
    /// Faster fence handling; empty sync fences may complete before the host GPU finishes.
    Normal,
    /// Waits for the host GPU before releasing sync fences (upstream default).
    #[default]
    High,
}

impl GpuAccuracy {
    /// Both, in menu order (`Normal`, `High`).
    pub const ALL: [Self; 2] = [Self::Normal, Self::High];
}
