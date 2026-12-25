//! The names of methods, from NVIDIA's published class headers.

use std::sync::LazyLock;

/// Methods of a class, each number divided by 4.
pub const METHODS: usize = 0x1000;

/// The names of a class's methods, plus a 512-byte bitset for O(1) known-method checks.
pub struct Names {
    names: [Option<&'static str>; METHODS],
    known: [u8; METHODS / 8],
}

impl Names {
    fn new(text: &'static str) -> Self {
        let mut names = [None; METHODS];
        let mut arrays = Vec::new();
        for line in text.lines().filter(|line| !line.starts_with('#')) {
            let mut fields = line.split(' ');
            let mut field = || fields.next().expect("a line has three fields");
            let method = usize::from_str_radix(field(), 16).expect("a method's number");
            let step: usize = field().parse().expect("the step of an array");
            match step {
                0 => names[method] = Some(field()),
                _ => arrays.push((method, step, field())),
            }
        }
        // The headers do not say how long an array is. It is taken to go on to the next method that is no part of one.
        let single = names;
        for (first, step, name) in arrays {
            for method in (first..METHODS).take_while(|method| single[*method].is_none()) {
                if (method - first).is_multiple_of(step) {
                    names[method] = Some(name);
                }
            }
        }
        let mut known = [0_u8; METHODS / 8];
        for (method, name) in names.iter().enumerate() {
            if name.is_some() {
                known[method >> 3] |= 1_u8 << (method & 7);
            }
        }
        Self { names, known }
    }

    /// The name of a method, or `None` when the header has none.
    #[must_use]
    pub fn get(&self, method: u16) -> Option<&'static str> {
        self.names[usize::from(method) % METHODS]
    }

    /// Whether `method` is known in this class's header (512-byte L1-resident bitset lookup).
    #[must_use]
    #[inline]
    pub const fn is_known(&self, method: usize) -> bool {
        let m = method % METHODS;
        (self.known[m >> 3] >> (m & 7)) & 1 != 0
    }
}

macro_rules! classes {
    ($($(#[$doc:meta])* $name:ident $number:literal $file:literal),*) => {
        /// What a subchannel can be bound to.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[repr(u8)]
        pub enum Class { $($(#[$doc])* $name),* }

        impl Class {
            /// All of them.
            pub const ALL: [Self; [$($number),*].len()] = [$(Self::$name),*];
            /// NVIDIA's number for it.
            #[must_use]
            pub const fn number(self) -> u32 {
                match self { $(Self::$name => $number),* }
            }
            /// The names of its methods.
            #[must_use]
            pub fn names(self) -> &'static Names {
                match self { $(Self::$name => {
                    static NAMES: LazyLock<Names> =
                        LazyLock::new(|| Names::new(include_str!(concat!("classes/", $file, ".txt"))));
                    &NAMES
                })* }
            }
        }
    };
}

classes! {
    /// The channel itself.
    Channel 0xc76f "nvc76f",
    /// Drawing.
    Threed 0xc797 "nvc797",
    /// Computing.
    Compute 0xc7c0 "nvc7c0",
    /// Copies.
    Copy 0xc7b5 "nvc7b5",
    /// Blits.
    Twod 0x902d "nv902d",
    /// Uploads out of the command list. The compute class has the same methods for them, and its names are used.
    Upload 0xa140 "nvc7c0"
}

impl Class {
    /// The class with NVIDIA's number.
    #[must_use]
    pub fn of(number: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|class| class.number() == number)
    }

    /// Fast 512-byte bitset check for whether `method` is a known register of this class.
    #[must_use]
    #[inline]
    pub fn is_known(self, method: usize) -> bool {
        self.names().is_known(method)
    }
}

#[cfg(test)]
mod tests {
    use super::Class;

    #[test]
    fn methods_have_their_names() {
        let name = |class: Class, method| class.names().get(method);
        assert_eq!(name(Class::Channel, 0x1b), Some("SEM_EXECUTE"));
        assert_eq!(name(Class::Threed, 0x674), Some("CLEAR_SURFACE"));
        assert_eq!(name(Class::Threed, 0x8e4 + 15), Some("LOAD_CONSTANT_BUFFER"));
        assert_eq!(name(Class::Compute, 0xb0), Some("SEND_SIGNALING_PCAS2_B"));
        assert_eq!(name(Class::Copy, 0xc0), Some("LAUNCH_DMA"));
        assert_eq!(name(Class::Twod, 0x237), Some("PIXELS_FROM_MEMORY_SRC_Y0_INT"));
        assert_eq!(name(Class::Channel, 1), Some("ILLEGAL"));
        assert_eq!(name(Class::Threed, 0x3e0), None);
        assert_eq!(Class::of(0xa140), Some(Class::Upload));
    }
}
