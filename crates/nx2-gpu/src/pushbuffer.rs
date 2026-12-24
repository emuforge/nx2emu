//! Turns the words of command lists into methods. It knows nothing of what a method does, so that it can go on another
//! thread later.
//!
//! The forms of a header are from NVIDIA's `clc76f.h`, and that a header's count goes on into the next entry from its
//! `dev_pbdma.ref.txt` (open-gpu-doc).

/// A GPFIFO entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry(pub u64);

impl Entry {
    /// Where its words are.
    #[must_use]
    pub const fn address(self) -> u64 {
        self.0 & 0xff_ffff_fffc
    }
    /// How many words it has.
    #[must_use]
    pub const fn size(self) -> u64 {
        self.0 >> 42 & 0x1f_ffff
    }
    /// It is only read when the subdevice matches.
    #[must_use]
    pub const fn conditional(self) -> bool {
        self.0 & 1 == 1
    }
    /// It is fetched only once the engines are done with what came before it (`NVC56F_GP_ENTRY1_SYNC_WAIT`). The others can
    /// be fetched together with the one before.
    #[must_use]
    pub const fn waits(self) -> bool {
        self.0 >> 63 == 1
    }
    /// What it does when it has no words: 0 is nothing.
    #[must_use]
    pub const fn opcode(self) -> u8 {
        (self.0 >> 32) as u8
    }
}

/// A value for a method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Method {
    /// The subchannel.
    pub subchannel: u8,
    /// The method's number divided by 4.
    pub method: u16,
    /// The value.
    pub value: u32,
    /// No more values follow from the same header.
    pub last: bool,
}

/// What a word was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// A header, or nothing.
    Nothing,
    /// A value.
    Method(Method),
    /// The rest of this entry does not count.
    EndOfEntry,
    /// A header of a form that is not understood.
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Increase {
    Always,
    Once,
    Never,
}

/// Where a channel is between two words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parser {
    method: u16,
    subchannel: u8,
    left: u32,
    increase: Increase,
}

impl Default for Parser {
    fn default() -> Self {
        Self { method: 0, subchannel: 0, left: 0, increase: Increase::Never }
    }
}

impl Parser {
    /// One that still needs `left` values for a method.
    #[must_use]
    pub fn inside(subchannel: u8, method: u16, left: u32, increasing: bool, once: bool) -> Self {
        let increase = match (increasing, once) {
            (false, _) => Increase::Never,
            (true, true) => Increase::Once,
            (true, false) => Increase::Always,
        };
        Self { method, subchannel, left, increase }
    }

    /// How many values the last header still needs.
    #[must_use]
    pub const fn left(&self) -> u32 {
        self.left
    }

    /// Takes the next word.
    pub fn step(&mut self, word: u32) -> Step {
        if self.left > 0 {
            self.left -= 1;
            let (subchannel, method) = (self.subchannel, self.method);
            match self.increase {
                Increase::Always => self.method = (self.method + 1) & 0xfff,
                Increase::Once => {
                    self.method = (self.method + 1) & 0xfff;
                    self.increase = Increase::Never;
                }
                Increase::Never => {}
            }
            return Step::Method(Method { subchannel, method, value: word, last: self.left == 0 });
        }
        let count = word >> 16 & 0x1fff;
        self.subchannel = (word >> 13 & 7) as u8;
        self.method = (word & 0xfff) as u16;
        // The old forms have the method in bytes and a shorter count. A word of zero is one of them, with no values.
        let old = (word >> 16 & 3) == 0;
        (self.increase, self.left) = match word >> 29 {
            0 | 2 if old => {
                self.method = (word >> 2 & 0x7ff) as u16;
                let increase = if word >> 29 == 0 { Increase::Always } else { Increase::Never };
                (increase, word >> 18 & 0x7ff)
            }
            1 => (Increase::Always, count),
            3 => (Increase::Never, count),
            5 => (Increase::Once, count),
            4 => {
                let (subchannel, method) = (self.subchannel, self.method);
                return Step::Method(Method { subchannel, method, value: count, last: true });
            }
            7 => return Step::EndOfEntry,
            // Masks of subdevices (0 with a third part), and what is reserved.
            _ => return Step::Unknown,
        };
        Step::Nothing
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(words: &[u32]) -> Vec<(u8, u16, u32, bool)> {
        let mut parser = Parser::default();
        let step = |word: &u32| match parser.step(*word) {
            Step::Method(m) => Some((m.subchannel, m.method, m.value, m.last)),
            Step::Nothing => None,
            other => panic!("{other:?}"),
        };
        words.iter().filter_map(step).collect()
    }

    #[test]
    fn each_form_of_a_header_counts_its_method_in_its_way() {
        let header = |form: u32, count: u32| form << 29 | count << 16 | 2 << 13 | 0x123;
        assert_eq!(
            all(&[
                header(1, 2),
                7,
                8,
                header(3, 2),
                7,
                8,
                header(5, 3),
                7,
                8,
                9,
                header(4, 0x1fff)
            ]),
            [
                (2, 0x123, 7, false),
                (2, 0x124, 8, true),
                (2, 0x123, 7, false),
                (2, 0x123, 8, true),
                (2, 0x123, 7, false),
                (2, 0x124, 8, false),
                (2, 0x124, 9, true),
                (2, 0x123, 0x1fff, true),
            ]
        );
        // The old forms: a method in bytes, and a count from bit 18.
        let old = |form: u32| form << 29 | 2 << 18 | 1 << 13 | 0x10c;
        assert_eq!(
            all(&[0, old(0), 5, 6, old(2), 5, 6]),
            [(1, 0x43, 5, false), (1, 0x44, 6, true), (1, 0x43, 5, false), (1, 0x43, 6, true)]
        );
    }

    #[test]
    fn a_header_without_values_does_nothing_and_unknown_forms_say_so() {
        assert_eq!(all(&[1 << 29 | 0x100, 1 << 29 | 1 << 16 | 0x40, 3]), [(0, 0x40, 3, true)]);
        assert_eq!(Parser::default().step(7 << 29), Step::EndOfEntry);
        for word in [6 << 29, 1 << 16, 2 << 29 | 1 << 16] {
            assert_eq!(Parser::default().step(word), Step::Unknown);
        }
    }

    #[test]
    fn an_entry_has_its_address_size_and_opcode() {
        let entry = Entry(0x55 << 42 | 1 << 41 | 0x12_3456_7894);
        assert_eq!((entry.address(), entry.size()), (0x12_3456_7894, 0x55));
        assert!(Entry(1).conditional() && Entry(2 << 32).opcode() == 2);
    }
}
