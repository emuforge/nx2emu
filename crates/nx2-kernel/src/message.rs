//! How a message is written: headers, handles, buffers and data.
//!
//! The layout is the one on switchbrew's page about IPC marshalling, as the upstream reference reads and writes it (`hle_ipc.cpp`,
//! `ipc_helpers.h`).

use nx2_types::VAddr;

use crate::ipc::{Buffer, Direction, Protocol};

/// `SFCI` and `SFCO`: the header of a request's data, and of an answer's.
const REQUEST: u32 = u32::from_le_bytes(*b"SFCI");
const ANSWER: u32 = u32::from_le_bytes(*b"SFCO");
/// Bytes of a message in a thread's storage.
pub const SIZE: usize = 0x100;

/// What a message is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Request,
    /// For the session itself.
    Control,
    Close,
}

/// The object of a domain that a message is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Object {
    Request(u32),
    Close(u32),
}

/// A message, taken apart.
#[derive(Debug, PartialEq, Eq)]
pub struct Message {
    /// The message's type, which an answer in the shorter form repeats.
    pub number: u32,
    pub protocol: Protocol,
    pub kind: Kind,
    pub object: Option<Object>,
    /// The objects of the domain that are given as parameters.
    pub objects: Vec<u32>,
    pub command: u32,
    pub pid: bool,
    pub copied: Vec<u32>,
    pub moved: Vec<u32>,
    pub buffers: Vec<Buffer>,
    /// Byte offset and size of the inline C-buffer receive list inside the IPC buffer (mode 1).
    pub inline_receive: Option<(usize, usize)>,
    pub data: Vec<u8>,
}

/// Reads words from the front.
struct Words<'a>(&'a [u32], usize);

impl Words<'_> {
    fn take<const N: usize>(&mut self) -> Option<[u32; N]> {
        let words = self.0.get(self.1..self.1 + N)?.try_into().ok()?;
        self.1 += N;
        Some(words)
    }
    fn list(&mut self, count: u32) -> Option<Vec<u32>> {
        (0..count).map(|_| self.take::<1>().map(|[word]| word)).collect()
    }
}

const fn bits(word: u32, from: u32, count: u32) -> u32 {
    word >> from & ((1 << count) - 1)
}

/// Takes a message apart. `domain` says whether its session is one. Nothing when it is not a message.
pub fn read(words: &[u32], domain: bool) -> Option<Message> {
    let mut at = Words(words, 0);
    let [first, second] = at.take()?;
    let number = bits(first, 0, 16);
    let (protocol, kind) = match number {
        2 => (Protocol::Cmif, Kind::Close),
        4 | 6 => (Protocol::Cmif, Kind::Request),
        5 | 7 => (Protocol::Cmif, Kind::Control),
        15 => (Protocol::Tipc, Kind::Close),
        16.. => (Protocol::Tipc, Kind::Request),
        _ => return None,
    };
    let mut message = Message {
        number,
        protocol,
        kind,
        object: None,
        objects: Vec::new(),
        command: 0,
        pid: false,
        copied: Vec::new(),
        moved: Vec::new(),
        buffers: Vec::new(),
        inline_receive: None,
        data: Vec::new(),
    };
    if kind == Kind::Close {
        return Some(message);
    }
    if second >> 31 == 1 {
        let [handles] = at.take()?;
        message.pid = handles & 1 == 1;
        if message.pid {
            at.take::<2>()?;
        }
        message.copied = at.list(bits(handles, 1, 4))?;
        message.moved = at.list(bits(handles, 5, 4))?;
    }
    let high = |low: u32, high: u32| VAddr(u64::from(low) | u64::from(high) << 32);
    for _ in 0..bits(first, 16, 4) {
        let [about, address] = at.take()?;
        message.buffers.push(Buffer {
            address: high(address, bits(about, 12, 4) | bits(about, 6, 3) << 4),
            size: bits(about, 16, 16).into(),
            direction: Direction::In,
            pointer: true,
        });
    }
    for (count, direction) in [(20, Direction::In), (24, Direction::Out), (28, Direction::InOut)] {
        for _ in 0..bits(first, count, 4) {
            let [size, address, about] = at.take()?;
            message.buffers.push(Buffer {
                address: high(address, bits(about, 28, 4) | bits(about, 2, 3) << 4),
                size: high(size, bits(about, 24, 4)).0,
                direction,
                pointer: false,
            });
        }
    }
    let size = bits(second, 0, 10) as usize;
    let mut pointers = Words(words, at.1 + size);
    // C-descriptor receive list flags: 0 = none, 1 = inline receive buffer at the end of raw data,
    // 2 = one C-descriptor, 3..=15 = (flags - 2) C-descriptors.
    let c_flags = bits(second, 10, 4);
    let count = match c_flags {
        0 => 0,
        1 => {
            let offset_bytes = (at.1 + size) * 4;
            let total_bytes = words.len() * 4;
            if offset_bytes < total_bytes {
                message.inline_receive = Some((offset_bytes, total_bytes - offset_bytes));
            }
            0
        }
        2 => 1,
        count => count - 2,
    };
    for _ in 0..count {
        let [address, about] = pointers.take()?;
        message.buffers.push(Buffer {
            address: high(address, bits(about, 0, 16)),
            size: bits(about, 16, 16).into(),
            direction: Direction::Out,
            pointer: true,
        });
    }
    let mut data = words.get(at.1..at.1 + size)?;
    if protocol == Protocol::Tipc {
        message.command = number - 16;
    } else {
        // 16 bytes of the size are there to begin at a multiple of 16.
        let begin = at.1.next_multiple_of(4);
        data = words.get(begin..begin + size.checked_sub(4)?)?;
        if domain && kind == Kind::Request {
            let ([about, object, ..], rest) = data.split_first_chunk::<4>()?;
            data = rest;
            message.object = Some(match bits(*about, 0, 8) {
                1 => Object::Request(*object),
                2 => Object::Close(*object),
                _ => return None,
            });
            if message.object == Some(Object::Close(*object)) {
                return Some(message);
            }
            // Their numbers are behind the data.
            let (its, after) =
                data.split_at_checked((bits(*about, 16, 16) as usize).div_ceil(4))?;
            message.objects = after.get(..bits(*about, 8, 8) as usize)?.to_vec();
            data = its;
        }
        let ([magic, _, command, _], rest) = data.split_first_chunk::<4>()?;
        if *magic != REQUEST {
            return None;
        }
        (message.command, data) = (*command, rest);
    }
    message.data = bytemuck::cast_slice(data).to_vec();
    Some(message)
}

/// An answer, before it is written.
#[derive(Debug, Default)]
pub struct Answer {
    pub result: u32,
    pub data: Vec<u8>,
    pub copied: Vec<u32>,
    pub moved: Vec<u32>,
    /// The domain's new objects, when the request was for one of its objects.
    pub objects: Option<Vec<u32>>,
}

/// Writes the answer to a message.
pub fn write(message: &Message, answer: &Answer) -> Vec<u32> {
    let data = answer.data.chunks(4).map(|part| {
        let mut word = [0; 4];
        word[..part.len()].copy_from_slice(part);
        u32::from_le_bytes(word)
    });
    let mut words = vec![0; 2];
    let handles = answer.copied.len() + answer.moved.len();
    if handles > 0 {
        words.push((answer.copied.len() << 1 | answer.moved.len() << 5) as u32);
        words.extend(answer.copied.iter().chain(&answer.moved));
    }
    let begin = words.len();
    if message.protocol == Protocol::Tipc {
        // One word for the result (upstream row N22).
        words[0] = message.number;
        words.push(answer.result);
        words.extend(data);
        words[1] = (words.len() - begin) as u32;
    } else {
        words.resize(begin.next_multiple_of(4), 0);
        let padding = words.len() - begin;
        if let Some(objects) = &answer.objects {
            words.extend([objects.len() as u32, 0, 0, 0]);
        }
        words.extend([ANSWER, 0, answer.result, 0]);
        words.extend(data);
        words.extend(answer.objects.iter().flatten());
        words[1] = (words.len() - begin - padding + 4) as u32;
    }
    words[1] |= u32::from(handles > 0) << 31;
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shorter_form_has_its_command_in_the_type() {
        // GetService of `sm:`, with the name as its data.
        let words = [17, 2, 0x6c70_7061, 0x454f_7465, 0, 0];
        let message = read(&words, false).unwrap();
        assert_eq!((message.protocol, message.kind), (Protocol::Tipc, Kind::Request));
        assert_eq!((message.command, &*message.data), (1, b"appletOE".as_slice()));
        let answer = Answer { moved: vec![0x1234], ..Answer::default() };
        assert_eq!(write(&message, &answer), [17, 1 << 31 | 1, 1 << 5, 0x1234, 0]);
    }

    #[test]
    fn all_parts_of_a_message_are_read() {
        let first = 4 | 1 << 16 | 1 << 20 | 1 << 24 | 1 << 28;
        let mut words = vec![first, 10 | 3 << 10 | 1 << 31];
        // The process, a copied handle and a moved one.
        words.extend([1 | 1 << 1 | 1 << 5, 0, 0, 0xaa, 0xbb]);
        // 0x20 bytes at 0x35_1000_0000.
        words.extend([0x20 << 16 | 5 << 12 | 3 << 6, 0x1000_0000]);
        for n in 1..=3 {
            words.extend([n * 0x100, n * 0x1000, 5 << 28 | 3 << 2 | 1 << 24]);
        }
        assert_eq!(words.len(), 18);
        words.extend([0, 0, REQUEST, 0, 77, 0, 1, 2, 0, 0]);
        words.extend([0x4000, 0x40 << 16 | 0x35]);
        let message = read(&words, false).unwrap();
        assert!(message.pid);
        assert_eq!((&*message.copied, &*message.moved), ([0xaa].as_slice(), [0xbb].as_slice()));
        assert_eq!((message.command, &*message.data), (77, [1, 0, 0, 0, 2, 0, 0, 0].as_slice()));
        let buffers: Vec<_> =
            message.buffers.iter().map(|b| (b.address.0, b.size, b.direction, b.pointer)).collect();
        let part = 0x35_0000_0000;
        let mapped =
            |n: u64, direction| (part + n * 0x1000, (1 << 32) + n * 0x100, direction, false);
        assert_eq!(
            buffers,
            [
                (part + 0x1000_0000, 0x20, Direction::In, true),
                mapped(1, Direction::In),
                mapped(2, Direction::Out),
                mapped(3, Direction::InOut),
                (part + 0x4000, 0x40, Direction::Out, true),
            ]
        );
        // One that is cut off is no message.
        assert_eq!(read(&words[..19], false), None);
    }

    #[test]
    fn a_domain_names_the_object_and_gives_new_ones() {
        let mut words = vec![4, 14, 0, 0, 1 | 1 << 8 | 20 << 16, 3, 0, 0];
        words.extend([REQUEST, 0, 9, 0, 0xabcd, 2]);
        words.resize(24, 0);
        let message = read(&words, true).unwrap();
        assert_eq!((message.object, message.command), (Some(Object::Request(3)), 9));
        assert_eq!((&*message.data, &*message.objects), (&[0xcd, 0xab, 0, 0][..], &[2][..]));
        let answer = Answer { objects: Some(vec![4]), data: vec![7], ..Answer::default() };
        let written = write(&message, &answer);
        assert_eq!(written, [0, 14, 0, 0, 1, 0, 0, 0, ANSWER, 0, 0, 0, 7, 4]);
        words[4] = 2;
        assert_eq!(read(&words, true).unwrap().object, Some(Object::Close(3)));
    }

    #[test]
    fn c_buffer_mode_1_records_inline_receive_area() {
        // Request with 0 X/A/B/W descriptors, 8 raw data words, and C-descriptor mode 1 (inline).
        let mut words = vec![4, 8 | (1 << 10), 0, 0, REQUEST, 0, 5, 0, 0, 0];
        words.resize(64, 0);
        let message = read(&words, false).unwrap();
        assert_eq!(message.command, 5);
        assert_eq!(message.inline_receive, Some((10 * 4, (64 - 10) * 4)));
    }
}
