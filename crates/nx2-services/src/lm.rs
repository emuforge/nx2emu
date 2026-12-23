//! `lm`: what the game writes to its log. Its text goes into ours.

use std::collections::HashMap;

use crate::framework::{Answer, Call, Command, Interface, done, named, real};

/// `lm`.
pub struct LogManager;

impl LogManager {
    fn open_logger(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(Logger::default())
    }
}

impl Interface for LogManager {
    const NAME: &'static str = "lm";
    const CMIF: &'static [Command<Self>] = &[real(0, "OpenLogger", 0, 0, Self::open_logger)];
}

/// `ILogger`. A message comes in packets: a header of 24 bytes, then fields with key, size and value.
#[derive(Default)]
pub struct Logger {
    /// Messages whose last packet has not come, by process, thread, severity and verbosity.
    open: HashMap<[u8; 18], Vec<u8>>,
}

const HEADER: usize = 0x18;
/// Bytes of a message that are kept.
const LONGEST: usize = 1 << 20;
const SEVERITIES: [&str; 5] = ["trace", "info", "warning", "error", "fatal"];

impl Logger {
    fn log(&mut self, call: &mut Call<'_>) -> Answer {
        let packet = call.read(0)?;
        if packet.len() < HEADER {
            return done();
        }
        let (header, fields) = packet.split_at(HEADER);
        let (first, last) = (header[16] & 1 != 0, header[16] & 2 != 0);
        let mut key = [0; 18];
        key[..16].copy_from_slice(&header[..16]);
        key[16..].copy_from_slice(&header[18..20]);
        if first {
            self.open.insert(key, Vec::new());
        }
        let Some(message) = self.open.get_mut(&key) else { return done() };
        if message.len() + fields.len() <= LONGEST {
            message.extend_from_slice(fields);
        }
        if last {
            let message = self.open.remove(&key).unwrap_or_default();
            let severity = SEVERITIES.get(usize::from(key[16])).unwrap_or(&"unknown");
            call.journal.say(format!("the game's log, {severity}: {}", describe(&message)));
        }
        done()
    }
    fn set_destination(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
}

/// A number in groups of seven bits, the lowest first.
fn number(data: &mut &[u8]) -> Option<usize> {
    let mut value = 0;
    for shift in (0..56).step_by(7) {
        let (byte, rest) = data.split_first()?;
        *data = rest;
        value |= usize::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            break;
        }
    }
    Some(value)
}

fn describe(mut fields: &[u8]) -> String {
    let (mut place, mut text) = (Vec::new(), String::new());
    while let (Some(key), Some(size)) = (number(&mut fields), number(&mut fields)) {
        let (value, rest) = fields.split_at(size.min(fields.len()));
        fields = rest;
        let string = || String::from_utf8_lossy(value).trim_end().to_owned();
        match key {
            2 => text = string(),
            3 => place.push(format!(
                "line {}",
                u32::from_le_bytes(std::array::from_fn(|i| value.get(i).copied().unwrap_or(0)))
            )),
            4..=7 | 10 => place.push(string()),
            _ => {}
        }
    }
    place.retain(|p| !p.is_empty());
    if place.is_empty() { text } else { format!("[{}] {text}", place.join(", ")) }
}

impl Interface for Logger {
    const NAME: &'static str = "ILogger";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "Log", 0, 0, Self::log),
        real(1, "SetDestination", 4, 0, Self::set_destination),
        named(2, "TransmitHashedLog"),
        named(3, "DevNotify"),
        named(11, "Unknown11"),
    ];
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction::In;
    use nx2_types::VAddr;

    use super::*;
    use crate::testing::{AT, FakeKernel, Probe, buffer};

    fn packet(flags: u8, fields: &[u8]) -> Vec<u8> {
        let mut packet = vec![0; HEADER];
        packet[16] = flags;
        packet[18] = 2;
        packet.extend_from_slice(fields);
        packet
    }

    #[test]
    fn a_message_in_two_packets_is_one_line() {
        let kernel = &mut FakeKernel::new();
        let mut lm = Probe::new(LogManager);
        let mut logger: Probe<Logger> = lm.opens(kernel, 0, &[]);
        lm.all_tried(kernel);
        let first = packet(1, b"\x06\x03snd\x03\x04\x07\0\0\0\x02\x0bhel");
        let last = packet(2, b"lo world\x02");
        for data in [first, last, packet(2, b"\x02\x01x"), vec![1, 2, 3]] {
            kernel.space.copy_in(VAddr(AT), &data).expect("mapped");
            let size = data.len() as u64;
            logger.gives_with(kernel, 0, &[], &[buffer(0, size, In, false)], &[]);
        }
        logger.gives(kernel, 1, &[0xff, 0xff, 0, 0], &[]);
        let lines = logger.journal.take_lines();
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0], "the game's log, warning: [snd, line 7] hello world");
        logger.all_tried(kernel);
    }

    #[test]
    fn a_broken_message_ends_the_reading() {
        for broken in [
            &b"\x02"[..],
            b"\x02\xff\xff\xff",
            b"\x03\x01\x01",
            b"\xff\xff\xff\xff\xff\xff\xff\xff\xff",
        ] {
            let _ = describe(broken);
        }
        assert_eq!(describe(b"\x02\x7fshort"), "short");
    }
}
