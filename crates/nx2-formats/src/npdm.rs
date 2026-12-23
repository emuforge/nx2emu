//! `main.npdm`: what a program is allowed to do, and how its process is made.

use crate::OpenError;
use crate::bytes::{Fault, Fields, Result, check};

/// The addresses that a process can have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddressSpaceSize {
    /// 32 bits.
    Bits32,
    /// 36 bits.
    Bits36,
    /// 32 bits, without the region for aliases.
    Bits32NoAlias,
    /// 39 bits.
    Bits39,
}

/// A service that the program may open, or offer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServiceAccess {
    /// Its name. A `*` at the end stands for any.
    pub name: String,
    /// The program offers it, and does not open it.
    pub offers: bool,
}

/// A program's metadata.
#[derive(Clone, Debug)]
pub struct Npdm {
    /// The program's name for itself.
    pub name: String,
    /// The program's number.
    pub program_id: u64,
    /// All flags of the process, as they are in the file.
    pub flags: u8,
    /// Whether the program is A64 code. A32 code is not supported anywhere in nx2emu.
    pub is_64_bit: bool,
    /// The size of its address space.
    pub address_space: AddressSpaceSize,
    /// The first thread's priority: 0 is the most urgent, 63 the least.
    pub main_thread_priority: u8,
    /// The first thread's core.
    pub main_thread_core: u8,
    /// The first thread's stack in bytes.
    pub main_thread_stack_size: u32,
    /// Memory that is set aside for the kernel's own use for this process.
    pub system_resource_size: u32,
    /// Which part of the console's memory it gets: 0 is the one for applications.
    pub pool: u8,
    /// What it may do with files.
    pub file_permissions: u64,
    /// What it may do with the kernel, one descriptor each.
    pub capabilities: Vec<u32>,
    /// The services it names.
    pub services: Vec<ServiceAccess>,
    /// Whether it has the Switch 2's layout, with a longer signature.
    pub switch_2: bool,
}

/// No real program has more descriptors than this.
const MAX_CAPABILITIES: u32 = 0x1000;

impl Npdm {
    /// Parses a whole `main.npdm`.
    pub fn read(bytes: &[u8]) -> std::result::Result<Self, OpenError> {
        Self::parse(bytes).map_err(|why| OpenError(format!("main.npdm: {why}")))
    }

    pub(crate) fn parse(bytes: &[u8]) -> Result<Self> {
        let all = Fields(bytes);
        check(all.bytes(0, 4)? == b"META", "a main.npdm that is none")?;
        let flags = all.u8(0xc)?;
        let address_space = match flags >> 1 & 7 {
            0 => AddressSpaceSize::Bits32,
            1 => AddressSpaceSize::Bits36,
            2 => AddressSpaceSize::Bits32NoAlias,
            3 => AddressSpaceSize::Bits39,
            _ => return Err(Fault::Damaged("a main.npdm with an unknown address space")),
        };
        // What the program may have (ACID, signed) and what it asks for (ACI0).
        let (aci_at, acid_at) = (u64::from(all.u32(0x70)?), u64::from(all.u32(0x78)?));
        // The signature and its key are 0x200 bytes on the Switch and 0x300 on the Switch 2.
        let magic = |len: u64| all.bytes(acid_at + len, 4).is_ok_and(|magic| magic == b"ACID");
        let switch_2 = !magic(0x200);
        check(!switch_2 || magic(0x300), "a main.npdm without its limits")?;
        let acid = all.part(acid_at + if switch_2 { 0x300 } else { 0x200 }, 0x40)?;
        let aci = all.part(aci_at, 0x40)?;
        check(aci.bytes(0, 4)? == b"ACI0", "a main.npdm without its rights")?;
        // Places in it count from its start.
        let part = |at| Ok::<_, Fault>((aci_at + u64::from(aci.u32(at)?), aci.u32(at + 4)?));
        let (files_at, _) = part(0x20)?;
        let (services_at, services_len) = part(0x28)?;
        let (capabilities_at, capabilities_len) = part(0x30)?;
        if capabilities_len > MAX_CAPABILITIES * 4 {
            return Err(Fault::TooLarge("the list of rights in its main.npdm"));
        }
        let capabilities = all.bytes(capabilities_at, (capabilities_len & !3).into())?;
        let name: [u8; 16] = all.array(0x20)?;
        Ok(Self {
            name: until_nul(&name),
            program_id: aci.u64(0x10)?,
            flags,
            is_64_bit: flags & 1 != 0,
            address_space,
            main_thread_priority: all.u8(0xe)?,
            main_thread_core: all.u8(0xf)?,
            main_thread_stack_size: all.u32(0x1c)?,
            system_resource_size: all.u32(0x14)?,
            pool: (acid.u32(0xc)? >> 2 & 0xf) as u8,
            file_permissions: all.u64(files_at + 4)?,
            capabilities: capabilities
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect(),
            services: services(all.part(services_at, services_len.into())?)?,
            switch_2,
        })
    }
}

fn until_nul(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|byte| *byte == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Each entry is a byte with the length of the name less one, and bit 7 for a service that is offered.
fn services(list: Fields<'_>) -> Result<Vec<ServiceAccess>> {
    let mut found = Vec::new();
    let mut at = 0;
    while at < list.0.len() as u64 {
        let control = list.u8(at)?;
        let len = u64::from(control & 7) + 1;
        let name = until_nul(list.bytes(at + 1, len)?);
        found.push(ServiceAccess { name, offers: control & 0x80 != 0 });
        at += 1 + len;
    }
    Ok(found)
}
