//! NPDM and NSO files that are made here.

use std::io::Read;

use nx2_formats::{AddressSpaceSize, Npdm, Nso, Segment, ServiceAccess};
use sha2::{Digest, Sha256};

fn put(bytes: &mut [u8], at: usize, value: &[u8]) {
    bytes[at..at + value.len()].copy_from_slice(value);
}

fn put32(bytes: &mut [u8], at: usize, value: u32) {
    put(bytes, at, &value.to_le_bytes());
}

/// A `main.npdm` with a signature area of `signature` bytes.
fn npdm(signature: usize) -> Vec<u8> {
    let acid = 0x80;
    let aci = acid + signature + 0x40;
    let mut bytes = vec![0; aci + 0x70];
    put(&mut bytes, 0, b"META");
    put(&mut bytes, 0xc, &[0x37, 0, 44, 2]);
    put32(&mut bytes, 0x14, 0x20_0000);
    put32(&mut bytes, 0x1c, 0x10_0000);
    put(&mut bytes, 0x20, b"Application");
    put32(&mut bytes, 0x70, aci as u32);
    put32(&mut bytes, 0x78, acid as u32);
    put(&mut bytes, acid + signature, b"ACID");
    put(&mut bytes, aci, b"ACI0");
    put(&mut bytes, aci + 0x10, &0x1234_5678_u64.to_le_bytes());
    for (at, value) in
        [(0x20, 0x40), (0x24, 0x1c), (0x28, 0x5c), (0x2c, 11), (0x30, 0x68), (0x34, 8)]
    {
        put32(&mut bytes, aci + at, value);
    }
    put(&mut bytes, aci + 0x44, &0x8000_0000_0000_0001_u64.to_le_bytes());
    put(&mut bytes, aci + 0x5c, b"\x05vi:abc");
    put(&mut bytes, aci + 0x63, b"\x82abc");
    put32(&mut bytes, aci + 0x68, 0x0300_43f7);
    put32(&mut bytes, aci + 0x6c, 0xffff_ffff);
    bytes
}

#[test]
fn reads_metadata_with_both_signature_sizes() {
    for (signature, switch_2) in [(0x200, false), (0x300, true)] {
        let npdm = Npdm::read(&npdm(signature)).unwrap();
        assert_eq!(npdm.switch_2, switch_2);
        assert_eq!(npdm.name, "Application");
        assert_eq!(npdm.program_id, 0x1234_5678);
        assert!(npdm.is_64_bit);
        assert_eq!(npdm.address_space, AddressSpaceSize::Bits39);
        assert_eq!((npdm.main_thread_priority, npdm.main_thread_core), (44, 2));
        assert_eq!(npdm.main_thread_stack_size, 0x10_0000);
        assert_eq!(npdm.system_resource_size, 0x20_0000);
        assert_eq!(npdm.file_permissions, 0x8000_0000_0000_0001);
        assert_eq!(npdm.capabilities, [0x0300_43f7, 0xffff_ffff]);
        let service = |name: &str, offers| ServiceAccess { name: name.into(), offers };
        assert_eq!(npdm.services, [service("vi:abc", false), service("abc", true)]);
    }
}

#[test]
fn metadata_that_lies_is_refused_without_a_panic() {
    let good = npdm(0x300);
    assert!((0..good.len()).all(|len| Npdm::read(&good[..len]).is_err()));
    for at in 0..good.len() {
        for value in [0u32, 1, 0x7fff_ffff, 0xffff_ffff] {
            let mut bad = good.clone();
            let width = 4.min(bad.len() - at);
            put(&mut bad, at, &value.to_le_bytes()[..width]);
            let _ = Npdm::read(&bad);
        }
    }
}

const TEXT: &[u8] = b"code that is not packed";

/// LZ4 of 100 times `a`: a literal, then a match of 94 one byte back, then five literals.
const PACKED: [u8; 10] = [0x1f, b'a', 1, 0, 75, 0x50, b'a', b'a', b'a', b'a'];

/// A module with text as it is, packed constants and no variables, with hashes for the first two.
fn module() -> Vec<u8> {
    let mut packed = PACKED.to_vec();
    packed.push(b'a');
    let mut bytes = vec![0; 0x100];
    put(&mut bytes, 0, b"NSO0");
    put32(&mut bytes, 0xc, 0b01_1010);
    let rodata_at = 0x100 + TEXT.len() as u32;
    let rows = [
        (0x10, [0x100, 0, TEXT.len() as u32]),
        (0x20, [rodata_at, 0x1000, 100]),
        (0x30, [rodata_at, 0x2000, 0]),
    ];
    for (at, row) in rows {
        for (i, value) in row.into_iter().enumerate() {
            put32(&mut bytes, at + i * 4, value);
        }
    }
    put32(&mut bytes, 0x3c, 0x30);
    put(&mut bytes, 0x40, &[7; 32]);
    put32(&mut bytes, 0x60, TEXT.len() as u32);
    put32(&mut bytes, 0x64, packed.len() as u32);
    put(&mut bytes, 0xa0, &Sha256::digest(TEXT));
    put(&mut bytes, 0xc0, &Sha256::digest([b'a'; 100]));
    bytes.extend(TEXT);
    bytes.extend(packed);
    bytes
}

/// The same with the constants packed by ZBIC.
fn zbic_module() -> Vec<u8> {
    let packed = include_bytes!("zbic/small.zbic");
    let mut frame = &include_bytes!("zbic/small.zst")[..];
    let mut data = Vec::new();
    ruzstd::decoding::StreamingDecoder::new(&mut frame).unwrap().read_to_end(&mut data).unwrap();
    let mut bytes = module();
    bytes.truncate(0x100 + TEXT.len());
    put32(&mut bytes, 0xc, 0b1001_1010);
    put32(&mut bytes, 0x28, data.len() as u32);
    put32(&mut bytes, 0x34, 0x10_0000);
    put32(&mut bytes, 0x64, packed.len() as u32);
    put(&mut bytes, 0xc0, &Sha256::digest(&data));
    bytes.extend(packed);
    bytes
}

#[test]
fn unpacks_a_module_with_zbic() {
    let good = zbic_module();
    let nso = Nso::read(&good).unwrap();
    assert_eq!(&nso.image[..TEXT.len()], TEXT);
    // Its hash is checked, too.
    let mut bad = good.clone();
    bad[0xc0] ^= 1;
    assert!(refusal(bad).contains("checksum"));
    let mut bad = good.clone();
    put32(&mut bad, 0x28, nso.rodata.size - 1);
    assert!(refusal(bad).contains("more than it should"));
    assert!((0..good.len()).all(|len| Nso::read(&good[..len].to_vec()).is_err()));
}

fn refusal(bytes: Vec<u8>) -> String {
    Nso::read(&bytes).err().unwrap().to_string()
}

#[test]
fn unpacks_a_module_into_its_image() {
    let nso = Nso::read(&module()).unwrap();
    assert_eq!(nso.build_id, [7; 32]);
    assert_eq!(nso.text, Segment { offset: 0, size: TEXT.len() as u32 });
    assert_eq!(nso.rodata, Segment { offset: 0x1000, size: 100 });
    assert_eq!((nso.data, nso.bss_size), (Segment { offset: 0x2000, size: 0 }, 0x30));
    assert_eq!(nso.image.len(), 0x2000);
    assert_eq!(&nso.image[..TEXT.len()], TEXT);
    assert_eq!(nso.image[0x1000..0x1064], [b'a'; 100]);
    assert!(nso.image[0x1064..].iter().all(|byte| *byte == 0));
}

#[test]
fn refuses_modules_that_lie() {
    let changed = |at: usize, value: u32| {
        let mut bytes = module();
        put32(&mut bytes, at, value);
        bytes
    };
    assert!(refusal(changed(0x100, 0)).contains("checksum"));
    assert!(refusal(changed(0x28, 99)).contains("unpack"));
    // More than so few bytes can hold, places that overlap or are no page's, and more memory than there is.
    assert!(refusal(changed(0x28, 0x7000_0000)).contains("less than it says"));
    assert!(refusal(changed(0x24, 0)).contains("places"));
    assert!(refusal(changed(0x24, 0x1001)).contains("places"));
    assert!(refusal(changed(0x34, 0xffff_f000)).contains("too large"));
    assert!(refusal(changed(0x3c, 0xffff_ffff)).contains("too large"));
    assert!(refusal(changed(0x60, 0xffff_ffff)).contains("too early"));
    assert!(refusal(changed(0xc, 0b1001_1010)).contains("ZBIC"));
    let good = module();
    assert!((0..good.len()).all(|len| Nso::read(&good[..len].to_vec()).is_err()));
}
