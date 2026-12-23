//! What [`nx2_formats::open`] refuses before it looks into a file.

use std::path::Path;

/// Writes `bytes` to a file, and says why it is not opened.
fn refusal(name: &str, bytes: &[u8]) -> String {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, bytes).unwrap();
    let why = nx2_formats::open(&path).err().unwrap().to_string();
    std::fs::remove_file(&path).unwrap();
    why
}

#[test]
fn only_its_own_containers_are_opened() {
    // The first bytes decide, and not the name.
    let mut other = vec![0; 20_000];
    other[..4].copy_from_slice(b"PFS0");
    for name in ["package.nsp", "package.nx"] {
        assert!(refusal(name, &other).contains("not a .nx or .nup file"));
    }
    assert!(refusal("empty.nx", &[]).contains("not a .nx or .nup file"));
    assert!(refusal("a.nup", b"NUP\x01rest").contains("not supported yet"));
    assert!(refusal("short.nx", b"NXAR").contains("ends too early"));
    assert!(nx2_formats::open(Path::new(env!("CARGO_MANIFEST_DIR"))).is_err());
    assert!(nx2_formats::open(Path::new("/no/such/file.nx")).is_err());
}
