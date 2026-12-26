//! Unit and integration tests for `nx2emu-lab`.

use std::path::{Path, PathBuf};

use forge_lab::report::{Outcome, Stage};
use nx2_core::SoundOut;

use crate::identify::{TitleIdentity, find_games, is_media_file, release_word};
use crate::session::{
    JPEG_QUALITY, PeakSoundOut, encode_jpeg_rgba, pad_for_buttons, print_of_rgba,
};
use crate::sweep::{
    EMULATOR_ID, Record, SYSTEM_ID, check_not_blocked, pack_with_commit, summarize_records,
    unattended_buttons,
};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("nx2emu-lab-test-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn release_word_normalizes_versions_to_valid_tokens() {
    assert_eq!(release_word(None), "0");
    assert_eq!(release_word(Some("")), "0");
    assert_eq!(release_word(Some("1.0.0")), "1-0-0");
    assert_eq!(release_word(Some(" 2.3.1-Beta ")), "2-3-1-beta");
    assert_eq!(release_word(Some("!!!")), "0");
}

#[test]
fn media_discovery_accepts_only_nx_and_nup_containers() {
    let dir = temp_dir("media");
    let nx = dir.join("game.nx");
    let nup = dir.join("sub").join("update.NUP");
    let nsp = dir.join("refused.nsp");
    std::fs::create_dir_all(nup.parent().unwrap()).unwrap();
    std::fs::write(&nx, b"nx").unwrap();
    std::fs::write(&nup, b"nup").unwrap();
    std::fs::write(&nsp, b"nsp").unwrap();

    assert!(is_media_file(&nx));
    assert!(is_media_file(&nup));
    assert!(!is_media_file(&nsp));

    let found = find_games(&[dir.to_string_lossy().into_owned()]).expect("discover media");
    assert_eq!(found, vec![nx, nup]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn all_switch2_buttons_and_aliases_map_to_pad_bits() {
    let pad = pad_for_buttons(&[
        "a".into(),
        "b".into(),
        "x".into(),
        "y".into(),
        "plus".into(),
        "minus".into(),
        "zl".into(),
        "zr".into(),
        "up".into(),
        "right".into(),
    ])
    .expect("valid buttons");
    assert_ne!(pad.buttons, 0);
    assert!(pad_for_buttons(&["start".into(), "select".into()]).is_ok());
    assert!(pad_for_buttons(&["not_a_button".into()]).is_err());
}

#[test]
fn peak_sound_out_tracks_highest_amplitude() {
    let sink = PeakSoundOut::default();
    assert_eq!(sink.peak(), 0);
    sink.push(&[0, 120, -450, 300]);
    assert_eq!(sink.peak(), 450);
    sink.push(&[i16::MIN]);
    assert_eq!(sink.peak(), 32_768);
}

#[test]
fn rgba_fingerprint_and_jpeg_encoding_round_trip() {
    let (w, h) = (64, 48);
    let mut rgba = vec![0u8; w * h * 4];
    for (idx, px) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        px[0] = (idx % 256) as u8;
        px[1] = ((idx / 64) * 5) as u8;
        px[2] = 0x80;
        px[3] = 0xFF;
    }
    let print = print_of_rgba(w, h, &rgba).expect("valid fingerprint");
    assert!(!print.is_blank());
    let jpg = encode_jpeg_rgba(w, h, &rgba, JPEG_QUALITY).expect("valid jpeg");
    assert_eq!(&jpg[..2], &[0xFF, 0xD8], "JPEG SOI marker");
}

#[test]
fn unattended_schedule_presses_buttons_after_first_picture_delay() {
    assert!(unattended_buttons(0, false).is_empty());
    assert!(unattended_buttons(3_999, false).is_empty());
    assert_eq!(unattended_buttons(4_000, false), vec!["plus"]);
    assert_eq!(unattended_buttons(5_600, false), vec!["a"]);
    assert_eq!(unattended_buttons(4_000, true), vec!["right", "a"]);
    assert_eq!(unattended_buttons(4_850, true), vec!["right", "b"]);
}

#[test]
fn summarize_and_pack_enforce_dirty_commit_and_database_validation() {
    let root = temp_dir("pack");
    let db_dir = root.join("db");
    let out_dir = root.join("out");
    std::fs::create_dir_all(&db_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();

    let clean_commit = "0123456789ab";
    let title_id = "0100000000010000";

    std::fs::write(
        db_dir.join("emulator.json"),
        format!(
            r#"{{
  "schema": 1,
  "id": "{EMULATOR_ID}",
  "system": "{SYSTEM_ID}",
  "system_name": "Nintendo Switch 2",
  "about": "Test",
  "source": "emuforge/nx2emu",
  "docs": "/nx2emu/",
  "media": "/nx2emu-compatibility/"
}}"#
        ),
    )
    .unwrap();
    std::fs::write(
        db_dir.join("titles.json"),
        format!(r#"[{{"id": "{title_id}", "name": "Demo Title", "pictures": true}}]"#),
    )
    .unwrap();

    let ident = TitleIdentity {
        id: title_id.into(),
        release: "1-0-0".into(),
        version: "1.0.0".into(),
        label: "Demo Title".into(),
    };
    let mut rec = Record::new(clean_commit, &ident);
    rec.outcome = Outcome::Running;
    rec.seconds = 30.0;
    rec.first_picture = Some(2.5);
    rec.scenes = 2;
    rec.audio_peak = Some(1200);
    let rec_dir = rec.folder(&out_dir);
    std::fs::create_dir_all(&rec_dir).unwrap();
    rec.write(&rec_dir).unwrap();

    let summary = summarize_records(&[rec.clone()]);
    assert_eq!(summary.total, 1);
    assert_eq!(summary.with_picture, 1);
    assert_eq!(summary.audible, 1);
    assert!(summary.stages.contains(&(Stage::Picture, 1)));

    // Dirty commit is refused by forge_lab::batch::write.
    let dirty_dest = root.join("batch-dirty");
    let mut dirty_rec = rec.clone();
    dirty_rec.commit = format!("{clean_commit}-dirty");
    dirty_rec.write(&rec_dir).unwrap();
    assert!(pack_with_commit(&dirty_dest, &db_dir, &out_dir, &dirty_rec.commit).is_err());

    // Clean commit packs successfully.
    rec.write(&rec_dir).unwrap();
    let clean_dest = root.join("batch-clean");
    let batch =
        pack_with_commit(&clean_dest, &db_dir, &out_dir, clean_commit).expect("clean pack passes");
    assert_eq!(batch.runs.len(), 1);
    assert_eq!(batch.runs[0].title, title_id);
    assert_eq!(batch.runs[0].stage, Stage::Picture);
    assert!(check_not_blocked(SYSTEM_ID, title_id).is_ok());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn help_command_succeeds() {
    assert!(crate::run(&["help".into()]).is_ok());
    assert!(Path::new("Cargo.toml").exists());
}
