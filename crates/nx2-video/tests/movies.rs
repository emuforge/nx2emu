//! Movies of our own (VP9, AV1, H.264), whole and damaged.

use nx2_video::{Picture, decoder, decoder_for};

/// 20 pictures of 97 by 61 pixels, with two key pictures and pictures that are not shown. Made with
/// `ffmpeg -f lavfi -i "mandelbrot=s=97x61:r=30:start_scale=0.5:end_scale=0.05:end_pts=30" -frames:v 20 -pix_fmt yuv420p
/// -c:v libvpx-vp9 -b:v 60k -lag-in-frames 10 -auto-alt-ref 1 -g 12 odd.ivf`.
const MOVIE: &[u8] = include_bytes!("odd.ivf");
/// [`hash`] of what FFmpeg 7.1.6 decodes from it.
const HASH: u64 = 0x8e37_cc4e_a596_9b1f;

/// 12 AV1 pictures of 97 by 61 pixels. Made with
/// `ffmpeg -f lavfi -i "mandelbrot=s=97x61:r=30:start_scale=0.5:end_scale=0.05:end_pts=30" -frames:v 12 -pix_fmt yuv420p
/// -c:v libaom-av1 -cpu-used 6 -b:v 60k -g 6 odd_av1.ivf`.
const AV1_MOVIE: &[u8] = include_bytes!("odd_av1.ivf");
/// [`hash`] of what FFmpeg decodes from [`AV1_MOVIE`].
const AV1_HASH: u64 = 0x5d9c_9a83_1379_63e7;

/// 12 H.264 High-profile Annex-B pictures of 96 by 64 pixels. Made with
/// `ffmpeg -f lavfi -i "mandelbrot=s=96x64:r=30:start_scale=0.5:end_scale=0.05:end_pts=30" -frames:v 12 -pix_fmt yuv420p
/// -c:v libx264 -profile:v high -bf 0 -g 6 -b:v 60k odd.h264`.
const H264_MOVIE: &[u8] = include_bytes!("odd.h264");
/// [`hash`] of what FFmpeg decodes from [`H264_MOVIE`].
const H264_HASH: u64 = 0xa87e_cf07_7424_a4c8;

fn ivf_packets(ivf: &[u8]) -> Vec<Vec<u8>> {
    let (mut packets, mut rest) = (Vec::new(), &ivf[32..]);
    while let Some((size, after)) = rest.split_first_chunk::<4>() {
        let (packet, after) = after[8..].split_at(u32::from_le_bytes(*size) as usize);
        packets.push(packet.to_vec());
        rest = after;
    }
    packets
}

/// Splits an Annex-B H.264 byte stream into per-picture access units (grouping SPS/PPS/SEI with the following slice).
fn annex_b_access_units(stream: &[u8]) -> Vec<Vec<u8>> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 < stream.len() {
        if stream[i..].starts_with(&[0, 0, 0, 1]) {
            starts.push((i, 4usize));
            i += 4;
        } else if stream[i..].starts_with(&[0, 0, 1]) {
            starts.push((i, 3usize));
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut aus = Vec::new();
    let mut current = Vec::new();
    for (idx, &(pos, sc_len)) in starts.iter().enumerate() {
        let end = starts.get(idx + 1).map_or(stream.len(), |&(next, _)| next);
        let nal = &stream[pos..end];
        let nal_type = nal.get(sc_len).map_or(0, |b| b & 0x1f);
        current.extend_from_slice(nal);
        if matches!(nal_type, 1 | 5) {
            aus.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        aus.push(current);
    }
    aus
}

/// FNV-1a over the samples in the order of FFmpeg's `yuv420p`: luma, blue, red.
fn hash<'a>(pictures: impl IntoIterator<Item = &'a Picture>) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut add = |byte: u8| hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
    for picture in pictures {
        picture.luma.iter().for_each(|byte| add(*byte));
        for part in 0..2 {
            picture.color.iter().skip(part).step_by(2).for_each(|byte| add(*byte));
        }
    }
    hash
}

#[test]
fn a_movie_has_the_pictures_that_ffmpeg_gives() {
    assert!(decoder("video/none").is_none());
    let mut decoder = decoder("video/vp9").expect("there is one");
    for _ in 0..2 {
        let pictures: Vec<_> = ivf_packets(MOVIE)
            .iter()
            .flat_map(|p| decoder.decode(p).expect("it is whole"))
            .collect();
        assert_eq!(pictures.len(), 20);
        for picture in &pictures {
            assert_eq!((picture.width, picture.height), (97, 61));
            assert_eq!((picture.luma.len(), picture.color.len()), (97 * 61, 49 * 2 * 31));
        }
        assert_eq!(hash(&pictures), HASH);
        decoder.reset();
    }
}

#[test]
fn av1_movie_matches_ffmpeg_pixel_for_pixel() {
    let mut dec = decoder("video/av1").expect("AV1 decoder exists");
    let packets = ivf_packets(AV1_MOVIE);
    for _ in 0..2 {
        let mut pictures: Vec<Picture> =
            packets.iter().flat_map(|p| dec.decode(p).expect("valid AV1 packet")).collect();
        pictures.extend(dec.drain().expect("drain succeeds"));
        assert_eq!(pictures.len(), 12);
        for picture in &pictures {
            assert_eq!((picture.width, picture.height), (97, 61));
            assert_eq!((picture.luma.len(), picture.color.len()), (97 * 61, 49 * 2 * 31));
        }
        assert_eq!(hash(&pictures), AV1_HASH);
        dec.reset();
    }
}

#[test]
fn h264_movie_matches_ffmpeg_pixel_for_pixel() {
    let mut dec = decoder("video/avc").expect("H.264 decoder exists");
    let aus = annex_b_access_units(H264_MOVIE);
    assert_eq!(aus.len(), 12);
    for _ in 0..2 {
        let mut pictures: Vec<Picture> =
            aus.iter().flat_map(|p| dec.decode(p).expect("valid H.264 AU")).collect();
        pictures.extend(dec.drain().expect("drain succeeds"));
        assert_eq!(pictures.len(), 12);
        for picture in &pictures {
            assert_eq!((picture.width, picture.height), (96, 64));
            assert_eq!((picture.luma.len(), picture.color.len()), (96 * 64, 48 * 2 * 32));
        }
        assert_eq!(hash(&pictures), H264_HASH);
        dec.reset();
    }
}

#[test]
fn fallback_blank_decoder_writes_full_frame_neutral_black() {
    let mut dec = decoder_for("video/hevc", 1920, 1080).expect("HEVC fallback exists");
    let pics = dec.decode(&[1, 2, 3]).expect("decodes");
    assert_eq!(pics.len(), 1);
    let pic = &pics[0];
    assert_eq!((pic.width, pic.height), (1920, 1080));
    assert_eq!(pic.luma.len(), 1920 * 1080);
    assert_eq!(pic.color.len(), 1920 * 540);
    assert!(pic.luma.iter().all(|&y| y == 16));
    assert!(pic.color.iter().all(|&uv| uv == 128));
}

/// Neither may a panic get out, nor may what comes after a reset be different.
#[test]
fn a_damaged_movie() {
    let whole = ivf_packets(MOVIE);
    let mut decoder = decoder("video/vp9").expect("there is one");
    let mut state = 1_u64;
    let mut random = |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as usize % below
    };
    let mut errors = 0;
    for _ in 0..200 {
        for packet in &whole {
            let mut packet = packet.clone();
            let place = random(packet.len().min(40));
            match random(3) {
                0 => packet[place] ^= 1 << random(8),
                1 => packet.truncate(random(packet.len())),
                _ => {}
            }
            errors += usize::from(decoder.decode(&packet).is_err());
        }
        decoder.reset();
    }
    assert!(errors > 100, "{errors}");
    assert!(decoder.decode(&[]).is_err());
    let pictures = whole.iter().flat_map(|p| decoder.decode(p).expect("it is whole"));
    assert_eq!(hash(&pictures.collect::<Vec<_>>()), HASH);
}

#[test]
fn damaged_av1_movie_never_panics_and_recovers_after_reset() {
    let whole = ivf_packets(AV1_MOVIE);
    let mut dec = decoder("video/av1").expect("AV1 decoder exists");
    let mut state = 7_u64;
    let mut random = |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as usize % below
    };
    for _ in 0..40 {
        for packet in &whole {
            let mut packet = packet.clone();
            if !packet.is_empty() {
                let place = random(packet.len().min(32));
                match random(3) {
                    0 => packet[place] ^= 1 << random(8),
                    1 => packet.truncate(random(packet.len())),
                    _ => {}
                }
            }
            let _ = dec.decode(&packet);
        }
        dec.reset();
    }
    assert!(dec.decode(&[]).is_err());
    let mut pictures: Vec<Picture> =
        whole.iter().flat_map(|p| dec.decode(p).expect("valid AV1 packet")).collect();
    pictures.extend(dec.drain().expect("drain succeeds"));
    assert_eq!(hash(&pictures), AV1_HASH);
}
