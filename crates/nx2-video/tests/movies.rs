//! A movie of our own, whole and damaged.

use nx2_video::{Picture, decoder};

/// 20 pictures of 97 by 61 pixels, with two key pictures and pictures that are not shown. Made with
/// `ffmpeg -f lavfi -i "mandelbrot=s=97x61:r=30:start_scale=0.5:end_scale=0.05:end_pts=30" -frames:v 20 -pix_fmt yuv420p
/// -c:v libvpx-vp9 -b:v 60k -lag-in-frames 10 -auto-alt-ref 1 -g 12 odd.ivf`.
const MOVIE: &[u8] = include_bytes!("odd.ivf");
/// [`hash`] of what FFmpeg 7.1.6 decodes from it.
const HASH: u64 = 0x8e37_cc4e_a596_9b1f;

fn packets() -> Vec<Vec<u8>> {
    let (mut packets, mut rest) = (Vec::new(), &MOVIE[32..]);
    while let Some((size, after)) = rest.split_first_chunk::<4>() {
        let (packet, after) = after[8..].split_at(u32::from_le_bytes(*size) as usize);
        packets.push(packet.to_vec());
        rest = after;
    }
    packets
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
        let pictures: Vec<_> =
            packets().iter().flat_map(|p| decoder.decode(p).expect("it is whole")).collect();
        assert_eq!(pictures.len(), 20);
        for picture in &pictures {
            assert_eq!((picture.width, picture.height), (97, 61));
            assert_eq!((picture.luma.len(), picture.color.len()), (97 * 61, 49 * 2 * 31));
        }
        assert_eq!(hash(&pictures), HASH);
        decoder.reset();
    }
}

/// Neither may a panic get out, nor may what comes after a reset be different.
#[test]
fn a_damaged_movie() {
    let whole = packets();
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
