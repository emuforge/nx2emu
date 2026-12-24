//! A picture that says that there is work, for when the game shows none: at the start, and while programs are compiled.

use std::time::{Duration, Instant};

use forge_menu::canvas::{Canvas, Color, text_width};

/// Its width and height when there is no picture of the game under it.
const SIZE: (u32, u32) = (960, 540);

const BACK: Color = [0x10, 0x14, 0x18, 0xff];
const TITLE: Color = [0x8c, 0xe8, 0x70, 0xff];
const TEXT: Color = [0xe8, 0xec, 0xf0, 0xff];
const FAINT: Color = [0x98, 0xa0, 0xa8, 0xff];

/// How long the game's last picture stays as it is when programs are compiled and no other comes.
const STILL: Duration = Duration::from_secs(2);
/// Programs are compiled in groups: for so long after one, each picture of the game is kept for the next pause.
const GROUP: Duration = Duration::from_secs(5);
/// A new number is drawn after this time at the soonest.
const OFTEN: Duration = Duration::from_millis(250);

/// Decides when it is shown, and draws it.
pub struct Notice {
    title: String,
    /// When the console was turned on, and when the game's last picture came.
    start: Instant,
    last: Option<Instant>,
    /// The game's last picture, if [`Notice::wants`] asked for it: its size and its pixels.
    under: Option<((u32, u32), Vec<u8>)>,
    /// When it was drawn last, while it is there, and what it said.
    drawn: Option<(Instant, String)>,
    /// How many programs there were, and when the last one came.
    made: (u64, Instant),
    pixels: Vec<u8>,
}

impl Notice {
    /// For a game that starts now.
    pub fn new(title: &str) -> Self {
        let title = title.to_owned();
        let start = Instant::now();
        Self {
            title,
            start,
            last: None,
            under: None,
            drawn: None,
            made: (0, start),
            pixels: Vec::new(),
        }
    }

    /// Whether the next picture of the game should come with its size and pixels.
    /// `made` is as in [`Notice::look`].
    pub fn wants(&mut self, made: u64) -> bool {
        self.wants_at(Instant::now(), made)
    }

    fn wants_at(&mut self, now: Instant, made: u64) -> bool {
        if self.made.0 != made {
            self.made = (made, now);
        }
        now.duration_since(self.made.1) < GROUP
    }

    /// The game has a new picture.
    pub fn picture(&mut self, it: Option<((u32, u32), Vec<u8>)>) {
        self.picture_at(Instant::now(), it);
    }

    fn picture_at(&mut self, now: Instant, it: Option<((u32, u32), Vec<u8>)>) {
        (self.last, self.under, self.drawn) = (Some(now), it, None);
    }

    /// Gives a picture and its size when there is another one to show. `made` programs were made for the card, and one is
    /// in work for some time.
    pub fn look(&mut self, made: u64, making: Option<Duration>) -> Option<((u32, u32), &[u8])> {
        self.look_at(Instant::now(), made, making)
    }

    fn look_at(
        &mut self,
        now: Instant,
        made: u64,
        making: Option<Duration>,
    ) -> Option<((u32, u32), &[u8])> {
        let since = now.duration_since(self.last.unwrap_or(self.start));
        // Once it is there, it stays until the game has a picture.
        if self.last.is_some() && self.drawn.is_none() && (since < STILL || making.is_none()) {
            return None;
        }
        let seconds = since.as_secs();
        let says = match (self.last, made) {
            (None, 0) => format!("Starting: {seconds} s"),
            (None, _) => format!("Starting: {seconds} s, {made} programs compiled"),
            (Some(_), _) => format!("Compiling programs for the graphics card: {made}"),
        };
        if self.drawn.as_ref().is_some_and(|(at, said)| *said == says || now - *at < OFTEN) {
            return None;
        }
        let (size, under) =
            self.under.as_ref().map_or((SIZE, None), |(size, it)| (*size, Some(it)));
        self.pixels.clear();
        self.pixels.extend_from_slice(under.map_or(&[], Vec::as_slice));
        self.pixels.resize(size.0 as usize * size.1 as usize * 4, 0);
        let mut canvas = Canvas::new(&mut self.pixels, size.0, size.1)?;
        let (width, height) = (size.0 as i32, size.1 as i32);
        // Lines are 8 dots high.
        let scale = (height / 270).max(1);
        if under.is_some() {
            canvas.fill_rect(0, height - 16 * scale, width, 16 * scale, BACK);
            canvas.draw_text(8 * scale, height - 12 * scale, scale, &says, TEXT);
        } else {
            canvas.clear(BACK);
            let mut middle = |y, scale, text: &str, color| {
                let x = (width - text_width(text, scale)) / 2;
                canvas.draw_text(x.max(0), y, scale, text, color);
            };
            let large = if text_width(&self.title, 3) > width { 1 } else { 3 };
            middle(210, large, &self.title, TITLE);
            middle(265, 2, &says, TEXT);
            if self.last.is_none() {
                middle(300, 1, "The first start takes the longest", FAINT);
            }
        }
        self.drawn = Some((now, says));
        Some((size, &self.pixels))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_there_until_the_first_picture_and_when_a_program_takes_long() {
        let mut notice = Notice::new("A game");
        let start = notice.start;
        let at = |ms| start + Duration::from_millis(ms);
        let work = Some(Duration::from_millis(100));
        assert!(notice.look_at(at(0), 0, None).is_some());
        assert!(notice.look_at(at(900), 0, None).is_none(), "it is the same");
        assert!(notice.look_at(at(910), 1, None).is_some());
        assert!(notice.look_at(at(920), 2, None).is_none(), "not that often");
        assert!(notice.look_at(at(2000), 2, None).is_some(), "the time goes on");
        notice.picture_at(at(5100), None);
        assert!(notice.look_at(at(6000), 2, work).is_none(), "a short wait");
        assert!(notice.look_at(at(9000), 2, None).is_none(), "the game shows nothing new");
        assert_eq!(notice.look_at(at(9000), 2, work).unwrap().0, SIZE);
        assert!(notice.look_at(at(9500), 3, None).is_some(), "between two programs");
        notice.picture_at(at(9600), Some(((320, 180), vec![7; 320 * 180 * 4])));
        let (size, pixels) = notice.look_at(at(12_000), 4, work).unwrap();
        assert_eq!((size, pixels[0], pixels.len()), ((320, 180), 7, 320 * 180 * 4));
        assert_eq!(pixels[pixels.len() - 4..], BACK);
    }

    #[test]
    fn a_picture_is_kept_while_programs_are_compiled() {
        let mut notice = Notice::new("A game");
        let start = notice.start;
        let at = |ms| start + Duration::from_millis(ms);
        assert!(notice.wants_at(at(1000), 3));
        assert!(notice.wants_at(at(5900), 3));
        assert!(!notice.wants_at(at(6100), 3), "nothing was compiled for some time");
        assert!(notice.wants_at(at(6200), 4));
    }
}
