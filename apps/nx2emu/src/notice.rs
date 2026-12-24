//! A picture that says that there is work, for when the game shows none: at the start, and while programs are compiled.

use std::time::{Duration, Instant};

use forge_menu::canvas::{Canvas, Color, text_width};

/// Its width and height.
pub const SIZE: (u32, u32) = (960, 540);

const BACK: Color = [0x10, 0x14, 0x18, 0xff];
const TITLE: Color = [0x8c, 0xe8, 0x70, 0xff];
const TEXT: Color = [0xe8, 0xec, 0xf0, 0xff];
const FAINT: Color = [0x98, 0xa0, 0xa8, 0xff];

/// How long the game's last picture stays when programs are compiled and no other comes.
const STILL: Duration = Duration::from_secs(2);

/// Decides when it is shown, and draws it.
pub struct Notice {
    title: String,
    /// When the console was turned on, and when the game's last picture came.
    start: Instant,
    last: Option<Instant>,
    /// What it shows, while it does.
    shows: Option<[String; 3]>,
    pixels: Vec<u8>,
}

impl Notice {
    /// For a game that starts now.
    pub fn new(title: &str) -> Self {
        let title = title.to_owned();
        Self { title, start: Instant::now(), last: None, shows: None, pixels: Vec::new() }
    }

    /// The game has a new picture.
    pub fn picture(&mut self) {
        (self.last, self.shows) = (Some(Instant::now()), None);
    }

    /// Gives a picture of [`SIZE`] when there is another one to show. `made` programs were made for the card, and one is in
    /// work for some time.
    pub fn look(&mut self, made: u64, making: Option<Duration>) -> Option<&[u8]> {
        self.look_at(Instant::now(), made, making)
    }

    fn look_at(&mut self, now: Instant, made: u64, making: Option<Duration>) -> Option<&[u8]> {
        let since = now.duration_since(self.last.unwrap_or(self.start));
        // Once it is there, it stays until the game has a picture.
        if self.last.is_some() && self.shows.is_none() && (since < STILL || making.is_none()) {
            return None;
        }
        let what = match self.last {
            None => "Starting",
            Some(_) => "Compiling programs for the graphics card",
        };
        let programs = match made {
            0 => String::new(),
            _ => format!("{made} programs compiled for the graphics card"),
        };
        let shows = [what.to_owned(), format!("{} s", since.as_secs()), programs];
        if self.shows.as_ref() == Some(&shows) {
            return None;
        }
        self.pixels.resize(SIZE.0 as usize * SIZE.1 as usize * 4, 0);
        let mut canvas = Canvas::new(&mut self.pixels, SIZE.0, SIZE.1)?;
        canvas.clear(BACK);
        let mut middle = |y, scale, text: &str, color| {
            let x = (SIZE.0 as i32 - text_width(text, scale)) / 2;
            canvas.draw_text(x.max(0), y, scale, text, color);
        };
        let scale = if text_width(&self.title, 3) > SIZE.0 as i32 { 1 } else { 3 };
        middle(200, scale, &self.title, TITLE);
        middle(255, 2, &shows[0], TEXT);
        middle(285, 2, &shows[1], TEXT);
        middle(330, 2, &shows[2], FAINT);
        self.shows = Some(shows);
        Some(&self.pixels)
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
        assert!(notice.look_at(at(10), 0, None).is_none(), "it is the same");
        assert!(notice.look_at(at(20), 1, None).is_some());
        assert!(notice.look_at(at(1000), 1, None).is_some(), "the time goes on");
        notice.picture();
        notice.last = Some(at(5000));
        assert!(notice.look_at(at(6000), 2, work).is_none(), "a short wait");
        assert!(notice.look_at(at(9000), 2, None).is_none(), "the game shows nothing new");
        assert!(notice.look_at(at(9000), 2, work).is_some());
        assert!(notice.look_at(at(9001), 3, None).is_some(), "between two programs");
        notice.picture();
        assert!(notice.shows.is_none());
    }
}
