//! A picture that says that there is work, for when the game shows none: during pre-game startup
//! and shader pre-caching, and while programs are compiled during gameplay.

use std::time::{Duration, Instant};

use forge_menu::canvas::{Canvas, Color, text_width};
use nx2_core::BootStage;

/// Its width and height when there is no picture of the game under it.
const SIZE: (u32, u32) = (960, 540);

const BACK: Color = [0x10, 0x14, 0x18, 0xff];
const PANEL: Color = [0x16, 0x1c, 0x22, 0xff];
const BORDER: Color = [0x2a, 0x34, 0x40, 0xff];
const TRACK: Color = [0x1b, 0x23, 0x2b, 0xff];
const FILL: Color = [0x8c, 0xe8, 0x70, 0xff];
const TITLE: Color = [0x8c, 0xe8, 0x70, 0xff];
const DONE: Color = [0x5e, 0xa8, 0x52, 0xff];
const TEXT: Color = [0xe8, 0xec, 0xf0, 0xff];
const SUBTEXT: Color = [0xb8, 0xc2, 0xcc, 0xff];
const FAINT: Color = [0x7c, 0x86, 0x92, 0xff];

/// How long the game's last picture stays as it is when programs are compiled and no other comes.
const STILL: Duration = Duration::from_secs(2);
/// Programs are compiled in groups: for so long after one, each picture of the game is kept for the next pause.
const GROUP: Duration = Duration::from_secs(5);
/// Minimum interval between redraws during in-game shader stalls.
const OFTEN: Duration = Duration::from_millis(250);
/// Minimum interval between redraws during pre-game startup (keeps progress bar smooth without busy-looping).
const BOOT_TICK: Duration = Duration::from_millis(50);

/// Progress bar geometry on the 960x540 pre-game canvas.
const BAR_W: i32 = 560;
const BAR_H: i32 = 22;
const BAR_Y: i32 = 232;
/// Indeterminate pulse width inside the progress bar track.
const PULSE_W: i32 = 128;
/// Period of one indeterminate pulse sweep in milliseconds.
const PULSE_PERIOD_MS: u128 = 1_400;

/// What was last drawn on the pre-game or in-game notice, used to avoid redundant redraws.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DrawnKey {
    stage: BootStage,
    headline: String,
    detail: String,
    pulse_x: Option<i32>,
}

/// Decides when it is shown, and draws it.
pub struct Notice {
    title: String,
    /// When the console was turned on, and when the game's last picture came.
    start: Instant,
    last: Option<Instant>,
    /// The game's last picture, if [`Notice::wants`] asked for it: its size and its pixels.
    under: Option<((u32, u32), Vec<u8>)>,
    /// When it was drawn last, while it is there, and what was drawn.
    drawn: Option<(Instant, DrawnKey)>,
    /// Highest shader cache total seen during boot, so the checklist remembers what was built.
    cached_shaders: Option<(usize, usize)>,
    /// How many programs there were, and when the last one came.
    made: (u64, Instant),
    pixels: Vec<u8>,
}

/// Status of one milestone row in the pre-game startup checklist.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StepState {
    Done,
    Active,
    Pending,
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
            cached_shaders: None,
            made: (0, start),
            pixels: Vec::new(),
        }
    }

    /// Whether the game has already presented at least one real frame.
    #[must_use]
    pub fn has_picture(&self) -> bool {
        self.last.is_some()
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

    /// Gives a picture and its size when there is another one to show. `stage` is the current
    /// pre-game boot stage, `made` is the runtime shader count, and `making` is set while a
    /// shader is actively compiling.
    pub fn look(
        &mut self,
        stage: &BootStage,
        made: u64,
        making: Option<Duration>,
    ) -> Option<((u32, u32), &[u8])> {
        self.look_at(Instant::now(), stage, made, making)
    }

    fn look_at(
        &mut self,
        now: Instant,
        stage: &BootStage,
        made: u64,
        making: Option<Duration>,
    ) -> Option<((u32, u32), &[u8])> {
        let since = now.duration_since(self.last.unwrap_or(self.start));
        // Once it is there, it stays until the game has a picture.
        if self.last.is_some() && self.drawn.is_none() && (since < STILL || making.is_none()) {
            return None;
        }
        if let BootStage::BuildingShaders { done, total, .. } = stage
            && *total > 0
        {
            self.cached_shaders = Some((*done, *total));
        }

        let seconds = since.as_secs();
        if self.last.is_some() {
            let says = format!("Compiling programs for the graphics card: {made}");
            let key = DrawnKey {
                stage: stage.clone(),
                headline: says.clone(),
                detail: String::new(),
                pulse_x: None,
            };
            if self.drawn.as_ref().is_some_and(|(at, prev)| *prev == key || now - *at < OFTEN) {
                return None;
            }
            return self.draw_in_game(now, key, &says);
        }

        let (headline, detail, progress) = pre_game_text(stage, made, seconds);
        let pulse_x = progress.is_none().then(|| pulse_offset(since));
        let key = DrawnKey {
            stage: stage.clone(),
            headline: headline.clone(),
            detail: detail.clone(),
            pulse_x,
        };
        let stage_changed = self.drawn.as_ref().is_none_or(|(_, prev)| {
            std::mem::discriminant(&prev.stage) != std::mem::discriminant(&key.stage)
        });
        let finished_bar = progress.is_some_and(|(done, total)| done >= total && total > 0);
        if let Some((at, prev)) = &self.drawn {
            if *prev == key {
                return None;
            }
            if !stage_changed && !finished_bar && now.saturating_duration_since(*at) < BOOT_TICK {
                return None;
            }
        }
        self.draw_pre_game(now, key, stage, &headline, &detail, progress, pulse_x)
    }

    fn draw_in_game(
        &mut self,
        now: Instant,
        key: DrawnKey,
        says: &str,
    ) -> Option<((u32, u32), &[u8])> {
        let (size, under) =
            self.under.as_ref().map_or((SIZE, None), |(size, it)| (*size, Some(it)));
        self.pixels.clear();
        self.pixels.extend_from_slice(under.map_or(&[], Vec::as_slice));
        self.pixels.resize(size.0 as usize * size.1 as usize * 4, 0);
        let mut canvas = Canvas::new(&mut self.pixels, size.0, size.1)?;
        let (width, height) = (size.0 as i32, size.1 as i32);
        let scale = (height / 270).max(1);
        if under.is_some() {
            canvas.fill_rect(0, height - 16 * scale, width, 16 * scale, BACK);
            canvas.draw_text(8 * scale, height - 12 * scale, scale, says, TEXT);
        } else {
            canvas.clear(BACK);
            draw_centered(&mut canvas, 210, title_scale(&self.title, width), &self.title, TITLE);
            draw_centered(&mut canvas, 265, 2, says, TEXT);
        }
        self.drawn = Some((now, key));
        Some((size, &self.pixels))
    }

    #[expect(clippy::too_many_arguments, reason = "pre-game layout fields")]
    fn draw_pre_game(
        &mut self,
        now: Instant,
        key: DrawnKey,
        stage: &BootStage,
        headline: &str,
        detail: &str,
        progress: Option<(usize, usize)>,
        pulse_x: Option<i32>,
    ) -> Option<((u32, u32), &[u8])> {
        let size = SIZE;
        self.pixels.resize(size.0 as usize * size.1 as usize * 4, 0);
        let mut canvas = Canvas::new(&mut self.pixels, size.0, size.1)?;
        let width = size.0 as i32;
        canvas.clear(BACK);

        // Title header.
        let t_scale = title_scale(&self.title, width - 80);
        let title_y = if t_scale >= 3 { 112 } else { 120 };
        draw_centered(&mut canvas, title_y, t_scale, &self.title, TITLE);

        // Current active stage headline.
        draw_centered(&mut canvas, 194, 2, headline, TEXT);

        // Progress bar frame and fill.
        let bar_x = (width - BAR_W) / 2;
        canvas.fill_rect(bar_x - 2, BAR_Y - 2, BAR_W + 4, BAR_H + 4, BORDER);
        canvas.fill_rect(bar_x, BAR_Y, BAR_W, BAR_H, TRACK);
        let inner_x = bar_x + 3;
        let inner_y = BAR_Y + 3;
        let inner_w = BAR_W - 6;
        let inner_h = BAR_H - 6;
        if let Some((done, total)) = progress {
            let clamped = done.min(total);
            let fill_w = if total == 0 {
                0
            } else {
                ((clamped as u64 * inner_w as u64) / total as u64) as i32
            };
            if fill_w > 0 {
                canvas.fill_rect(inner_x, inner_y, fill_w, inner_h, FILL);
            }
        } else if let Some(offset) = pulse_x {
            let seg_x = inner_x + offset;
            let seg_w = PULSE_W.min((inner_x + inner_w) - seg_x).max(0);
            if seg_w > 0 {
                canvas.fill_rect(seg_x, inner_y, seg_w, inner_h, FILL);
            }
        }

        // Detail line (counts, percentage, elapsed time).
        draw_centered(&mut canvas, BAR_Y + BAR_H + 16, 2, detail, SUBTEXT);

        // Step checklist card showing all pre-game milestones.
        let card_w = BAR_W;
        let card_x = bar_x;
        let card_y = 312;
        let card_h = 132;
        canvas.fill_rect(card_x - 1, card_y - 1, card_w + 2, card_h + 2, BORDER);
        canvas.fill_rect(card_x, card_y, card_w, card_h, PANEL);
        let rows = checklist_rows(stage, self.cached_shaders);
        for (idx, (state, label)) in rows.iter().enumerate() {
            let y = card_y + 16 + (idx as i32) * 28;
            let (marker, marker_color, text_color) = match state {
                StepState::Done => ("[+]", DONE, SUBTEXT),
                StepState::Active => ("[>]", TITLE, TEXT),
                StepState::Pending => ("[ ]", FAINT, FAINT),
            };
            let max_chars = ((card_w - 64) / 8).max(12) as usize;
            let shown = truncate_ascii(label, max_chars);
            canvas.draw_text(card_x + 18, y, 1, marker, marker_color);
            canvas.draw_text(card_x + 50, y, 1, &shown, text_color);
        }

        draw_centered(&mut canvas, 476, 1, "The first start takes the longest", FAINT);

        self.drawn = Some((now, key));
        Some((size, &self.pixels))
    }
}

/// Picks the largest integer font scale (`3`, `2`, or `1`) that fits `title` inside `max_width`.
fn title_scale(title: &str, max_width: i32) -> i32 {
    for scale in [3, 2, 1] {
        if text_width(title, scale) <= max_width {
            return scale;
        }
    }
    1
}

fn draw_centered(canvas: &mut Canvas<'_>, y: i32, scale: i32, text: &str, color: Color) {
    let width = canvas.width() as i32;
    let x = (width - text_width(text, scale)) / 2;
    canvas.draw_text(x.max(0), y, scale, text, color);
}

/// Truncates `text` to at most `max_chars` ASCII characters with `...` when longer.
fn truncate_ascii(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_owned();
    }
    let keep = max_chars.saturating_sub(3);
    let mut out: String = text.chars().take(keep).collect();
    out.push_str("...");
    out
}

/// Computes the horizontal offset of the indeterminate pulse inside the inner progress bar track.
fn pulse_offset(elapsed: Duration) -> i32 {
    let travel = (BAR_W - 6 - PULSE_W).max(1) as u128;
    let phase = elapsed.as_millis() % (PULSE_PERIOD_MS * 2);
    let pos = if phase <= PULSE_PERIOD_MS { phase } else { PULSE_PERIOD_MS * 2 - phase };
    ((pos * travel) / PULSE_PERIOD_MS) as i32
}

/// Headline, detail line, and optional `(done, total)` determinate progress for `stage`.
fn pre_game_text(
    stage: &BootStage,
    made: u64,
    seconds: u64,
) -> (String, String, Option<(usize, usize)>) {
    match stage {
        BootStage::Preparing => ("Preparing console...".to_owned(), format!("{seconds} s"), None),
        BootStage::StartingGraphics => {
            ("Starting graphics card...".to_owned(), format!("{seconds} s"), None)
        }
        BootStage::ReadingShaderCache { .. } => {
            ("Reading shader cache...".to_owned(), format!("{seconds} s"), None)
        }
        BootStage::UpdatingShaderCache { done, total, .. } => {
            let pct = percentage(*done, *total);
            (
                "Updating cached shaders...".to_owned(),
                format!("{done} / {total} ({pct}%)  -  {seconds} s"),
                Some((*done, *total)),
            )
        }
        BootStage::BuildingShaders { done, total, .. } if *total > 0 => {
            let pct = percentage(*done, *total);
            (
                "Building cached shaders".to_owned(),
                format!("{done} / {total} ({pct}%)  -  {seconds} s"),
                Some((*done, *total)),
            )
        }
        BootStage::BuildingShaders { .. } => {
            ("Preparing shader cache...".to_owned(), format!("{seconds} s"), None)
        }
        BootStage::LoadingGame { .. } => {
            ("Loading game...".to_owned(), format!("{seconds} s"), None)
        }
        BootStage::StartingGame { .. } => {
            let detail = if made > 0 {
                format!("{made} shaders compiled  -  {seconds} s")
            } else {
                format!("{seconds} s")
            };
            ("Starting game...".to_owned(), detail, None)
        }
    }
}

fn percentage(done: usize, total: usize) -> usize {
    if total == 0 {
        return 0;
    }
    ((done.min(total) as u64 * 100) / total as u64) as usize
}

/// Builds the 4 milestone rows shown in the pre-game checklist card.
fn checklist_rows(
    stage: &BootStage,
    cached_shaders: Option<(usize, usize)>,
) -> [(StepState, String); 4] {
    let gpu_label = match stage.device() {
        Some(name) => format!("Graphics card: {name}"),
        None => "Graphics card (Vulkan)".to_owned(),
    };
    let gpu_state = match stage {
        BootStage::Preparing => StepState::Pending,
        BootStage::StartingGraphics => StepState::Active,
        _ => StepState::Done,
    };

    let (cache_state, cache_label) = match stage {
        BootStage::Preparing | BootStage::StartingGraphics => {
            (StepState::Pending, "Shader cache".to_owned())
        }
        BootStage::ReadingShaderCache { .. } => {
            (StepState::Active, "Shader cache: reading disk cache...".to_owned())
        }
        BootStage::UpdatingShaderCache { done, total, .. } => {
            (StepState::Active, format!("Shader cache: updating {done} / {total}"))
        }
        BootStage::BuildingShaders { done, total, .. } if *total > 0 => {
            let pct = percentage(*done, *total);
            (StepState::Active, format!("Shader cache: {done} / {total} pipelines ({pct}%)"))
        }
        BootStage::BuildingShaders { .. } => {
            (StepState::Active, "Shader cache: checking cache...".to_owned())
        }
        BootStage::LoadingGame { .. } | BootStage::StartingGame { .. } => {
            let label = match cached_shaders {
                Some((done, total)) if total > 0 => {
                    format!("Shader cache: {done} / {total} pipelines ready")
                }
                _ => "Shader cache: ready".to_owned(),
            };
            (StepState::Done, label)
        }
    };

    let load_state = match stage {
        BootStage::LoadingGame { .. } => StepState::Active,
        BootStage::StartingGame { .. } => StepState::Done,
        _ => StepState::Pending,
    };

    let start_state = match stage {
        BootStage::StartingGame { .. } => StepState::Active,
        _ => StepState::Pending,
    };

    [
        (gpu_state, gpu_label),
        (cache_state, cache_label),
        (load_state, "Load game".to_owned()),
        (start_state, "Start game".to_owned()),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_shows_each_pre_game_stage_and_determinate_progress_bar() {
        let mut notice = Notice::new("A game");
        let start = notice.start;
        let at = |ms| start + Duration::from_millis(ms);

        // Initial stage draws right away.
        let prep = BootStage::Preparing;
        assert!(notice.look_at(at(0), &prep, 0, None).is_some());
        assert!(!notice.has_picture());

        // Switching to graphics init redraws immediately even before BOOT_TICK.
        let gfx = BootStage::StartingGraphics;
        assert!(notice.look_at(at(10), &gfx, 0, None).is_some());

        // Reading shader cache reports the selected GPU name.
        let read = BootStage::ReadingShaderCache { device: "Test GPU".into() };
        assert!(notice.look_at(at(20), &read, 0, None).is_some());

        // Building cached shaders draws a determinate bar and fills proportional pixels.
        let build_half =
            BootStage::BuildingShaders { device: "Test GPU".into(), done: 50, total: 100 };
        let (size, pixels) = notice.look_at(at(100), &build_half, 0, None).unwrap();
        assert_eq!(size, SIZE);
        let bar_x = (SIZE.0 as i32 - BAR_W) / 2;
        let mid_y = (BAR_Y + BAR_H / 2) as usize;
        let left_px = (mid_y * SIZE.0 as usize + (bar_x + 20) as usize) * 4;
        let right_px = (mid_y * SIZE.0 as usize + (bar_x + BAR_W - 20) as usize) * 4;
        assert_eq!(&pixels[left_px..left_px + 4], &FILL, "left half of bar should be filled");
        assert_eq!(&pixels[right_px..right_px + 4], &TRACK, "right half of bar should be track");

        // Completion (100%) redraws immediately even within BOOT_TICK.
        let build_done =
            BootStage::BuildingShaders { device: "Test GPU".into(), done: 100, total: 100 };
        let (_, pixels) = notice.look_at(at(110), &build_done, 0, None).unwrap();
        assert_eq!(&pixels[right_px..right_px + 4], &FILL, "completed bar should fill to the end");
    }

    #[test]
    fn it_switches_to_in_game_shader_notice_after_first_picture() {
        let mut notice = Notice::new("A game");
        let start = notice.start;
        let at = |ms| start + Duration::from_millis(ms);
        let running = BootStage::StartingGame { device: "Test GPU".into() };
        let work = Some(Duration::from_millis(100));

        assert!(notice.look_at(at(0), &running, 0, None).is_some());
        notice.picture_at(at(5100), None);
        assert!(notice.has_picture());
        assert!(notice.look_at(at(6000), &running, 2, work).is_none(), "a short wait");
        assert!(notice.look_at(at(9000), &running, 2, None).is_none(), "the game shows nothing");
        assert_eq!(notice.look_at(at(9000), &running, 2, work).unwrap().0, SIZE);
        assert!(notice.look_at(at(9500), &running, 3, None).is_some(), "between two programs");
        notice.picture_at(at(9600), Some(((320, 180), vec![7; 320 * 180 * 4])));
        let (size, pixels) = notice.look_at(at(12_000), &running, 4, work).unwrap();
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
