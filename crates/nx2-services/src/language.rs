//! Languages, and which of them a game is started in.

/// The console's languages, in the order of its settings. A language's code is this text in eight bytes.
#[rustfmt::skip]
pub const LANGUAGES: [&str; 20] = [
    "ja", "en-US", "fr", "de", "it", "es", "zh-CN", "ko", "nl", "pt", "ru", "zh-TW", "en-GB", "fr-CA", "es-419", "zh-Hans",
    "zh-Hant", "pt-BR", "pl", "th",
];

/// The languages of a game's control data, by their bit there.
#[rustfmt::skip]
const OF_GAMES: [&str; 18] = [
    "en-US", "en-GB", "ja", "fr", "de", "es-419", "es", "it", "nl", "fr-CA", "pt", "ru", "ko",
    "zh-Hant", "zh-Hans", "pt-BR", "pl", "th",
];

/// For each of [`OF_GAMES`] when the console is set to it: which languages are tried, the best first.
#[rustfmt::skip]
const PREFERRED: [&[u8]; 18] = [
    &[0, 1, 5, 9, 3, 4, 6, 7, 8, 10, 11, 2, 14, 13, 12, 16, 17],
    &[1, 0, 3, 4, 6, 7, 8, 10, 11, 5, 9, 2, 14, 13, 12, 16, 17],
    &[2, 0, 1, 5, 9, 3, 4, 6, 7, 8, 10, 11, 14, 13, 12, 16, 17],
    &[3, 9, 1, 0, 4, 6, 7, 8, 10, 11, 5, 2, 14, 13, 12, 16, 17],
    &[4, 1, 0, 3, 6, 7, 8, 10, 11, 5, 9, 2, 14, 13, 12, 16, 17],
    &[5, 6, 0, 1, 10, 9, 3, 7, 4, 8, 11, 2, 14, 13, 12, 16, 17],
    &[6, 5, 1, 0, 3, 4, 7, 8, 10, 11, 9, 2, 14, 13, 12, 16, 17],
    &[7, 1, 0, 3, 4, 6, 8, 10, 11, 5, 9, 2, 14, 13, 12, 16, 17],
    &[8, 1, 0, 3, 4, 6, 7, 10, 11, 5, 9, 2, 14, 13, 12, 16, 17],
    &[9, 3, 0, 1, 5, 6, 4, 7, 8, 10, 11, 2, 14, 13, 12, 16, 17],
    &[10, 1, 0, 3, 4, 6, 7, 8, 11, 5, 9, 2, 14, 13, 12, 16, 17],
    &[11, 1, 0, 3, 4, 6, 7, 8, 10, 5, 9, 2, 14, 13, 12, 16, 17],
    &[12, 0, 1, 5, 9, 3, 4, 6, 7, 8, 10, 11, 2, 14, 13, 16, 17],
    &[13, 14, 0, 1, 2, 5, 9, 3, 4, 6, 7, 8, 10, 11, 12, 16, 17],
    &[14, 13, 0, 1, 2, 5, 9, 3, 4, 6, 7, 8, 10, 11, 12, 16, 17],
    &[15, 10, 5, 0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 14, 13, 16, 17],
    &[16, 0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 14, 13],
    &[17, 0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 14, 13, 16],
];

/// A language as the console writes it.
#[must_use]
pub fn code(language: &str) -> [u8; 8] {
    let mut code = [0; 8];
    for (to, from) in code.iter_mut().zip(language.bytes()) {
        *to = from;
    }
    code
}

/// The language that a game is started in, of those that its control data has (`0` when it says nothing), or `None` when it
/// has none that the console would take.
#[must_use]
pub fn for_game(console: &str, supported: u32) -> Option<&'static str> {
    let console = match console {
        "zh-CN" => "zh-Hans",
        "zh-TW" => "zh-Hant",
        other => other,
    };
    let own = OF_GAMES.iter().position(|l| *l == console)?;
    let mut tried = PREFERRED[own].iter().map(|l| usize::from(*l));
    tried.find(|l| supported == 0 || supported & (1 << l) != 0).map(|l| OF_GAMES[l])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_game_starts_in_the_nearest_language_it_has() {
        assert_eq!(for_game("en-US", 0), Some("en-US"));
        assert_eq!(for_game("fr-CA", 1 << 3 | 1), Some("fr"));
        assert_eq!(for_game("zh-TW", 1 << 14), Some("zh-Hans"));
        assert_eq!(for_game("en-GB", 1 << 2), Some("ja"));
        assert_eq!(for_game("tlh", 0), None);
    }

    #[test]
    fn every_language_of_the_console_has_an_order() {
        for language in LANGUAGES {
            assert!(for_game(language, 0).is_some(), "{language}");
        }
        for (own, order) in PREFERRED.iter().enumerate() {
            assert_eq!(usize::from(order[0]), own);
            assert!(order.iter().all(|l| usize::from(*l) < OF_GAMES.len()));
        }
    }

    #[test]
    fn a_code_is_the_text_itself() {
        assert_eq!(u64::from_le_bytes(code("en-US")), 0x53_552d_6e65);
        assert_eq!(u64::from_le_bytes(code("zh-Hant")), 0x74_6e61_482d_687a);
    }
}
