// Headless tests for the theme selector, saved preferences and live palette changes.

use std::cell::RefCell;
use std::rc::Rc;

use agg_gui::{current_visuals, system_theme_cached, MouseButton, ThemePreference};
use colmap_app::{
    chrome::{ABOUT_BUTTON_ID, THEME_ID},
    theme::Theme,
    AppState,
};
use colmap_app_test::TestHarness;

#[test]
fn rust_only_theme_defaults_to_system_and_remembers_manual_choices() {
    let saved = Rc::new(RefCell::new(String::new()));
    let store = saved.clone();
    let state = AppState {
        theme: Theme::new(None, move |key| *store.borrow_mut() = key.to_owned()).into(),
        ..AppState::new()
    };
    let mut h = TestHarness::with_state(state);
    h.resize(640.0, 400.0);
    assert_eq!(h.state().theme.preference(), ThemePreference::System);
    assert_eq!(
        current_visuals().is_dark(),
        system_theme_cached() == ThemePreference::Dark
    );
    assert!(saved.borrow().is_empty());

    let rect = h.screen_rect(THEME_ID).unwrap();
    let (_, y) = h.center_of(THEME_ID).unwrap();
    assert!(rect.x + rect.width <= h.screen_rect(ABOUT_BUTTON_ID).unwrap().x);
    for (index, choice) in [
        (1, ThemePreference::Light),
        (2, ThemePreference::Dark),
        (0, ThemePreference::System),
    ] {
        let x = rect.x + rect.width * (index as f64 + 0.5) / 3.0;
        h.click(x, y, MouseButton::Left);
        let mut frame = agg_gui::Framebuffer::new(640, 400);
        h.app_mut().paint(&mut agg_gui::GfxCtx::new(&mut frame));
        // Sample empty areas of the top bar, pipeline and viewport (Y up).
        let visuals = current_visuals();
        for (x, y, color) in [
            (4, 390, visuals.top_bar_bg),
            (4, 10, visuals.panel_fill),
            (600, 10, visuals.bg_color),
        ] {
            let offset = 4 * (y * 640 + x);
            assert_eq!(frame.pixels()[offset + 3], 255);
            assert_eq!(
                frame.pixels()[offset] < 128,
                color.r < 0.5,
                "{choice:?} at ({x}, {y})"
            );
        }
        assert_eq!(h.state().theme.preference(), choice);
        assert_eq!(
            current_visuals().is_dark(),
            choice.resolve() == ThemePreference::Dark
        );
        assert_eq!(saved.borrow().as_str(), choice.key());
    }
}

#[test]
fn rust_only_theme_restores_saved_choice_and_ignores_invalid_settings() {
    for (saved, expected) in [
        ("dark", ThemePreference::Dark),
        ("light\n", ThemePreference::Light),
        ("unknown", ThemePreference::System),
    ] {
        let h = TestHarness::with_state(AppState {
            theme: Theme::new(Some(saved), |_| {}).into(),
            ..AppState::new()
        });
        assert_eq!(h.state().theme.preference(), expected);
        assert_eq!(
            current_visuals().is_dark(),
            expected.resolve() == ThemePreference::Dark
        );
    }
}
