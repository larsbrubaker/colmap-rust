// The saved preference stays "system" even as the OS changes its palette.
use std::cell::Cell;
use std::sync::Arc;

use agg_gui::ui_thread::{clear_interval, set_interval, RunningInterval};
use agg_gui::{
    animation, current_visuals, set_visuals, system_theme_cached, ThemePreference, Visuals,
    SYSTEM_THEME_REFRESH,
};

pub struct Theme {
    preference: Cell<ThemePreference>,
    save: Box<dyn Fn(&str)>,
    timer: Cell<Option<Arc<RunningInterval>>>,
}

impl Default for Theme {
    fn default() -> Self {
        Self::new(None, |_| {})
    }
}

impl Theme {
    pub fn new(saved: Option<&str>, save: impl Fn(&str) + 'static) -> Self {
        let preference = saved
            .and_then(|s| ThemePreference::from_key(s.trim()))
            .unwrap_or(ThemePreference::System);
        Self {
            preference: Cell::new(preference),
            save: Box::new(save),
            timer: Cell::new(None),
        }
    }

    pub fn preference(&self) -> ThemePreference {
        self.preference.get()
    }

    pub(crate) fn select(&self, preference: ThemePreference) {
        self.preference.set(preference);
        self.install();
        (self.save)(preference.key());
    }

    pub(crate) fn install(&self) {
        self.stop_polling();
        match self.preference() {
            ThemePreference::System => {
                apply(system_theme_cached());
                // The shells sleep between events. Wake for OS changes even when idle.
                self.timer.set(Some(set_interval(
                    || apply(system_theme_cached()),
                    SYSTEM_THEME_REFRESH,
                )));
            }
            fixed => apply(fixed),
        }
    }

    fn stop_polling(&self) {
        if let Some(timer) = self.timer.take() {
            clear_interval(&timer);
        }
    }
}

impl Drop for Theme {
    fn drop(&mut self) {
        self.stop_polling();
    }
}

fn apply(resolved: ThemePreference) {
    if current_visuals().is_dark() != (resolved == ThemePreference::Dark) {
        set_visuals(Visuals::for_preference(resolved));
        animation::request_draw();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agg_gui::{clock, ui_thread};

    #[test]
    fn rust_only_system_refreshes_while_idle_and_manual_choice_stops_polling() {
        ui_thread::mark_current_thread_as_ui_thread_with_own_queue();
        let _clock = clock::scoped_virtual(None);
        let theme = Theme::default();
        theme.install();
        let dark = system_theme_cached() == ThemePreference::Dark;
        let opposite = if dark {
            ThemePreference::Light
        } else {
            ThemePreference::Dark
        };

        // Simulate the installed palette falling out of sync with the OS.
        set_visuals(Visuals::for_preference(opposite));
        clock::advance(SYSTEM_THEME_REFRESH);
        ui_thread::invoke_pending_actions();
        assert_eq!(current_visuals().is_dark(), dark);
        theme.select(opposite);
        assert!(ui_thread::next_due().is_none());
        clock::advance(SYSTEM_THEME_REFRESH);
        ui_thread::invoke_pending_actions();
        assert_ne!(current_visuals().is_dark(), dark);
    }
}
