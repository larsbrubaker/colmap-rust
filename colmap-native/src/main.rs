// colmap-native: the desktop shell for COLMAP Rust (binary `colmap-rust`). Opens an agg-gui-shell
// window, installs the shared theme/fonts, builds `colmap_app::build_app`, and marks the app
// presented (its ready signal) after each painted frame. Everything the user sees lives in
// colmap-app. Panics are saved by the crash-report crate beside the window-bounds file and
// offered on the next start.
//
// Usage: `colmap-rust [--screenshot <file.png>]` — the flag paints a few settle frames, writes
// the window to a PNG through agg-gui-shell's deterministic capture, and exits.

mod bounds_store;

use std::sync::Arc;

use agg_gui::App;
use agg_gui_shell::{run, Frame, ShellConfig, ShellError, ShellHost, WgpuGfxCtx};
use colmap_app::{build_app, install_fonts, AppState, APP_TITLE};

use bounds_store::{default_bounds_path, FileBoundsStore};

/// App-side shell hooks.
struct NativeHost {
    state: AppState,
}

impl ShellHost for NativeHost {
    fn after_paint(&mut self, _ctx: &mut WgpuGfxCtx, _frame: &Frame) {
        // Runs after `end_frame`, right before `present`: the frame is complete. agg-gui-shell
        // has no `after_present` hook (agg-gui-web-shell does), so this is the closest point.
        self.state.mark_presented();
    }
}

fn screenshot_arg() -> Option<String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--screenshot" {
            return args.next();
        }
    }
    None
}

fn main() -> Result<(), ShellError> {
    let mut config = ShellConfig::new(APP_TITLE)
        .with_logical_size(1280.0, 800.0)
        .with_min_logical_size(640.0, 400.0)
        .with_device_label("colmap-rust")
        // Not FIFO: with a reactive redraw loop, FIFO can block surface acquisition for several
        // vblanks on Windows (measured in AtomArtist). AutoNoVsync picks Mailbox/Immediate.
        .with_present_mode(wgpu::PresentMode::AutoNoVsync);
    let bounds_path = default_bounds_path();
    if let Some(path) = &bounds_path {
        config = config.with_bounds_store(FileBoundsStore::new(path.clone()));
    }
    let screenshot = screenshot_arg();
    // Panic reports go in the settings folder (beside window.txt). Release builds carry the
    // ingest key (CRASH_REPORTER_KEY, the release workflow's secret); other builds keep reports
    // but never send them. Screenshot runs keep no reports.
    let reporter = bounds_path
        .as_ref()
        .and_then(|path| path.parent())
        .filter(|_| screenshot.is_none())
        .map(|dir| {
            crash_report::install(crash_report::Config::new(
                env!("CARGO_PKG_VERSION"),
                option_env!("CRASH_REPORTER_KEY"),
                dir.to_path_buf(),
            ))
        });
    if let Some(path) = screenshot {
        config = config.with_screenshot(path, 3);
    }

    let mut state = AppState::new();
    if let Some(path) = bounds_path.map(|p| p.with_file_name("theme.txt")) {
        let saved = std::fs::read_to_string(&path).ok();
        state.theme = colmap_app::theme::Theme::new(saved.as_deref(), move |key| {
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let _ = std::fs::write(&path, key);
        })
        .into();
    }
    run(config, move |init| {
        let font = install_fonts(init.device_scale()).map_err(ShellError::app)?;
        let mut root = build_app(&state, Arc::clone(&font));
        // Reports a previous run left: send them, or ask once (the answer is remembered).
        if let Some(reporter) = &reporter {
            match reporter.next_step() {
                crash_report::NextStep::Send => reporter.send_pending(),
                crash_report::NextStep::Ask(count) => {
                    let sheet = crash_report::prompt::sheet(reporter, APP_TITLE, count, font);
                    root = Box::new(agg_gui::Stack::new().add(root).add(sheet));
                }
                crash_report::NextStep::Nothing => {}
            }
        }
        let app = App::new(root);
        Ok((app, NativeHost { state }))
    })
}
