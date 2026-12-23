// CrossPOV Recorder: records games with OBS Studio's libobs.
// Copyright (C) 2026 CrossPOV
//
// This program is free software; you can redistribute it and/or modify it
// under the terms of the GNU General Public License as published by the Free
// Software Foundation; either version 2 of the License, or (at your option)
// any later version. See LICENSE.

//! What the recorder does with libobs: one scene with the game (or the
//! screen, with the game on top), its sound, other apps' sound and the mic;
//! one video encoder, AAC per audio track, and the replay buffer.

use std::ffi::{c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{json, Value};

use crate::libobs::{self as lo, CallData, Obs, Ptr};

/// Encoder and replay buffer settings.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Profile {
    /// OBS's encoder id, e.g. "obs_nvenc_hevc_tex".
    pub encoder: String,
    pub kbps: u32,
    pub buffer_seconds: u32,
    /// "mp4" or "mkv".
    pub format: String,
    /// Audio tracks' names, track 1 (everything) first: one AAC track
    /// each. Names show in MKV files (OBS's muxer writes them as titles).
    #[serde(default)]
    pub tracks: Vec<String>,
    /// Where saved replays go.
    pub replay_dir: PathBuf,
    /// Also record everything into this folder, in 5-minute pieces (CrossPOV
    /// cuts auto-clips out of them once a match's data is in, then deletes
    /// them). Shares the encoders: no extra work for the graphics card.
    #[serde(default)]
    pub session_dir: Option<PathBuf>,
    /// A lighter encoder preset (NVENC p2, no B-frames), for when the
    /// encoder can't keep up, e.g. while Discord streams with it too.
    #[serde(default)]
    pub light: bool,
}

/// Past this many seconds behind, a saved replay would show the wrong
/// moment: libobs stamps packets by frames encoded, so frames the encoder
/// drops make the stamps fall behind the clock, and "save" waits for a
/// packet stamped after the press.
pub const MAX_LAG_S: f64 = 3.0;

/// What to record (CrossPOV's `obs::Capture`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub enum Source {
    Game { exe: String, class: String },
    Screen { origin: (i32, i32), game: Option<(String, String)> },
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Capture {
    pub source: Source,
    pub size: (u32, u32),
    pub out_size: (u32, u32),
    pub fps: u32,
    pub game_audio: Option<f32>,
    pub desktop_audio: bool,
    /// (.exe, volume, own track 2-6 or 0).
    pub apps: Vec<(String, f32, u32)>,
    pub mic: Option<f32>,
    pub mic_device: String,
    pub denoise_mic: bool,
    /// Own tracks (2-6, 0 for none) of the game's or desktop's sound and
    /// the mic. Everything is on track 1 too.
    #[serde(default)]
    pub game_track: u32,
    #[serde(default)]
    pub mic_track: u32,
}

/// Set by libobs (on its own thread) when a saved replay is written.
static SAVED: AtomicBool = AtomicBool::new(false);

unsafe extern "C" fn on_saved(_data: *mut c_void, _cd: *mut CallData) {
    SAVED.store(true, Ordering::SeqCst);
}

/// A game's picture: OBS's Game Capture, with the game's window (Windows'
/// own capture) in its place while Game Capture gets nothing.
struct Picture {
    /// The Game Capture source.
    hook: Ptr,
    /// Game Capture's window string, and the window's class.
    window: String,
    class: String,
    /// When Game Capture last had the picture (or started trying).
    last: Instant,
    /// The window's own capture: (scene item, source).
    backup: Option<(Ptr, Ptr)>,
}

/// Game Capture usually has a game within a few seconds (3 s of waiting for
/// the game, then loading into it); after this long, the window is recorded.
const HOOK_WAIT: Duration = Duration::from_secs(10);

pub struct Recorder {
    o: Obs,
    /// Rests libobs' graphics thread between frames (see pace.rs).
    pacer: Option<crate::pace::Pacer>,
    scene: Ptr,
    /// Sources in the scene: (scene item, source).
    items: Vec<(Ptr, Ptr)>,
    /// Filters to release with their sources.
    filters: Vec<Ptr>,
    /// Whole screen: the game layer's scene item.
    game_item: Option<Ptr>,
    /// Game only: the game's picture, watched by `check_picture`.
    picture: Option<Picture>,
    video_enc: Ptr,
    audio_encs: Vec<Ptr>,
    replay: Ptr,
    /// The pieces recording (`Profile::session_dir`), if any.
    session: Ptr,
    profile: Option<Profile>,
    capture: Option<Capture>,
    /// Frames rendered when the replay buffer started (see `lag_sec`).
    render_base: u32,
    /// Frames rendered when the session recording started (see `session_lag_sec`).
    session_base: u32,
    /// Where the session recording writes, its first piece, and when (ms
    /// since 1970) that piece was named.
    session_dir: Option<std::path::PathBuf>,
    session_first: Option<std::path::PathBuf>,
    session_named_ms: u64,
    /// Seconds from starting the session recording to its first frame (it
    /// joins the running encoder at its next keyframe): the least seen.
    session_skip: Option<f64>,
}

fn c(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap_or_default()
}

fn text(p: *const std::ffi::c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        // SAFETY: libobs hands out NUL-terminated strings.
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// Game Capture's window string: "title:class:exe", each with ':' as "#3A".
pub fn window_spec(title: &str, class: &str, exe: &str) -> String {
    let esc = |s: &str| s.replace(':', "#3A");
    format!("{}:{}:{}", esc(title), esc(class), esc(exe))
}

/// The item whose name matches `wanted`: the same name (any case), else one
/// name containing the other. Items are (name, value).
pub fn pick_item(items: &[(String, String)], wanted: &str) -> Option<String> {
    let w = wanted.to_lowercase();
    let named = |n: &str| n.to_lowercase();
    items
        .iter()
        .find(|(n, _)| named(n) == w)
        .or_else(|| items.iter().find(|(n, _)| !n.is_empty() && (named(n).contains(&w) || w.contains(&named(n)))))
        .map(|(_, v)| v.clone())
        .filter(|v| !v.is_empty() && v != "default")
}

/// OBS mixes at most this many audio tracks.
pub const MAX_TRACKS: u32 = 6;

/// Mixer mask for a source: track 1 (everything), plus its own track
/// (2-6; anything else: none). Track 1 is bit 0.
pub fn mask(own: u32) -> u32 {
    1 | if (2..=MAX_TRACKS).contains(&own) { 1 << (own - 1) } else { 0 }
}

impl Recorder {
    /// Starts libobs: graphics, sound, OBS's plugins, an empty scene, on a
    /// tiny slow canvas until there's something to record.
    pub fn start(config: &str) -> Result<Recorder, String> {
        let o = Obs::load(&PathBuf::from("obs.dll"))?;
        // SAFETY: libobs calls in the order OBS itself makes them.
        unsafe {
            let cfg = c(config);
            if !(o.obs_startup)(c("en-US").as_ptr(), cfg.as_ptr(), std::ptr::null_mut()) {
                return Err("libobs didn't start".into());
            }
            let audio = lo::AudioInfo { samples_per_sec: 48_000, speakers: lo::SPEAKERS_STEREO };
            if !(o.obs_reset_audio)(&audio) {
                return Err("libobs couldn't set up sound".into());
            }
            let mut me = Recorder {
                pacer: crate::pace::Pacer::start(&o),
                o,
                scene: std::ptr::null_mut(),
                items: Vec::new(),
                filters: Vec::new(),
                game_item: None,
                picture: None,
                video_enc: std::ptr::null_mut(),
                audio_encs: Vec::new(),
                replay: std::ptr::null_mut(),
                session: std::ptr::null_mut(),
                profile: None,
                capture: None,
                render_base: 0,
                session_base: 0,
                session_dir: None,
                session_first: None,
                session_named_ms: 0,
                session_skip: None,
            };
            me.reset_video(320, 180, 320, 180, 5)?;
            (me.o.obs_load_all_modules)();
            (me.o.obs_post_load_modules)();
            me.scene = (me.o.obs_scene_create)(c("CrossPOV").as_ptr());
            (me.o.obs_set_output_source)(0, (me.o.obs_scene_get_source)(me.scene));
            Ok(me)
        }
    }

    pub fn handle(&mut self, req: &Value) -> Result<Value, String> {
        match req["op"].as_str().unwrap_or("") {
            "setup" => {
                let p: Profile = serde_json::from_value(req["profile"].clone()).map_err(|e| e.to_string())?;
                // Only the session recording turned on or off: leave the replay
                // buffer (and what's in it) alone.
                let only_session = self.profile.as_ref().is_some_and(|old| Profile { session_dir: p.session_dir.clone(), ..old.clone() } == p && old.session_dir != p.session_dir);
                if only_session && !self.video_enc.is_null() {
                    self.drop_session();
                    if let Some(dir) = p.session_dir.clone() {
                        self.make_session(&dir);
                        self.start_session();
                    }
                    self.profile = Some(p);
                } else if self.profile.as_ref() != Some(&p) {
                    self.profile = Some(p);
                    // New encoder settings: record again with them.
                    if let Some(cap) = self.capture.clone() {
                        let title = req["title"].as_str().unwrap_or("").to_string();
                        self.apply(Some(cap), &title)?;
                    }
                }
                Ok(json!({}))
            }
            "apply" => {
                let cap: Option<Capture> = serde_json::from_value(req["capture"].clone()).map_err(|e| e.to_string())?;
                self.apply(cap, req["title"].as_str().unwrap_or(""))?;
                Ok(json!({}))
            }
            "save" => {
                // How far behind the encoder is: the replay ends that long before now.
                let lag = self.lag_sec();
                self.save().map(|p| json!({ "path": p, "lag_sec": lag }))
            }
            "stats" => Ok(json!({ "text": self.stats() })),
            "running" => {
                self.measure_session_start();
                self.check_picture();
                Ok(json!({ "running": self.running(), "lag_sec": self.lag_sec(), "session_lag_sec": self.session_lag_sec() }))
            }
            "restart_buffer" => self.start_replay().map(|_| json!({})),
            "show_game" => {
                if let Some(item) = self.game_item {
                    // SAFETY: a scene item of our scene.
                    unsafe { (self.o.obs_sceneitem_set_visible)(item, req["on"].as_bool().unwrap_or(true)) };
                }
                Ok(json!({}))
            }
            other => Err(format!("unknown request {other:?}")),
        }
    }

    fn running(&self) -> bool {
        // SAFETY: our replay output, if any.
        !self.replay.is_null() && unsafe { (self.o.obs_output_active)(self.replay) }
    }

    fn reset_video(&mut self, bw: u32, bh: u32, ow: u32, oh: u32, fps: u32) -> Result<(), String> {
        let module = c("libobs-d3d11");
        let mut vi = lo::VideoInfo {
            graphics_module: module.as_ptr(),
            fps_num: fps.max(1),
            fps_den: 1,
            base_width: bw.max(2),
            base_height: bh.max(2),
            output_width: ow.max(2),
            output_height: oh.max(2),
            output_format: lo::VIDEO_FORMAT_NV12,
            adapter: 0,
            gpu_conversion: true,
            colorspace: lo::VIDEO_CS_709,
            range: lo::VIDEO_RANGE_PARTIAL,
            scale_type: lo::OBS_SCALE_BICUBIC,
        };
        // SAFETY: a filled-in obs_video_info; nothing is recording.
        let mut r = lo::OBS_VIDEO_SUCCESS;
        let mut reset = || {
            r = unsafe { (self.o.obs_reset_video)(&mut vi) };
            r == lo::OBS_VIDEO_SUCCESS
        };
        match &self.pacer {
            Some(p) => p.around_reset(reset),
            None => reset(),
        };
        if r == lo::OBS_VIDEO_SUCCESS {
            Ok(())
        } else {
            Err(format!("libobs couldn't set up video ({r})"))
        }
    }

    /// Stops the replay buffer and waits until it has.
    fn stop_replay(&mut self) {
        if self.replay.is_null() {
            return;
        }
        // SAFETY: our replay output.
        unsafe { (self.o.obs_output_stop)(self.replay) };
        let until = Instant::now() + Duration::from_secs(5);
        while self.running() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Releases the encoders and the replay buffer (video settings can only
    /// change without them).
    fn drop_outputs(&mut self) {
        self.stop_replay();
        self.drop_session();
        // SAFETY: releasing our own outputs and encoders.
        unsafe {
            if !self.replay.is_null() {
                (self.o.obs_output_release)(self.replay);
            }
            if !self.video_enc.is_null() {
                (self.o.obs_encoder_release)(self.video_enc);
            }
            for e in self.audio_encs.drain(..) {
                (self.o.obs_encoder_release)(e);
            }
        }
        self.replay = std::ptr::null_mut();
        self.video_enc = std::ptr::null_mut();
    }

    fn drop_sources(&mut self) {
        // SAFETY: our scene items and our references to their sources and filters.
        unsafe {
            for (item, src) in self.items.drain(..) {
                (self.o.obs_sceneitem_remove)(item);
                (self.o.obs_source_release)(src);
            }
            for f in self.filters.drain(..) {
                (self.o.obs_source_release)(f);
            }
        }
        self.game_item = None;
        self.picture = None;
    }

    /// Fits a scene item into the whole picture, keeping its shape.
    fn fill(&self, item: Ptr, size: (u32, u32)) {
        let bounds = lo::Vec2 { x: size.0 as f32, y: size.1 as f32 };
        // SAFETY: our scene item.
        unsafe {
            (self.o.obs_sceneitem_set_alignment)(item, lo::OBS_ALIGN_TOP_LEFT);
            (self.o.obs_sceneitem_set_pos)(item, &lo::Vec2 { x: 0.0, y: 0.0 });
            (self.o.obs_sceneitem_set_bounds_type)(item, lo::OBS_BOUNDS_SCALE_INNER);
            (self.o.obs_sceneitem_set_bounds_alignment)(item, lo::OBS_ALIGN_CENTER);
            (self.o.obs_sceneitem_set_bounds)(item, &bounds);
        }
    }

    /// Every few seconds: is Game Capture getting the game's picture? If not
    /// for a while, helps it try again and records the game's window instead,
    /// until it does.
    fn check_picture(&mut self) {
        let Some(mut p) = self.picture.take() else { return };
        // SAFETY: our Game Capture source (0 wide while it has no picture).
        if unsafe { (self.o.obs_source_get_width)(p.hook) } > 0 {
            p.last = Instant::now();
            if let Some((item, src)) = p.backup.take() {
                println!("recorder: Game Capture has the game now");
                self.items.retain(|(i, _)| *i != item);
                // SAFETY: our scene item and our reference to its source.
                unsafe {
                    (self.o.obs_sceneitem_remove)(item);
                    (self.o.obs_source_release)(src);
                }
            }
        } else if p.last.elapsed() >= HOOK_WAIT {
            crate::hook::clear_stop(&p.class);
            if p.backup.is_none() {
                // Windows 10's window capture (method 2), without the title bar.
                let settings = json!({ "window": p.window.as_str(), "priority": 2, "method": 2, "cursor": false, "client_area": true });
                match self.add("window_capture", "Game window", settings) {
                    Ok((item, src)) => {
                        println!("recorder: Game Capture gets no picture; recording the game's window");
                        if let Some(cap) = &self.capture {
                            self.fill(item, cap.size);
                        }
                        p.backup = Some((item, src));
                    }
                    Err(e) => {
                        println!("recorder: {e}");
                        p.last = Instant::now();
                    }
                }
            }
        }
        self.picture = Some(p);
    }

    /// Settings from JSON (strings, whole numbers, true/false).
    fn data(&self, v: &Value) -> Ptr {
        // SAFETY: a new obs_data, filled in; the caller releases it.
        unsafe {
            let d = (self.o.obs_data_create)();
            if let Some(map) = v.as_object() {
                for (k, val) in map {
                    let key = c(k);
                    match val {
                        Value::String(s) => (self.o.obs_data_set_string)(d, key.as_ptr(), c(s).as_ptr()),
                        Value::Bool(b) => (self.o.obs_data_set_bool)(d, key.as_ptr(), *b),
                        Value::Number(n) => (self.o.obs_data_set_int)(d, key.as_ptr(), n.as_i64().unwrap_or(0)),
                        _ => {}
                    }
                }
            }
            d
        }
    }

    /// Adds a source to the scene. Returns (scene item, source).
    fn add(&mut self, kind: &str, name: &str, settings: Value) -> Result<(Ptr, Ptr), String> {
        let d = self.data(&settings);
        // SAFETY: creating a source of a kind OBS's plugins provide, and adding it to our scene.
        unsafe {
            let src = (self.o.obs_source_create)(c(kind).as_ptr(), c(name).as_ptr(), d, std::ptr::null_mut());
            (self.o.obs_data_release)(d);
            if src.is_null() {
                return Err(format!("OBS couldn't make a {kind} source"));
            }
            let item = (self.o.obs_scene_add)(self.scene, src);
            self.items.push((item, src));
            Ok((item, src))
        }
    }

    fn sound(&self, src: Ptr, volume: f32, mask: u32) {
        // SAFETY: our source.
        unsafe {
            (self.o.obs_source_set_volume)(src, volume);
            (self.o.obs_source_set_audio_mixers)(src, mask);
        }
    }

    /// A list property's items (name, value), e.g. the mics or monitors.
    fn list(&self, src: Ptr, property: &str) -> Vec<(String, String)> {
        let mut out = Vec::new();
        // SAFETY: the source's properties, read and destroyed here.
        unsafe {
            let props = (self.o.obs_source_properties)(src);
            if props.is_null() {
                return out;
            }
            let p = (self.o.obs_properties_get)(props, c(property).as_ptr());
            if !p.is_null() {
                for i in 0..(self.o.obs_property_list_item_count)(p) {
                    out.push((text((self.o.obs_property_list_item_name)(p, i)), text((self.o.obs_property_list_item_string)(p, i))));
                }
            }
            (self.o.obs_properties_destroy)(props);
        }
        out
    }

    fn set(&self, src: Ptr, settings: Value) {
        let d = self.data(&settings);
        // SAFETY: our source and a settings object released right after.
        unsafe {
            (self.o.obs_source_update)(src, d);
            (self.o.obs_data_release)(d);
        }
    }

    /// Records `capture` from now on, or nothing (None).
    fn apply(&mut self, capture: Option<Capture>, title: &str) -> Result<(), String> {
        self.drop_outputs();
        self.drop_sources();
        self.capture = None;
        // The old replay buffer (up to hundreds of MB) is free now.
        give_back_memory();
        let Some(cap) = capture else {
            // Nothing to record: a tiny slow canvas costs next to nothing.
            return self.reset_video(320, 180, 320, 180, 5);
        };
        self.reset_video(cap.size.0, cap.size.1, cap.out_size.0, cap.out_size.1, cap.fps)?;

        let game_capture = |exe: &str, class: &str| {
            json!({
                "capture_mode": "window", "window": window_spec(title, class, exe), "priority": 2,
                "anti_cheat_hook": true, "capture_cursor": false, "capture_overlays": false,
                "allow_transparency": false, "limit_framerate": false, "hook_rate": 1
            })
        };
        let game = match &cap.source {
            Source::Game { exe, class } => {
                let (_, hook) = self.add("game_capture", "Game", game_capture(exe, class))?;
                self.picture = Some(Picture { hook, window: window_spec(title, class, exe), class: class.clone(), last: Instant::now(), backup: None });
                Some((exe.clone(), class.clone()))
            }
            Source::Screen { origin, game } => {
                // Display Capture (Windows 10 method) of the monitor at `origin`.
                let (_, screen) = self.add("monitor_capture", "Screen", json!({ "method": 2, "capture_cursor": false }))?;
                let at = format!("@ {},{}", origin.0, origin.1);
                if let Some((_, id)) = self.list(screen, "monitor_id").into_iter().find(|(n, _)| n.contains(&at)) {
                    self.set(screen, json!({ "method": 2, "capture_cursor": false, "monitor_id": id }));
                }
                // The game on top, filling the screen, while it's in front
                // (`show_game`): Windows can hand a full-screen game straight
                // to the monitor, past what screen capture sees.
                if let Some((exe, class)) = game {
                    let (item, _) = self.add("game_capture", "Game", game_capture(exe, class))?;
                    self.fill(item, cap.size);
                    self.game_item = Some(item);
                }
                game.clone()
            }
        };

        // Track 1: everything, mic included: it's the one players, phones,
        // Discord and browsers play. Each source is also on its own track
        // (2-6) so video editors can mix them separately.
        let rest = mask(cap.game_track);
        if let Some(vol) = cap.game_audio {
            if cap.desktop_audio {
                let (_, s) = self.add("wasapi_output_capture", "Desktop sound", json!({ "device_id": "default" }))?;
                self.sound(s, vol, rest);
            } else if let Some((exe, class)) = &game {
                let (_, s) = self.add("wasapi_process_output_capture", "Game sound", json!({ "window": window_spec(title, class, exe), "priority": 2 }))?;
                self.sound(s, vol, rest);
            }
        }
        if !cap.desktop_audio {
            for (i, (exe, vol, own)) in cap.apps.iter().enumerate() {
                if let Ok((_, s)) = self.add("wasapi_process_output_capture", &format!("App sound {}", i + 1), json!({ "window": window_spec("", "", exe), "priority": 2 })) {
                    self.sound(s, *vol, mask(*own));
                }
            }
        }
        if let Some(vol) = cap.mic {
            let (_, mic) = self.add("wasapi_input_capture", "Mic", json!({ "device_id": "default" }))?;
            // The chosen mic by its name among those OBS lists; "default" (or
            // one that isn't connected) follows Windows' default mic.
            let wanted = cap.mic_device.trim();
            if !wanted.is_empty() && !wanted.eq_ignore_ascii_case("default") {
                match pick_item(&self.list(mic, "device_id"), wanted) {
                    Some(id) => self.set(mic, json!({ "device_id": id })),
                    None => println!("recorder: mic \"{wanted}\" isn't connected; using the default mic"),
                }
            }
            self.sound(mic, vol, mask(cap.mic_track));
            if cap.denoise_mic {
                let d = self.data(&json!({ "method": "rnnoise" }));
                // SAFETY: a new filter on our mic source.
                unsafe {
                    let f = (self.o.obs_source_create)(c("noise_suppress_filter_v2").as_ptr(), c("Noise suppression").as_ptr(), d, std::ptr::null_mut());
                    (self.o.obs_data_release)(d);
                    if !f.is_null() {
                        (self.o.obs_source_filter_add)(mic, f);
                        self.filters.push(f);
                    }
                }
            }
        }

        self.make_outputs()?;
        self.start_replay()?;
        self.capture = Some(cap);
        Ok(())
    }

    /// The most B-frames `encoder` takes on this graphics card: NVENC's own
    /// default says (2, or 0 where the card has none, like H.265 on a
    /// GTX 10-series, which fails to start with any). Others: 2, as always.
    fn max_bframes(&self, encoder: &str) -> i64 {
        if !encoder.starts_with("obs_nvenc") {
            return 2;
        }
        // SAFETY: OBS's defaults for a registered encoder id, released here.
        unsafe {
            let d = (self.o.obs_encoder_defaults)(c(encoder).as_ptr());
            if d.is_null() {
                return 2;
            }
            let bf = (self.o.obs_data_get_int)(d, c("bf").as_ptr());
            (self.o.obs_data_release)(d);
            bf
        }
    }

    /// The video encoder, AAC for each track, and the replay buffer.
    fn make_outputs(&mut self) -> Result<(), String> {
        let p = self.profile.clone().ok_or("no encoder settings yet")?;
        let bf = if p.light { 0 } else { 2.min(self.max_bframes(&p.encoder)) };
        let enc = self.data(&json!({
            "rate_control": "VBR", "bitrate": p.kbps, "max_bitrate": p.kbps * 3 / 2, "keyint_sec": 2,
            // p4: close to p5's picture at these bitrates, with room left on
            // the encoder for another app (a Discord stream) before it falls behind.
            // OBS 31+'s NVENC reads "preset" ("preset2" was the old name, and
            // left it on its default p5) and turns lookahead on by default,
            // which costs the encoder more at high frame rates.
            "preset": if p.light { "p2" } else { "p4" }, "tune": "hq", "multipass": "disabled", "bf": bf,
            "lookahead": false
        }));
        let aac = self.data(&json!({ "bitrate": 160 }));
        let rb = self.data(&json!({
            "directory": p.replay_dir.to_string_lossy(), "format": "Replay %CCYY-%MM-%DD %hh-%mm-%ss",
            "extension": p.format, "allow_spaces": false, "max_time_sec": p.buffer_seconds, "max_size_mb": 0
        }));
        let _ = std::fs::create_dir_all(&p.replay_dir);
        // SAFETY: creating encoders and an output from OBS's plugins, wiring them as OBS's own output code does.
        let made = unsafe {
            let video = (self.o.obs_video_encoder_create)(c(&p.encoder).as_ptr(), c("Video").as_ptr(), enc, std::ptr::null_mut());
            let replay = (self.o.obs_output_create)(c("replay_buffer").as_ptr(), c("Replay").as_ptr(), rb, std::ptr::null_mut());
            (self.o.obs_data_release)(enc);
            (self.o.obs_data_release)(rb);
            if video.is_null() || replay.is_null() {
                (self.o.obs_data_release)(aac);
                if !video.is_null() {
                    (self.o.obs_encoder_release)(video);
                }
                if !replay.is_null() {
                    (self.o.obs_output_release)(replay);
                }
                Err(format!("OBS couldn't make the encoder {} or the replay buffer", p.encoder))
            } else {
                (self.o.obs_encoder_set_video)(video, (self.o.obs_get_video)());
                (self.o.obs_output_set_video_encoder)(replay, video);
                let n = p.tracks.len().clamp(1, MAX_TRACKS as usize);
                for i in 0..n {
                    // The encoder's name becomes the track's name in the file.
                    let name = p.tracks.get(i).filter(|t| !t.is_empty()).cloned().unwrap_or_else(|| format!("Track {}", i + 1));
                    let a = (self.o.obs_audio_encoder_create)(c("ffmpeg_aac").as_ptr(), c(&name).as_ptr(), aac, i, std::ptr::null_mut());
                    if !a.is_null() {
                        (self.o.obs_encoder_set_audio)(a, (self.o.obs_get_audio)());
                        (self.o.obs_output_set_audio_encoder)(replay, a, i);
                        self.audio_encs.push(a);
                    }
                }
                (self.o.obs_data_release)(aac);
                (self.o.signal_handler_connect)((self.o.obs_output_get_signal_handler)(replay), c("saved").as_ptr(), on_saved, std::ptr::null_mut());
                self.video_enc = video;
                self.replay = replay;
                if let Some(dir) = &p.session_dir {
                    self.make_session(dir);
                }
                Ok(())
            }
        };
        made
    }

    /// The session recording into `dir` (5-minute pieces), on the encoders
    /// the replay buffer uses.
    fn make_session(&mut self, dir: &std::path::Path) {
        let _ = std::fs::create_dir_all(dir);
        let now = now_ms();
        let first = dir.join(format!("Session {now}.mkv"));
        self.session_dir = Some(dir.to_path_buf());
        self.session_first = Some(first.clone());
        self.session_named_ms = now;
        self.session_skip = None;
        let st = self.data(&json!({
            "path": first.to_string_lossy(), "directory": dir.to_string_lossy(), "format": "Session %CCYY-%MM-%DD %hh-%mm-%ss",
            "extension": "mkv", "allow_spaces": true, "split_file": true, "max_time_sec": 300, "max_size_mb": 0
        }));
        // SAFETY: a new output wired to our existing encoders.
        unsafe {
            let session = (self.o.obs_output_create)(c("ffmpeg_muxer").as_ptr(), c("Session").as_ptr(), st, std::ptr::null_mut());
            (self.o.obs_data_release)(st);
            if session.is_null() || self.video_enc.is_null() {
                println!("recorder: couldn't make the session recording");
                if !session.is_null() {
                    (self.o.obs_output_release)(session);
                }
                return;
            }
            (self.o.obs_output_set_video_encoder)(session, self.video_enc);
            for (i, a) in self.audio_encs.iter().enumerate() {
                (self.o.obs_output_set_audio_encoder)(session, *a, i);
            }
            self.session = session;
        }
    }

    /// Starts the session recording, if there is one (not being able to doesn't stop clips).
    fn start_session(&mut self) {
        // SAFETY: our session output.
        if self.session.is_null() || unsafe { (self.o.obs_output_active)(self.session) } {
            return;
        }
        // Its first piece is named for when it starts (the app places the
        // match's moments by it): made a while ago (before the replay buffer
        // started), make it afresh with the name of now.
        if now_ms().saturating_sub(self.session_named_ms) > 250 {
            if let Some(dir) = self.session_dir.clone() {
                self.drop_session();
                self.make_session(&dir);
                if self.session.is_null() {
                    return;
                }
            }
        }
        // SAFETY: a plain counter.
        self.session_base = unsafe { (self.o.obs_get_total_frames)() };
        if !unsafe { (self.o.obs_output_start)(self.session) } {
            println!("recorder: the session recording didn't start: {}", text(unsafe { (self.o.obs_output_get_last_error)(self.session) }));
        }
    }

    /// Writes when the session recording's first frame really was, beside its
    /// first piece ("Session <ms>.mkv.start"): frames rendered since it
    /// started that it never got are the ones before the encoder's next
    /// keyframe (up to 2 s). Measured over its first two minutes, keeping the
    /// least (encoding lag only adds to it).
    fn measure_session_start(&mut self) {
        let fps = self.capture.as_ref().map_or(0, |c| c.fps);
        // SAFETY: our session output.
        if self.session.is_null() || fps == 0 || !unsafe { (self.o.obs_output_active)(self.session) } {
            return;
        }
        if now_ms().saturating_sub(self.session_named_ms) > 120_000 {
            return;
        }
        // SAFETY: plain counters.
        let (rendered, written) = unsafe { ((self.o.obs_get_total_frames)().wrapping_sub(self.session_base), (self.o.obs_output_get_total_frames)(self.session).max(0) as u32) };
        if written == 0 {
            return;
        }
        let skip = lag_from(rendered, written, fps).min(5.0);
        if self.session_skip.is_some_and(|s| s <= skip + 0.004) {
            return;
        }
        self.session_skip = Some(skip);
        if let Some(first) = &self.session_first {
            let mut note = first.as_os_str().to_owned();
            note.push(".start");
            let _ = std::fs::write(std::path::PathBuf::from(note), format!("{}", self.session_named_ms + (skip * 1000.0) as u64));
        }
    }

    /// Stops and releases the session recording.
    fn drop_session(&mut self) {
        if self.session.is_null() {
            return;
        }
        // SAFETY: our session output.
        unsafe {
            (self.o.obs_output_stop)(self.session);
            let until = Instant::now() + Duration::from_secs(5);
            while (self.o.obs_output_active)(self.session) && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(50));
            }
            (self.o.obs_output_release)(self.session);
        }
        self.session = std::ptr::null_mut();
    }

    /// Starts the replay buffer and waits until it really runs.
    fn start_replay(&mut self) -> Result<(), String> {
        if self.replay.is_null() {
            return Err("nothing to record".into());
        }
        if self.running() {
            return Ok(());
        }
        // SAFETY: our replay output.
        if !unsafe { (self.o.obs_output_start)(self.replay) } {
            let why = text(unsafe { (self.o.obs_output_get_last_error)(self.replay) });
            return Err(format!("the replay buffer didn't start{}", if why.is_empty() { String::new() } else { format!(": {why}") }));
        }
        let until = Instant::now() + Duration::from_secs(5);
        while !self.running() {
            if Instant::now() > until {
                return Err("the replay buffer didn't start".into());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        // SAFETY: a plain counter.
        self.render_base = unsafe { (self.o.obs_get_total_frames)() };
        self.start_session();
        Ok(())
    }

    /// Saves the replay buffer; returns the file once it's written.
    fn save(&mut self) -> Result<String, String> {
        if !self.running() {
            return Err("not recording right now".into());
        }
        let lag = self.lag_sec();
        if lag > MAX_LAG_S {
            return Err(format!("the encoder is {lag:.0} s behind"));
        }
        SAVED.store(false, Ordering::SeqCst);
        let mut buf = [0u8; 64];
        let mut cd = CallData::on(&mut buf);
        // SAFETY: the replay buffer's own "save" procedure.
        unsafe {
            let ph = (self.o.obs_output_get_proc_handler)(self.replay);
            if !(self.o.proc_handler_call)(ph, c("save").as_ptr(), &mut cd) {
                return Err("OBS couldn't save the replay".into());
            }
        }
        let until = Instant::now() + Duration::from_secs(20);
        while !SAVED.load(Ordering::SeqCst) {
            if Instant::now() > until {
                return Err("OBS took too long to save the replay".into());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let mut buf = [0u8; 4096];
        let mut cd = CallData::on(&mut buf);
        let mut path: *const std::ffi::c_char = std::ptr::null();
        // SAFETY: "get_last_replay" writes the path into our call data.
        unsafe {
            let ph = (self.o.obs_output_get_proc_handler)(self.replay);
            (self.o.proc_handler_call)(ph, c("get_last_replay").as_ptr(), &mut cd);
            (self.o.calldata_get_string)(&cd, c("path").as_ptr(), &mut path);
        }
        let path = text(path);
        if path.is_empty() {
            Err("OBS didn't say where it saved the replay".into())
        } else {
            Ok(path)
        }
    }

    /// How many seconds of frames, since the replay buffer started, the
    /// encoder never got to (it couldn't keep up). 0 when not recording.
    fn lag_sec(&self) -> f64 {
        let fps = self.capture.as_ref().map_or(0, |c| c.fps);
        if !self.running() || fps == 0 {
            return 0.0;
        }
        // SAFETY: plain counters.
        let (rendered, encoded) = unsafe { ((self.o.obs_get_total_frames)().wrapping_sub(self.render_base), (self.o.obs_output_get_total_frames)(self.replay).max(0) as u32) };
        lag_from(rendered, encoded, fps)
    }

    /// The same for the session recording: seconds of frames rendered since
    /// it started that it hasn't been handed yet (it can fall many minutes
    /// behind while the replay buffer keeps up). 0 when it isn't running.
    fn session_lag_sec(&self) -> f64 {
        let fps = self.capture.as_ref().map_or(0, |c| c.fps);
        // SAFETY: our session output and plain counters.
        if self.session.is_null() || fps == 0 || !unsafe { (self.o.obs_output_active)(self.session) } {
            return 0.0;
        }
        let (rendered, written) = unsafe { ((self.o.obs_get_total_frames)().wrapping_sub(self.session_base), (self.o.obs_output_get_total_frames)(self.session).max(0) as u32) };
        lag_from(rendered, written, fps)
    }

    /// "fps=143.9 render skipped 3/9000 encode skipped 0/9000 behind 0.2 s".
    fn stats(&self) -> String {
        // SAFETY: plain counters.
        unsafe {
            let (dropped, total) = if self.replay.is_null() {
                (0, 0)
            } else {
                ((self.o.obs_output_get_frames_dropped)(self.replay), (self.o.obs_output_get_total_frames)(self.replay))
            };
            format!(
                "fps={:.1} render skipped {}/{} encode skipped {dropped}/{total} behind {:.1} s (auto-clip recording {:.0} s){}",
                (self.o.obs_get_active_fps)(),
                (self.o.obs_get_lagged_frames)(),
                (self.o.obs_get_total_frames)(),
                self.lag_sec(),
                self.session_lag_sec(),
                if self.profile.as_ref().is_some_and(|p| p.light) { " (light preset)" } else { "" }
            )
        }
    }

    /// Stops recording and shuts libobs down.
    pub fn stop(&mut self) {
        self.drop_outputs();
        self.drop_sources();
        if let Some(p) = &self.pacer {
            p.stop();
        }
        // SAFETY: nothing of ours is left in libobs.
        unsafe {
            (self.o.obs_set_output_source)(0, std::ptr::null_mut());
            if !self.scene.is_null() {
                (self.o.obs_source_release)((self.o.obs_scene_get_source)(self.scene));
            }
            (self.o.obs_shutdown)();
        }
    }
}

/// Returns memory Windows' heap keeps cached after big frees to the PC.
#[cfg(windows)]
fn give_back_memory() {
    #[repr(C)]
    struct OptimizeResources {
        version: u32,
        flags: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn HeapSetInformation(heap: *mut c_void, class: i32, info: *const c_void, len: usize) -> i32;
    }
    /// `HeapOptimizeResources`; a null heap means every heap of the process.
    const HEAP_OPTIMIZE_RESOURCES: i32 = 3;
    let info = OptimizeResources { version: 1, flags: 0 };
    // SAFETY: the documented call, with its structure and that structure's size.
    unsafe { HeapSetInformation(std::ptr::null_mut(), HEAP_OPTIMIZE_RESOURCES, &info as *const _ as *const c_void, std::mem::size_of::<OptimizeResources>()) };
}

#[cfg(not(windows))]
fn give_back_memory() {}

/// Now, in ms since 1970.
fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// Seconds of frames rendered but never encoded.
pub fn lag_from(rendered: u32, encoded: u32, fps: u32) -> f64 {
    if fps == 0 {
        return 0.0;
    }
    f64::from(rendered.saturating_sub(encoded)) / f64::from(fps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lag_counts_frames_never_encoded() {
        // The real case: 370 s at 120 fps with 63 s of frames never encoded.
        assert!((lag_from(44_436, 36_854, 120) - 63.2).abs() < 0.1);
        assert_eq!(lag_from(1000, 1000, 120), 0.0);
        assert_eq!(lag_from(1000, 1200, 120), 0.0);
        assert_eq!(lag_from(1000, 0, 0), 0.0);
    }

    #[test]
    fn picks_the_mic_by_name() {
        let items = vec![
            ("Default".to_string(), "default".to_string()),
            ("Microphone (Realtek(R) Audio)".to_string(), "{0.0.1.00000000}.{aaa}".to_string()),
            ("Headset Microphone (HyperX Cloud II)".to_string(), "{0.0.1.00000000}.{bbb}".to_string()),
        ];
        assert_eq!(pick_item(&items, "Headset Microphone (HyperX Cloud II)").as_deref(), Some("{0.0.1.00000000}.{bbb}"));
        assert_eq!(pick_item(&items, "microphone (realtek(r) audio)").as_deref(), Some("{0.0.1.00000000}.{aaa}"));
        assert_eq!(pick_item(&items, "HyperX Cloud II").as_deref(), Some("{0.0.1.00000000}.{bbb}"));
        assert_eq!(pick_item(&items, "Blue Yeti"), None);
    }

    #[test]
    fn window_strings_escape_colons() {
        assert_eq!(window_spec("A: B", "Cls", "game.exe"), "A#3A B:Cls:game.exe");
    }

    #[test]
    fn reads_capture_as_crosspov_sends_it() {
        let v = json!({
            "source": { "Screen": { "origin": [0, 0], "game": ["VALORANT-Win64-Shipping.exe", "UnrealWindow"] } },
            "size": [1920, 1080], "out_size": [1920, 1080], "fps": 144, "game_audio": 1.0, "desktop_audio": false,
            "apps": [["Discord.exe", 0.5, 3]], "mic": null, "mic_device": "default", "denoise_mic": false, "game_track": 2, "mic_track": 0
        });
        let cap: Capture = serde_json::from_value(v).unwrap();
        assert_eq!(cap.source, Source::Screen { origin: (0, 0), game: Some(("VALORANT-Win64-Shipping.exe".into(), "UnrealWindow".into())) });
        assert_eq!(cap.apps, vec![("Discord.exe".to_string(), 0.5, 3)]);
        assert_eq!((cap.game_track, cap.mic_track), (2, 0));
    }

    #[test]
    fn each_source_is_on_track_1_and_its_own() {
        assert_eq!(mask(0), 0b1);
        assert_eq!(mask(2), 0b11);
        assert_eq!(mask(6), 0b100001);
        assert_eq!(mask(7), 0b1, "no 7th track");
    }

    #[test]
    fn calldata_starts_as_an_empty_list() {
        let mut buf = [0xffu8; 64];
        let cd = CallData::on(&mut buf);
        assert_eq!(cd.size, std::mem::size_of::<usize>());
        assert!(cd.fixed && cd.capacity == 64);
        assert!(buf[..std::mem::size_of::<usize>()].iter().all(|b| *b == 0));
    }

    #[test]
    fn calldata_layout_matches_libobs() {
        assert_eq!(std::mem::size_of::<CallData>(), 4 * std::mem::size_of::<usize>());
        assert_eq!(std::mem::size_of::<lo::VideoInfo>(), 56);
    }
}
