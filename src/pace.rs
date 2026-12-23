// CrossPOV Recorder: records games with OBS Studio's libobs.
// Copyright (C) 2026 CrossPOV
//
// This program is free software; you can redistribute it and/or modify it
// under the terms of the GNU General Public License as published by the Free
// Software Foundation; either version 2 of the License, or (at your option)
// any later version. See LICENSE.

//! Lets libobs' graphics thread rest between frames instead of spinning.
//!
//! libobs waits for the next frame with Sleep (whole milliseconds, up to one
//! less than what's left) and then spins on the clock for the last 1-2 ms of
//! every frame. At 120 fps that spinning is more than 10% of a CPU core for
//! as long as a game is recorded, taken from the game.
//!
//! The last thing the graphics thread does before that wait is run the tasks
//! queued for it (`obs_queue_task`). So there's always one task of ours in
//! the queue: it waits on a high-resolution timer until just before the next
//! frame is due, and libobs then spins only for what's left. libobs still
//! decides when the frame starts, so the recording is the same.
//!
//! A task can't queue the next one itself (on the graphics thread
//! `obs_queue_task` runs it right away), so a small thread does it.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::thread::Thread;

use crate::libobs::{Obs, Task, OBS_TASK_GRAPHICS};

/// Stop resting this long before the frame is due: the timer wakes a few
/// tenths of a millisecond late, and libobs waits out the rest precisely.
const MARGIN_NS: u64 = 400_000;
/// Slower than 20 fps (the idle canvas): libobs' own wait costs nothing
/// there, and resting would hold up other tasks for that long.
const MAX_INTERVAL_NS: u64 = 50_000_000;

/// How long to rest at `now`, in the frame that began at `frame`.
fn rest_ns(now: u64, frame: u64, interval: u64) -> Option<u64> {
    if interval > MAX_INTERVAL_NS {
        return None;
    }
    (frame + interval).checked_sub(now)?.checked_sub(MARGIN_NS).filter(|&ns| ns > 0 && ns <= interval)
}

struct State {
    frame_time: unsafe extern "C" fn() -> u64,
    interval: unsafe extern "C" fn() -> u64,
    now: unsafe extern "C" fn() -> u64,
    queue: unsafe extern "C" fn(i32, Task, *mut c_void, bool),
    timer: timer::Timer,
    /// Our task is in libobs' queue.
    queued: AtomicBool,
    /// Whether tasks may be queued. Held while queueing, and while libobs'
    /// video is reset (which frees the queue).
    open: Mutex<bool>,
}

impl State {
    fn open(&self) -> MutexGuard<'_, bool> {
        self.open.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The task: runs on libobs' graphics thread at the end of each frame.
unsafe extern "C" fn rest(param: *mut c_void) {
    // SAFETY: `param` is the State `Pacer::start` leaked; libobs' own clocks.
    let (s, helper) = unsafe { &*(param as *const (State, std::sync::OnceLock<Thread>)) };
    s.queued.store(false, Ordering::SeqCst);
    let ns = unsafe { rest_ns((s.now)(), (s.frame_time)(), (s.interval)()) };
    if let Some(ns) = ns {
        s.timer.wait(ns);
    }
    if let Some(t) = helper.get() {
        t.unpark();
    }
}

/// Keeps `rest` in libobs' queue. Lives as long as the recorder.
pub struct Pacer(&'static (State, std::sync::OnceLock<Thread>));

impl Pacer {
    /// None where Windows has no high-resolution timers (before Windows 10
    /// 1803): libobs then waits as it always did.
    pub fn start(o: &Obs) -> Option<Pacer> {
        let state = State {
            frame_time: o.obs_get_video_frame_time,
            interval: o.obs_get_frame_interval_ns,
            now: o.os_gettime_ns,
            queue: o.obs_queue_task,
            timer: timer::Timer::new()?,
            queued: AtomicBool::new(false),
            open: Mutex::new(false),
        };
        // Leaked: a task may still be waiting in libobs when the recorder stops.
        let shared: &'static _ = Box::leak(Box::new((state, std::sync::OnceLock::new())));
        let thread = std::thread::Builder::new().name("frame pacing".into()).spawn(move || Self::keep_queued(shared)).ok()?;
        let _ = shared.1.set(thread.thread().clone());
        Some(Pacer(shared))
    }

    fn keep_queued(shared: &'static (State, std::sync::OnceLock<Thread>)) {
        let s = &shared.0;
        loop {
            std::thread::park();
            let open = s.open();
            if *open && !s.queued.swap(true, Ordering::SeqCst) {
                // SAFETY: libobs' video is set up (`open`) and stays so while
                // we hold the lock; `shared` is never freed.
                unsafe { (s.queue)(OBS_TASK_GRAPHICS, rest, shared as *const _ as *mut c_void, false) };
            }
        }
    }

    /// Runs `reset` (which sets libobs' video up again) with nothing being
    /// queued meanwhile, then paces the new graphics thread if it worked.
    pub fn around_reset(&self, reset: impl FnOnce() -> bool) -> bool {
        let mut open = self.0 .0.open();
        *open = false;
        let ok = reset();
        // The reset emptied the queue.
        self.0 .0.queued.store(false, Ordering::SeqCst);
        *open = ok;
        drop(open);
        if let Some(t) = self.0 .1.get() {
            t.unpark();
        }
        ok
    }

    /// Before libobs shuts down: queue nothing more.
    pub fn stop(&self) {
        *self.0 .0.open() = false;
    }
}

#[cfg(windows)]
mod timer {
    use std::ffi::c_void;

    const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 2;
    const TIMER_ALL_ACCESS: u32 = 0x1F_0003;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateWaitableTimerExW(attributes: *const c_void, name: *const u16, flags: u32, access: u32) -> *mut c_void;
        fn SetWaitableTimer(timer: *mut c_void, due: *const i64, period: i32, routine: *const c_void, arg: *const c_void, resume: i32) -> i32;
        fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
    }

    /// A timer that isn't tied to Windows' 1-15 ms clock ticks.
    pub struct Timer(*mut c_void);
    // SAFETY: a timer handle can be used from any thread.
    unsafe impl Send for Timer {}
    unsafe impl Sync for Timer {}

    impl Timer {
        pub fn new() -> Option<Timer> {
            // SAFETY: no attributes and no name; null means it failed.
            let h = unsafe { CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS) };
            (!h.is_null()).then_some(Timer(h))
        }

        pub fn wait(&self, ns: u64) {
            // Negative: from now, in 100 ns units.
            let due = -((ns / 100) as i64);
            // SAFETY: our timer handle, and `due` outlives the call.
            unsafe {
                if SetWaitableTimer(self.0, &due, 0, std::ptr::null(), std::ptr::null(), 0) != 0 {
                    WaitForSingleObject(self.0, 100);
                }
            }
        }
    }
}

#[cfg(not(windows))]
mod timer {
    pub struct Timer;
    impl Timer {
        pub fn new() -> Option<Timer> {
            None
        }
        pub fn wait(&self, _ns: u64) {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rests_until_just_before_the_next_frame() {
        let frame = 1_000_000_000;
        let i120 = 8_333_333;
        assert_eq!(rest_ns(frame + 1_000_000, frame, i120), Some(i120 - 1_000_000 - MARGIN_NS));
        assert_eq!(rest_ns(frame + i120 - 100_000, frame, i120), None, "too close");
        assert_eq!(rest_ns(frame + 2 * i120, frame, i120), None, "already late");
        assert_eq!(rest_ns(frame - 5 * i120, frame, i120), None, "never longer than a frame");
        assert_eq!(rest_ns(frame, frame, 200_000_000), None, "the idle canvas");
    }

    #[cfg(windows)]
    #[test]
    fn the_timer_waits_about_that_long() {
        let t = timer::Timer::new().expect("high-resolution timers");
        let start = std::time::Instant::now();
        for _ in 0..20 {
            t.wait(3_000_000);
        }
        let each = start.elapsed().as_secs_f64() * 1000.0 / 20.0;
        assert!((2.9..20.0).contains(&each), "{each} ms");
    }
}
