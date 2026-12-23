// CrossPOV Recorder: records games with OBS Studio's libobs.
// Copyright (C) 2026 CrossPOV
//
// This program is free software; you can redistribute it and/or modify it
// under the terms of the GNU General Public License as published by the Free
// Software Foundation; either version 2 of the License, or (at your option)
// any later version. See LICENSE.

//! Helps OBS's Game Capture out of a loop it can't leave by itself. When its
//! helper finishes loading the hook just after Game Capture found that hook,
//! Game Capture starts over and tells the hook to stop. A hook that isn't
//! capturing yet never takes that message, so it stays: Game Capture reads it
//! back as its own on every try, gives up after one frame and sends it again
//! (Path of Exile 2 went thousands of tries without a picture).

/// Takes back the "stop" left waiting for the hook in the game whose window
/// has this class. Only opens the hook's own named event, never the game.
#[cfg(windows)]
pub fn clear_stop(class: &str) {
    use std::ffi::c_void;
    #[link(name = "user32")]
    extern "system" {
        fn FindWindowExW(parent: *mut c_void, after: *mut c_void, class: *const u16, title: *const u16) -> *mut c_void;
        fn GetWindowThreadProcessId(window: *mut c_void, pid: *mut u32) -> u32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenEventW(access: u32, inherit: i32, name: *const u16) -> *mut c_void;
        fn ResetEvent(event: *mut c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }
    const EVENT_MODIFY_STATE: u32 = 2;
    if class.is_empty() {
        return;
    }
    let class = wide(class);
    let mut window = std::ptr::null_mut();
    // No more windows than anyone has, in case they change while we look.
    for _ in 0..64 {
        // SAFETY: NUL-terminated strings, a window handle (Windows checks it) and our own event handle.
        unsafe {
            window = FindWindowExW(std::ptr::null_mut(), window, class.as_ptr(), std::ptr::null());
            if window.is_null() {
                return;
            }
            let mut pid = 0;
            GetWindowThreadProcessId(window, &mut pid);
            let event = OpenEventW(EVENT_MODIFY_STATE, 0, wide(&stop_event(pid)).as_ptr());
            if !event.is_null() {
                ResetEvent(event);
                CloseHandle(event);
            }
        }
    }
}

#[cfg(not(windows))]
pub fn clear_stop(_class: &str) {}

/// OBS's name for the hook's "stop" event in process `pid`
/// (EVENT_CAPTURE_STOP in graphics-hook-info.h, then the process id).
#[cfg(any(windows, test))]
fn stop_event(pid: u32) -> String {
    format!("CaptureHook_Stop{pid}")
}

#[cfg(windows)]
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_the_event_as_obs_does() {
        assert_eq!(stop_event(7408), "CaptureHook_Stop7408");
    }

    #[test]
    fn no_such_window_is_fine() {
        clear_stop("CrossPOV no such class");
        clear_stop("");
    }
}
