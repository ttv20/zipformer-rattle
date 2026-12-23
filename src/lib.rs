//! The engine as a C library, for WebAssembly, Android, Windows and Linux. rustc builds this one: Rattle has no
//! `cdylib` and compiles for x86-64 Linux only.
//!
//!     engine = zfr_open(path, threads), or model = zfr_alloc(size), fill it,
//!     engine = zfr_load(model, size, threads)
//!                                                   0 if it isn't a model
//!     stream = zfr_stream(engine, beam, threads, live)
//!     zfr_push(engine, stream, samples, count) ...; zfr_finish(engine, stream)
//!     text = zfr_text(engine, stream), a UTF-8 string that ends in 0 and lives until the next call
//!     zfr_end(stream); zfr_unload(engine)
//!
//! `detail.rs` adds what the search saw besides the text, and `parts.rs` the parts for a search of one's own.

mod detail;
mod encoder;
mod engine;
mod fbank;
mod kern;
mod linear;
mod model;
mod parts;
mod search;
mod team;
mod unpack;

use engine::{Engine, Stream};

pub struct Handle {
    stream: Stream,
    text: Vec<u8>,
    paths: Option<detail::Held>,
}

/// Whether this file's INT8 product is exact on this computer.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn zfr_fits() -> bool {
    linear::fits()
}

/// Room for `size` bytes at a multiple of 4. `zfr_free` takes it back, or `zfr_load`.
#[unsafe(no_mangle)]
pub extern "C" fn zfr_alloc(size: usize) -> *mut u8 {
    Box::into_raw(vec![0u32; size.div_ceil(4)].into_boxed_slice()).cast()
}

/// # Safety
/// `at` is from `zfr_alloc(size)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_free(at: *mut u8, size: usize) {
    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(at.cast::<u32>(), size.div_ceil(4))) });
}

/// # Safety
/// `at` is from `zfr_alloc(size)`. The engine runs from it, and gives it back at its end. `threads` help to
/// unpack a small file, whose bytes go back at once.
///
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_load(at: *mut u8, size: usize, threads: usize) -> *mut Engine {
    unsafe fn free(at: *mut u8, size: usize) {
        unsafe { zfr_free(at, size) }
    }
    handle(Engine::new(unsafe { model::Bytes::new(at, size, free) }, threads))
}

/// The same for a file, whose pages stay the system's: they count as its cache, not as memory of the app.
///
/// # Safety
/// `path` ends in 0, and nobody changes the file until the engine's end.
#[cfg(any(unix, windows))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_open(path: *const std::ffi::c_char, threads: usize) -> *mut Engine {
    let path = unsafe { std::ffi::CStr::from_ptr(path) }.to_string_lossy();
    handle(model::Bytes::open(&path).and_then(|m| Engine::new(m, threads)))
}

/// Writes the file that `zfr_open` runs from, out of a small one. Says whether it could.
///
/// # Safety
/// Both paths end in 0.
#[cfg(any(unix, windows))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_unpack(from: *const std::ffi::c_char, to: *const std::ffi::c_char) -> bool {
    let path = |p| unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy();
    model::unpacked(&path(from), &path(to)).is_ok()
}

fn handle(engine: Result<Engine, String>) -> *mut Engine {
    engine.map_or(std::ptr::null_mut(), |e| Box::into_raw(Box::new(e)))
}

/// The silence, in seconds, that the model needs after the sound.
///
/// # Safety
/// `engine` is from `zfr_open` or `zfr_load`, here and below.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_tail(engine: *const Engine, live: bool) -> f32 {
    unsafe { &*engine }.tail(live)
}

/// # Safety
/// See `zfr_tail`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_stream(engine: *const Engine, beam: usize, threads: usize, live: bool) -> *mut Handle {
    let stream = unsafe { &*engine }.stream(beam.max(1), threads, live);
    Box::into_raw(Box::new(Handle { stream, text: Vec::new(), paths: None }))
}

/// # Safety
/// `stream` is from `zfr_stream`, here and below, and `samples` has `count` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_push(engine: *const Engine, stream: *mut Handle, samples: *const f32, count: usize) {
    unsafe { (*engine).push(&mut (*stream).stream, std::slice::from_raw_parts(samples, count)) }
}

/// # Safety
/// See `zfr_push`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_finish(engine: *const Engine, stream: *mut Handle) {
    unsafe { (*engine).finish(&mut (*stream).stream) }
}

/// # Safety
/// See `zfr_push`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_text(engine: *const Engine, stream: *mut Handle) -> *const u8 {
    let handle = unsafe { &mut *stream };
    handle.text = unsafe { &*engine }.text(&handle.stream).into_bytes();
    handle.text.push(0);
    handle.text.as_ptr()
}

/// # Safety
/// `stream` isn't used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_end(stream: *mut Handle) {
    drop(unsafe { Box::from_raw(stream) });
}

/// # Safety
/// `engine` and its streams aren't used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_unload(engine: *mut Engine) {
    drop(unsafe { Box::from_raw(engine) });
}
