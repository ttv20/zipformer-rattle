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
#![cfg_attr(target_feature = "fp16", feature(f16, stdarch_neon_f16))]

mod coder;
mod detail;
mod encoder;
mod engine;
mod fbank;
mod kern;
mod linear;
mod model;
mod parts;
mod phrases;
mod search;
mod team;
mod unpack;

use engine::{Engine, Stream};
use phrases::Phrases;
use std::sync::Arc;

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
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_load(at: *mut u8, size: usize, threads: usize) -> *mut Engine {
    handle(Engine::new(unsafe { bytes(at, size) }, threads))
}

unsafe fn bytes(at: *mut u8, size: usize) -> model::Bytes {
    unsafe fn free(at: *mut u8, size: usize) {
        unsafe { zfr_free(at, size) }
    }
    unsafe { model::Bytes::new(at, size, free) }
}

/// The same for a small file that was made over another model, `base`, whose bytes go back at once, too.
///
/// # Safety
/// As in `zfr_load`, for both.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_load_over(base: *mut u8, length: usize, at: *mut u8, size: usize, threads: usize) -> *mut Engine {
    let (base, small) = unsafe { (bytes(base, length), bytes(at, size)) };
    handle(small.whole(Some(base), threads).and_then(|m| Engine::new(m, threads)))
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

/// Writes the file that `zfr_open` runs from, out of a small one. Says whether it could. `base` is the model, of
/// either kind, that the small file was made over, or null.
///
/// # Safety
/// The paths end in 0.
#[cfg(any(unix, windows))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_unpack_over(from: *const std::ffi::c_char, base: *const std::ffi::c_char, to: *const std::ffi::c_char) -> bool {
    let path = |p| unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy();
    let base = (!base.is_null()).then(|| path(base));
    model::unpacked(&path(from), base.as_deref(), &path(to)).is_ok()
}

/// # Safety
/// As in `zfr_unpack_over`.
#[cfg(any(unix, windows))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_unpack(from: *const std::ffi::c_char, to: *const std::ffi::c_char) -> bool {
    unsafe { zfr_unpack_over(from, std::ptr::null(), to) }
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

/// Phrases to prefer, one on a line, of which each may have a weight.
///
/// # Safety
/// `text` ends in 0, and `weights` has a number for each of its lines, or is null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_phrases(text: *const std::ffi::c_char, weights: *const f32) -> *const Phrases {
    let text = unsafe { std::ffi::CStr::from_ptr(text) }.to_string_lossy();
    let weight = |i| if weights.is_null() { 1.0 } else { unsafe { *weights.add(i) } };
    Arc::into_raw(Arc::new(Phrases::new(text.lines().enumerate().map(|(i, line)| (line, weight(i))))))
}

/// # Safety
/// `phrases` is from `zfr_phrases`, here and below, and isn't used again. Streams that have it may go on.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_phrases_end(phrases: *const Phrases) {
    drop(unsafe { Arc::from_raw(phrases) });
}

/// # Safety
/// `stream` is from `zfr_stream`, and has had no sound yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_prefer(stream: *mut Handle, phrases: *const Phrases) {
    unsafe { Arc::increment_strong_count(phrases) };
    unsafe { &mut *stream }.stream.search.phrases = Some(unsafe { Arc::from_raw(phrases) });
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

/// For the encoder on a GPU, in web/gpu.js: ends a whole recording like `zfr_finish`, but gives the features that
/// are left, `n` rows of 80, instead of running the encoder over them.
///
/// # Safety
/// See `zfr_push`.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_features(engine: *const Engine, stream: *mut Handle, n: *mut usize) -> *const f32 {
    let features = unsafe { (*engine).features(&mut (*stream).stream) };
    unsafe { *n = features.len() / fbank::BANDS };
    features.as_ptr()
}

/// Goes on to the text from `count` numbers that such an encoder made of them. `zfr_finish` can do so without them.
///
/// # Safety
/// See `zfr_push`.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_search(engine: *const Engine, stream: *mut Handle, rows: *const f32, count: usize) {
    unsafe { (*engine).search(&mut (*stream).stream, std::slice::from_raw_parts(rows, count)) }
}

/// The model as it is in memory, where each four inputs' weights are in groups of `zfr_group`.
///
/// # Safety
/// See `zfr_tail`.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_file(engine: *const Engine) -> *const u8 {
    unsafe { &*engine }.file.all().as_ptr()
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn zfr_group() -> usize {
    linear::GROUP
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
