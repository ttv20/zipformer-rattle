//! The engine's parts one at a time, for a caller that runs a search of its own over whole recordings.
//!
//!     parts = zfr_parts(threads)
//!     rows = zfr_encode(engine, parts, samples, count, &n)    n rows of zfr_dims' k, a whole recording
//!     zfr_twice(engine, row)                                   an adaptive model's second step of this row
//!     zfr_decoder(engine, parts, a, b, out)                    k numbers for the last two tokens (-1: none)
//!     zfr_joiner(engine, parts, rows, decoders, n, masked, out) n x vocab logits, row i with decoder i
//!     zfr_parts_end(parts)

use crate::encoder::State;
use crate::engine::Engine;
use crate::fbank::Fbank;
use crate::kern::room;
use crate::linear;
use crate::team::Team;
use std::sync::Arc;

pub struct Parts {
    team: Arc<Team>,
    q: Vec<linear::Q>,
    rows: Vec<f32>,
    joined: Vec<f32>,
    out: Vec<f32>,
}

/// The buffers and threads of one caller.
#[unsafe(no_mangle)]
pub extern "C" fn zfr_parts(threads: usize) -> *mut Parts {
    let team = Arc::new(Team::new(threads));
    Box::into_raw(Box::new(Parts { team, q: Vec::new(), rows: Vec::new(), joined: Vec::new(), out: Vec::new() }))
}

/// The width of the encoder's rows and of the decoder's output, and the number of tokens.
///
/// # Safety
/// `engine` is from `zfr_open` or `zfr_load`, here and below, and `parts` from `zfr_parts`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_dims(engine: *const Engine, k: *mut usize, vocab: *mut usize) {
    let t = &unsafe { &*engine }.transducer;
    unsafe {
        *k = t.joiner.k;
        *vocab = t.joiner.n;
    }
}

/// Encodes a whole recording (the mode that doesn't stream) at once, also a long one, which a stream would cut. The rows live until the next call.
///
/// # Safety
/// See `zfr_dims`; `samples` has `count` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_encode(engine: *const Engine, parts: *mut Parts, samples: *const f32, count: usize,
                                    n: *mut usize) -> *const f32 {
    let (e, p) = unsafe { (&*engine, &mut *parts) };
    let samples = unsafe { std::slice::from_raw_parts(samples, count) };
    let to = Fbank::count(count, true);
    let mut features = Vec::new();
    let mode = &e.encoder.modes[e.mode(false)];
    let mut state = State::new(p.team.clone());
    let team = p.team.clone();
    p.rows = team.gather(|| {
        e.fbank.run(samples, 0, 0, to, &mut features, &team);
        e.encoder.run(&features, to, mode, &mut state)
    });
    unsafe { *n = p.rows.len() / e.transducer.joiner.k };
    p.rows.as_ptr()
}

/// Whether an adaptive model steps over this row a second time, with its mask (`zfr_joiner`'s `masked`).
///
/// # Safety
/// See `zfr_dims`; `row` has k numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_twice(engine: *const Engine, row: *const f32) -> bool {
    let t = &unsafe { &*engine }.transducer;
    match &t.extra {
        Some(x) => t.twice(x, unsafe { std::slice::from_raw_parts(row, t.joiner.k) }),
        None => false,
    }
}

/// # Safety
/// See `zfr_dims`; `out` has room for k numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_decoder(engine: *const Engine, parts: *mut Parts, a: i32, b: i32, out: *mut f32) {
    let (t, p) = unsafe { (&(*engine).transducer, &mut *parts) };
    p.out.clear();
    t.decode([a, b], &mut p.out, &mut p.q);
    unsafe { std::ptr::copy_nonoverlapping(p.out.as_ptr(), out, p.out.len()) };
}

/// Logits for `n` pairs of an encoder row and a decoder output, as the search computes them.
///
/// # Safety
/// See `zfr_dims`; `rows` and `decoders` have n x k numbers, `out` room for n x vocab.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_joiner(engine: *const Engine, parts: *mut Parts, rows: *const f32, decoders: *const f32,
                                    n: usize, masked: bool, out: *mut f32) {
    let (t, p) = unsafe { (&(*engine).transducer, &mut *parts) };
    let (dim, vocab) = (t.joiner.k, t.joiner.n);
    let rows = unsafe { std::slice::from_raw_parts(rows, n * dim) };
    let decoders = unsafe { std::slice::from_raw_parts(decoders, n * dim) };
    let joined = room(&mut p.joined, n * dim);
    crate::search::join(rows, decoders, joined);
    let logits = unsafe { std::slice::from_raw_parts_mut(out, n * vocab) };
    let team = p.team.clone();
    team.gather(|| t.logits(&p.joined[..n * dim], masked, logits, &mut p.q, &team));
}

/// # Safety
/// `parts` isn't used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_parts_end(parts: *mut Parts) {
    drop(unsafe { Box::from_raw(parts) });
}

/// Whether this CPU has AVX-VNNI, so that the build which uses it can run here.
#[cfg(target_arch = "x86_64")]
#[unsafe(no_mangle)]
pub extern "C" fn zfr_has_vnni() -> bool {
    std::arch::is_x86_feature_detected!("avxvnni")
}
