//! What the search saw besides its text: the paths that left the beam, how sure the model was of each
//! token, and how well given texts fit a part of the sound. The caller asks before the first sound:
//!
//!     zfr_detail(stream, gap)                 then zfr_push and zfr_finish, as always
//!     paths = zfr_paths(stream)               flat arrays, described in zfr.h, until the stream's next call
//!     zfr_score(engine, stream, from, to, a, b, tokens, counts, n, out)

use crate::Handle;
use crate::engine::Engine;
use crate::kern::{self, room};
use crate::search::{Path, Search, Transducer, log_add, log_sum};

/// `Flat`'s arrays, as `zfr_paths` in zfr.h.
#[repr(C)]
pub struct Paths {
    count: usize,
    finals: usize,
    start: *const u32,
    score: *const f32,
    step: *const u32,
    best: *const f32,
    token: *const u32,
    at: *const u32,
    sure: *const f32,
    steps: usize,
    row: *const u32,
}

#[derive(Default)]
struct Flat {
    start: Vec<u32>,
    score: Vec<f32>,
    step: Vec<u32>,
    best: Vec<f32>,
    token: Vec<u32>,
    at: Vec<u32>,
    sure: Vec<f32>,
    row: Vec<u32>,
}

pub struct Held(#[allow(dead_code)] Flat, Paths);

impl Flat {
    fn add(&mut self, s: &Search, path: &Path, step: u32, best: f32) {
        let from = self.token.len();
        let mut at = path.node;
        while at > 0 {
            let node = &s.nodes[at - 1];
            self.token.push(node.token);
            self.at.push(node.step);
            self.sure.push(node.sure);
            at = node.before;
        }
        self.token[from..].reverse();
        self.at[from..].reverse();
        self.sure[from..].reverse();
        self.start.push(self.token.len() as u32);
        self.score.push(path.score);
        self.step.push(step);
        self.best.push(best);
    }
}

fn flat(s: &Search) -> Held {
    let mut f = Flat { start: vec![0], ..Flat::default() };
    let mut finals: Vec<&Path> = s.paths.iter().collect();
    // Keeps the order of equals, like `Transducer::best`.
    finals.sort_by(|a, b| b.rank().total_cmp(&a.rank()));
    if let Some(d) = &s.detail {
        f.row = d.steps.clone();
        for path in &finals {
            f.add(s, path, (d.steps.len() as u32).saturating_sub(1), finals[0].score);
        }
        let mut fell: Vec<&(Path, u32, f32)> = d.fell.values().filter(|x| !finals.iter().any(|p| p.key() == x.0.key())).collect();
        fell.sort_by_key(|x| (x.1, x.0.node));
        for (path, step, best) in fell {
            f.add(s, path, *step, *best);
        }
    }
    let paths = Paths {
        count: f.score.len(),
        finals: finals.len().min(f.score.len()),
        start: f.start.as_ptr(),
        score: f.score.as_ptr(),
        step: f.step.as_ptr(),
        best: f.best.as_ptr(),
        token: f.token.as_ptr(),
        at: f.at.as_ptr(),
        sure: f.sure.as_ptr(),
        steps: f.row.len(),
        row: f.row.as_ptr(),
    };
    Held(f, paths)
}

impl Transducer {
    /// log P(steps `from` to `to` | text) for each of `texts`, after the two tokens `last`: over all the ways
    /// to place its tokens on the steps, at most one on each.
    fn score(&self, s: &mut Search, from: usize, to: usize, last: [i32; 2], texts: &[&[i32]]) -> Vec<f32> {
        let (dim, vocab) = (self.joiner.k, self.joiner.n);
        // The decoder's outputs that any text needs, and which of them each text has before each token and at its end.
        let mut outputs: Vec<usize> = Vec::new();
        let mut states: Vec<Vec<usize>> = Vec::new();
        for text in texts {
            let mut last = last;
            let mut state = Vec::new();
            for next in text.iter().map(|t| Some(*t)).chain([None]) {
                let at = self.output(last, s);
                state.push(outputs.iter().position(|o| *o == at).unwrap_or(outputs.len()));
                if state[state.len() - 1] == outputs.len() {
                    outputs.push(at);
                }
                last = [last[1], next.unwrap_or(0)];
            }
            states.push(state);
        }
        let n = outputs.len();
        // For each text, the score of having emitted its first 0, 1, ... tokens.
        let mut sums: Vec<Vec<f32>> = states.iter().map(|x| (0..x.len()).map(|i| if i == 0 { 0.0 } else { f32::NEG_INFINITY }).collect()).collect();
        let Some(d) = &s.detail else { return vec![f32::NEG_INFINITY; texts.len()] };
        for step in from..to.min(d.steps.len()) {
            let row = d.steps[step];
            let masked = step > 0 && d.steps[step - 1] == row;
            let joined = room(&mut s.joined, n * dim);
            for (at, to) in outputs.iter().zip(joined.chunks_exact_mut(dim)) {
                to.copy_from_slice(&d.rows[row as usize * dim..][..dim]);
                kern::zip(to, &s.outputs[*at..at + dim], |a, b| kern::tanh(a + b));
            }
            let logits = room(&mut s.logits, n * vocab);
            self.logits(joined, masked, logits, &mut s.q, &s.team);
            let all: Vec<f32> = logits.chunks_exact(vocab).map(log_sum).collect();
            let log = |state: usize, token: i32| logits[state * vocab + token as usize] - all[state];
            for ((text, state), sum) in texts.iter().zip(&states).zip(&mut sums) {
                for i in (0..sum.len()).rev() {
                    let stay = sum[i] + log(state[i], 0);
                    sum[i] = if i == 0 { stay } else { log_add(stay, sum[i - 1] + log(state[i - 1], text[i - 1])) };
                }
            }
        }
        sums.iter().map(|sum| sum[sum.len() - 1]).collect()
    }
}

/// # Safety
/// `stream` is from `zfr_stream`, here and below, and has had no sound yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_detail(stream: *mut Handle, gap: f32) {
    unsafe { &mut *stream }.stream.search.detail(gap);
}

/// # Safety
/// See `zfr_detail`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_paths(stream: *mut Handle) -> *const Paths {
    let handle = unsafe { &mut *stream };
    &handle.paths.insert(flat(&handle.stream.search)).1
}

/// # Safety
/// `engine` is the stream's, `counts` and `out` have `n` numbers, and `tokens` has as many as `counts` adds up to, all in the vocabulary.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfr_score(engine: *const Engine, stream: *mut Handle, from: usize, to: usize, a: i32, b: i32,
                                   tokens: *const i32, counts: *const usize, n: usize, out: *mut f32) {
    let (t, s) = unsafe { (&(*engine).transducer, &mut (*stream).stream.search) };
    let mut at = 0;
    let mut texts: Vec<&[i32]> = Vec::with_capacity(n);
    for i in 0..n {
        unsafe {
            texts.push(std::slice::from_raw_parts(tokens.add(at), *counts.add(i)));
            at += *counts.add(i);
        }
    }
    let team = s.team.clone();
    let scores = team.gather(|| t.score(s, from, to, [a, b], &texts));
    unsafe { std::ptr::copy_nonoverlapping(scores.as_ptr(), out, n) };
}
