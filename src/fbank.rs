//! Kaldi's log mel features, as sherpa-onnx computes them: 80 bands from 20 Hz to `high`, frames of
//! 25 ms every 10 ms that are centered (snip_edges = false), and samples in [-1, 1].
//!
//! `W` frames go through the transform at once, one in each lane.

use crate::kern::{F, Fuse, W};
use crate::team::{Shared, Team};

pub const BANDS: usize = 80;
const FRAME: usize = 400;
const SHIFT: usize = 160;
const HALF: usize = 256; // of the transform's 512 numbers
/// How far before its first sample's place a frame starts.
const EARLY: usize = 120;

pub struct Fbank {
    window: Vec<f32>,
    /// Each band's first bin, and its weights.
    bands: Vec<(usize, Vec<f32>)>,
    /// e^(-2 pi i k / 512) for k < 256
    turns: Vec<(f32, f32)>,
}

fn mel(hz: f64) -> f64 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

impl Fbank {
    pub fn new(high: f64) -> Fbank {
        let turn = 2.0 * std::f64::consts::PI;
        let window = (0..FRAME).map(|i| (0.5 - 0.5 * (turn * i as f64 / (FRAME - 1) as f64).cos()).powf(0.85) as f32).collect();
        let (low, high) = (mel(20.0), mel(high));
        let step = (high - low) / (BANDS + 1) as f64;
        let mut bands = Vec::new();
        for b in 0..BANDS {
            let (l, c, r) = (low + b as f64 * step, low + (b + 1) as f64 * step, low + (b + 2) as f64 * step);
            let mut first = 0;
            let mut weights = Vec::new();
            for k in 0..HALF {
                let m = mel(k as f64 * 31.25);
                if m > l && m < r {
                    if weights.is_empty() { first = k; }
                    weights.push(if m <= c { (m - l) / (c - l) } else { (r - m) / (r - c) } as f32);
                }
            }
            bands.push((first, weights));
        }
        let turns = (0..HALF).map(|k| turn * k as f64 / 512.0).map(|a| (a.cos() as f32, -a.sin() as f32)).collect();
        Fbank { window, bands, turns }
    }

    /// The frames that `n` samples give: only whole ones, or all when no more samples come.
    pub fn count(n: usize, done: bool) -> usize {
        if done { (n + SHIFT / 2) / SHIFT } else if n + EARLY < FRAME { 0 } else { (n + EARLY - FRAME) / SHIFT + 1 }
    }

    /// The first sample that frame `f` and those after it read, if it isn't one of the first frames.
    pub fn start(f: usize) -> usize {
        (f * SHIFT).saturating_sub(EARLY)
    }

    /// Appends frames `from..to` to `out`. `x` starts at sample `base`, and ends the recording if a
    /// frame reaches past it: there, and before sample 0, the sound is mirrored.
    pub fn run(&self, x: &[f32], base: usize, from: usize, to: usize, out: &mut Vec<f32>, team: &Team) {
        const PART: usize = 32;
        let (had, n) = (out.len(), to - from);
        out.resize(had + n * BANDS, 0.0);
        let all = Shared::new(&mut out[had..]);
        team.run(n.div_ceil(PART), &|i, _| {
            let (a, n) = (i * PART, PART.min(n - i * PART));
            // SAFETY: each frame has one task.
            self.part(x, base, from + a, unsafe { all.part(a * BANDS, n * BANDS) });
        });
    }

    /// The frames from `from` that fill `out`.
    fn part(&self, x: &[f32], base: usize, from: usize, out: &mut [f32]) {
        let end = (base + x.len()) as isize;
        let zero = F::splat(0.0);
        let mut samples = [[0f32; W]; FRAME];
        let (mut re, mut im) = ([zero; HALF], [zero; HALF]);
        let mut power = [zero; HALF];
        for (g, out) in out.chunks_mut(W * BANDS).enumerate() {
            let (f, lanes) = (from + g * W, out.len() / BANDS);
            for lane in 0..lanes {
                let first = ((f + lane) * SHIFT) as isize - EARLY as isize;
                for (i, s) in samples.iter_mut().enumerate() {
                    let mut at = first + i as isize;
                    while at < 0 || at >= end {
                        at = if at < 0 { -at - 1 } else { 2 * end - 1 - at };
                    }
                    s[lane] = x[at as usize - base];
                }
            }
            let mut mean = zero;
            for s in &samples {
                mean += F::from_array(*s);
            }
            mean /= F::splat(FRAME as f32);
            // Preemphasis and the window, two samples to each complex number, in the transform's order.
            re.fill(zero);
            im.fill(zero);
            let mut before = F::from_array(samples[0]) - mean;
            for i in 0..FRAME {
                let v = F::from_array(samples[i]) - mean;
                let made = before.fuse(F::splat(-0.97), v) * F::splat(self.window[i]);
                before = v;
                let to = (i / 2).reverse_bits() >> (usize::BITS - 8);
                if i % 2 == 0 { re[to] = made; } else { im[to] = made; }
            }
            let mut half = 1;
            while half < HALF {
                for k in 0..half {
                    let (c, s) = self.turns[k * (HALF / half)];
                    let (c, s) = (F::splat(c), F::splat(s));
                    let mut i = k;
                    while i < HALF {
                        let j = i + half;
                        let (r, m) = (re[j] * c - im[j] * s, re[j] * s + im[j] * c);
                        (re[j], im[j]) = (re[i] - r, im[i] - m);
                        (re[i], im[i]) = (re[i] + r, im[i] + m);
                        i += 2 * half;
                    }
                }
                half *= 2;
            }
            // The real signal's spectrum, from that of its even and odd samples.
            let h = F::splat(0.5);
            for k in 0..HALF {
                let o = (HALF - k) % HALF;
                let (er, ei) = ((re[k] + re[o]) * h, (im[k] - im[o]) * h);
                let (or, oi) = ((im[k] + im[o]) * h, (re[o] - re[k]) * h);
                let (c, s) = (F::splat(self.turns[k].0), F::splat(self.turns[k].1));
                let (r, i) = (er + or * c - oi * s, ei + or * s + oi * c);
                power[k] = r * r + i * i;
            }
            for (b, (first, weights)) in self.bands.iter().enumerate() {
                let mut all = zero;
                for (w, p) in weights.iter().zip(&power[*first..]) {
                    all += F::splat(*w) * *p;
                }
                for (lane, v) in all.to_array().iter().take(lanes).enumerate() {
                    // Libraries differ in the last bit of an f32's logarithm, and so would the builds' texts.
                    out[lane * BANDS + b] = (v.max(f32::EPSILON) as f64).ln() as f32;
                }
            }
        }
    }
}
