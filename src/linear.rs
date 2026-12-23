//! The INT8 matrix products. Rattle compiles the portable code (its backend turns `madd` into VPMADDWD).
//! rustc's builds replace only `madd`, or the kernel where there is a dot product, by the instruction.

use crate::kern::*;
use crate::model::Weights;
use crate::team::{Shared, Team};
use std::simd::prelude::*;

/// The columns of an INT8 panel in the file, one or two of `NR`.
pub const PANEL: usize = 16;

/// A dynamically quantized linear layer. The input is scaled to 8 bits by its own range, like
/// ONNX's DynamicQuantizeLinear, and the weights are the export's.
pub struct Linear {
    pub k: usize,
    pub n: usize,
    /// Panels of `PANEL` columns: for each group of `GROUP` inputs, `PANEL` * `GROUP` weights.
    w: Weights,
    /// Each column's sum, for a kernel that takes unsigned or offset inputs.
    sums: Vec<i32>,
    /// What one unit of each column's weights is worth. These three are padded to whole panels.
    scale: Vec<f32>,
    bias: Vec<f32>,
}

/// Turns groups of four inputs, as they are in the file, into those that this build's kernel takes.
pub fn regroup(w: &mut [i8]) {
    if GROUP == 4 {
        return;
    }
    type H = Simd<u16, PANEL>;
    for group in w.chunks_exact_mut(4 * PANEL) {
        let at = group.as_mut_ptr().cast::<H>();
        // SAFETY: a group is two vectors of 32 bytes.
        unsafe {
            let (first, last) = at.read_unaligned().deinterleave(at.add(1).read_unaligned());
            at.write_unaligned(first);
            at.add(1).write_unaligned(last);
        }
    }
}

/// For tools/shrink.py: where each layer's weights are in the file, its number of inputs, the sum of its
/// rows' products with themselves, and how many rows there were.
#[cfg(feature = "calibrate")]
pub static SEEN: std::sync::Mutex<Vec<(usize, usize, Vec<f32>, usize)>> = std::sync::Mutex::new(Vec::new());

#[cfg(feature = "calibrate")]
fn see(x: &[f32], t: usize, k: usize, of: usize) {
    let mut all = SEEN.lock().unwrap();
    let i = all.iter().position(|s| s.0 == of).unwrap_or(all.len());
    if i == all.len() {
        all.push((of, k, vec![0f32; k * k], 0));
    }
    let turned: Vec<f32> = (0..k * t).map(|i| x[i % t * k + i / t]).collect();
    let (mut packed, mut made) = (Vec::new(), vec![0f32; k * k]);
    pack_rows(x, k, t, k, &mut packed);
    // SAFETY: `made` has k rows of k.
    unsafe { gemm(&turned, t, k, &packed, t, k, made.as_mut_ptr(), k) };
    zip(&mut all[i].2, &made, |a, b| a + b);
    all[i].3 += t;
}

impl Linear {
    pub fn new(k: usize, n: usize, w: Weights, sums: Vec<i32>, scale: Vec<f32>, bias: Vec<f32>) -> Linear {
        let wide = n.next_multiple_of(PANEL);
        assert!(sums.len() == wide && scale.len() == wide && bias.len() == wide);
        Linear { k, n, w, sums, scale, bias }
    }

    /// `out` = `x` * weights + bias, for `t` rows.
    pub fn run(&self, x: &[f32], t: usize, out: &mut [f32], q: &mut Vec<Q>, team: &Team) {
        let (k, n) = (self.k, self.n);
        assert!(x.len() >= t * k && out.len() >= t * n);
        #[cfg(feature = "calibrate")]
        see(x, t, k, self.w.from);
        // The file pads the inputs to whole groups of four.
        let stride = k.next_multiple_of(4);
        let q = room(q, t * stride);
        let (step, zero) = quantize(&x[..t * k], k, stride, q, team);
        let step = F::splat(step);
        let panels = n.div_ceil(NR);
        let groups = stride / GROUP;
        // Blocks of rows whose inputs stay in the cache while every panel passes over them.
        // Threads take a block each, or a part of the panels if the blocks are few.
        let blocks = t.div_ceil(48);
        let parts = if team.threads > 1 && blocks < 4 && t * k * n > SMALL { panels.min(4) } else { 1 };
        let out = Shared::new(out);
        let q = &*q;
        team.run(blocks * parts, &|task, _| {
            let (from, part) = (task / parts * 48, task % parts);
            let to = (from + 48).min(t);
            for p in panels * part / parts..panels * (part + 1) / parts {
                let cols = NR.min(n - p * NR);
                let mut r = from;
                while r < to {
                    let rows = rows(to - r);
                    let mut acc = [I::splat(0); 12];
                    // SAFETY: `room` and the assertion above give each pointer its rows, and `new` its panel.
                    unsafe {
                        let a = q.as_ptr().add(r * stride);
                        let w = self.w.at().add((p * NR / PANEL * groups * PANEL + p * NR % PANEL) * GROUP);
                        kernel(rows, a, stride, w, groups, &mut acc);
                        let bias = self.bias.as_ptr().add(p * NR);
                        let (b0, b1) = (ld(bias), ld(bias.add(W)));
                        let sums = self.sums.as_ptr().add(p * NR).cast::<I>();
                        let (z0, z1) = offsets(sums, zero);
                        let scale = self.scale.as_ptr().add(p * NR);
                        let (s0, s1) = (ld(scale) * step, ld(scale.add(W)) * step);
                        for i in 0..rows {
                            let lo = to_float(acc[2 * i] - z0).fuse(s0, b0);
                            let hi = to_float(acc[2 * i + 1] - z1).fuse(s1, b1);
                            let o = out.at((r + i) * n + p * NR);
                            if cols == NR {
                                st(o, lo);
                                st(o.add(W), hi);
                            } else {
                                let mut tail = [0f32; NR];
                                st(tail.as_mut_ptr(), lo);
                                st(tail.as_mut_ptr().add(W), hi);
                                for c in 0..cols {
                                    *o.add(c) = tail[c];
                                }
                            }
                        }
                    }
                    r += rows;
                }
            }
        });
    }
}

/// The multiplications that are too few to share.
const SMALL: usize = 200_000;

/// The least and the most of these numbers and 0. Four sums at a time, so that none waits for the last.
fn range(x: &[f32]) -> (f32, f32) {
    let zero = F::splat(0.0);
    let (mut a, mut b, mut c, mut d) = ((zero, zero), (zero, zero), (zero, zero), (zero, zero));
    let more = |all: (F, F), v: F| (smaller(v, all.0), larger(v, all.1));
    let parts = x.chunks_exact(4 * W);
    let rest = parts.remainder();
    for p in parts {
        // SAFETY: a part has 4 W numbers.
        unsafe {
            let p = p.as_ptr();
            a = more(a, ld(p));
            b = more(b, ld(p.add(W)));
            c = more(c, ld(p.add(2 * W)));
            d = more(d, ld(p.add(3 * W)));
        }
    }
    let lo = smaller(smaller(a.0, b.0), smaller(c.0, d.0)).to_array();
    let hi = larger(larger(a.1, b.1), larger(c.1, d.1)).to_array();
    let least = lo.iter().chain(rest).fold(0f32, |all, v| all.min(*v));
    let most = hi.iter().chain(rest).fold(0f32, |all, v| all.max(*v));
    (least, most)
}

#[inline(always)]
fn nearest(x: f32) -> f32 {
    (x + MAGIC) - MAGIC
}

/// Writes x / step as whole numbers, for `x` in rows of `k`, and gives the step and the zero point, which
/// are those that ONNX's DynamicQuantizeLinear picks.
fn quantize(x: &[f32], k: usize, stride: usize, q: &mut [Q], team: &Team) -> (f32, i32) {
    let rows = x.len() / k;
    let parts = if team.threads > 1 && x.len() > SMALL / 16 { rows.min(8) } else { 1 };
    let mut ends = [(0f32, 0f32); 8];
    let own = Shared::new(&mut ends);
    // SAFETY: each task has its own rows, here and below.
    team.run(parts, &|i, _| unsafe { own.part(i, 1) }[0] = range(&x[rows * i / parts * k..rows * (i + 1) / parts * k]));
    let (l, h) = ends.iter().fold((0f32, 0f32), |all, one| (all.0.min(one.0), all.1.max(one.1)));
    let step = if h == l { 1.0 } else { (h - l) / 255.0 };
    let zero = nearest(-l / step).clamp(0.0, 255.0);
    let q = Shared::new(q);
    team.run(parts, &|i, _| {
        let (from, to) = (rows * i / parts, rows * (i + 1) / parts);
        round(&x[from * k..to * k], k, stride, unsafe { q.part(from * stride, (to - from) * stride) }, step, zero);
    });
    (step, zero as i32)
}

fn round(x: &[f32], k: usize, stride: usize, q: &mut [Q], step: f32, zero: f32) {
    type H = Simd<i16, NR>;
    let (per, magic) = (1.0 / step, F::splat(MAGIC));
    let many = F::splat(per);
    let (lo, hi) = (H::splat(-zero as i16), H::splat((255.0 - zero) as i16));
    let more = offset(zero as i32) as i16;
    let whole = k / NR * NR;
    for (from, to) in x.chunks_exact(k).zip(q.chunks_exact_mut(stride)) {
        let mut i = 0;
        while i < whole {
            // SAFETY: i + NR <= k <= stride
            unsafe {
                // The low half of the bits is the number, as no quotient is above 255 by much.
                let a = bits(ld(from.as_ptr().add(i)).fuse(many, magic));
                let b = bits(ld(from.as_ptr().add(i + W)).fuse(many, magic));
                let v = low_halves(a, b).simd_max(lo).simd_min(hi) + H::splat(more);
                to.as_mut_ptr().add(i).cast::<Simd<Q, NR>>().write_unaligned(v.cast::<Q>());
            }
            i += NR;
        }
        while i < stride {
            // What pads a row is multiplied by weights that are 0.
            to[i] = if i < k { (nearest(from[i] * per).clamp(-zero, 255.0 - zero) as i32 + more as i32) as Q } else { 0 };
            i += 1;
        }
    }
}

#[inline(always)]
fn low_halves(a: I, b: I) -> Simd<i16, NR> {
    // SAFETY: two vectors of W lanes lie like one of 2 W.
    unsafe { core::mem::transmute::<[I; 2], Simd<i32, NR>>([a, b]) }.cast::<i16>()
}

#[inline(always)]
#[cfg(feature = "rattle")]
fn to_float(v: I) -> F {
    // Rattle's own cast goes a lane at a time. Both halves are exact, so the sum rounds once.
    let low = (v & I::splat(0xFFFF)) | I::splat(0x4B00_0000);
    let high = (v >> I::splat(16)) + I::splat(0x4B40_0000);
    let low = float(low) - F::splat(8388608.0);
    let high = float(high) - F::splat(MAGIC);
    high.fuse(F::splat(65536.0), low)
}

#[inline(always)]
#[cfg(not(feature = "rattle"))]
fn to_float(v: I) -> F {
    v.cast::<f32>()
}

#[cfg(not(any(all(target_arch = "aarch64", target_feature = "dotprod"), target_feature = "avxvnni", target_feature = "relaxed-simd")))]
mod int8 {
    //! Pairs of 16-bit numbers. The inputs have no zero point left in them.
    use super::*;

    pub type Q = i16;
    /// How many inputs one 32-bit lane of the kernel takes.
    pub const GROUP: usize = 2;

    /// How many of the `rest` rows to take next. Six would leave no register for the weights.
    pub fn rows(rest: usize) -> usize {
        if rest >= 4 { 4 } else { 1 }
    }

    pub unsafe fn kernel(rows: usize, a: *const Q, stride: usize, w: *const i8, pairs: usize, out: &mut [I; 12]) {
        unsafe { if rows == 4 { four(a, stride, w, pairs, out) } else { one(a, w, pairs, out) } }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn fits() -> bool {
        true
    }

    pub type H = Simd<i16, NR>;

    #[inline(always)]
    pub fn offset(_zero: i32) -> i32 {
        0
    }

    #[inline(always)]
    pub unsafe fn offsets(_sums: *const I, _zero: i32) -> (I, I) {
        (I::splat(0), I::splat(0))
    }

    /// The sums of the products of neighbors.
    #[inline(always)]
    #[cfg(target_arch = "wasm32")]
    fn madd(a: H, b: H) -> I {
        core::arch::wasm32::i32x4_dot_i16x8(a.into(), b.into()).into()
    }

    #[inline(always)]
    #[cfg(all(target_arch = "x86_64", not(feature = "rattle")))]
    fn madd(a: H, b: H) -> I {
        // SAFETY: every build for x86-64 has AVX2.
        unsafe { core::arch::x86_64::_mm256_madd_epi16(a.into(), b.into()).into() }
    }

    #[inline(always)]
    #[cfg(any(feature = "rattle", not(any(target_arch = "wasm32", target_arch = "x86_64"))))]
    fn madd(a: H, b: H) -> I {
        let m = a.cast::<i32>() * b.cast::<i32>();
        let (even, odd) = m.deinterleave(m);
        even.resize::<W>(0) + odd.resize::<W>(0)
    }

    #[inline(always)]
    unsafe fn weights(w: *const i8) -> H {
        unsafe { w.cast::<Simd<i8, NR>>().read_unaligned() }.cast::<i16>()
    }

    #[inline(always)]
    unsafe fn pair(a: *const i16) -> H {
        unsafe { core::mem::transmute::<I, H>(I::splat(a.cast::<i32>().read_unaligned())) }
    }

    /// Four rows by a panel.
    #[inline(never)]
    unsafe fn four(a: *const i16, stride: usize, w: *const i8, pairs: usize, out: &mut [I; 12]) {
        let z = I::splat(0);
        let (mut a0, mut a1, mut b0, mut b1) = (z, z, z, z);
        let (mut c0, mut c1, mut d0, mut d1) = (z, z, z, z);
        let (mut w, mut p) = (w, a);
        // Out of the loop, where Rattle would check them for overflow each time.
        let (two, three) = (2 * stride, 3 * stride);
        for _ in 0..pairs {
            unsafe {
                let (l, h) = (weights(w), weights(w.add(NR)));
                let v = pair(p);
                a0 += madd(v, l);
                a1 += madd(v, h);
                let v = pair(p.add(stride));
                b0 += madd(v, l);
                b1 += madd(v, h);
                let v = pair(p.add(two));
                c0 += madd(v, l);
                c1 += madd(v, h);
                let v = pair(p.add(three));
                d0 += madd(v, l);
                d1 += madd(v, h);
                w = w.add(2 * PANEL);
                p = p.add(2);
            }
        }
        *out = [a0, a1, b0, b1, c0, c1, d0, d1, z, z, z, z];
    }

    /// One row by a panel.
    #[inline(never)]
    unsafe fn one(a: *const i16, w: *const i8, pairs: usize, out: &mut [I; 12]) {
        let (mut a0, mut a1) = (I::splat(0), I::splat(0));
        for g in 0..pairs {
            unsafe {
                let v = pair(a.add(2 * g));
                a0 += madd(v, weights(w.add(2 * PANEL * g)));
                a1 += madd(v, weights(w.add(2 * PANEL * g + NR)));
            }
        }
        out[0] = a0;
        out[1] = a1;
    }
}

#[cfg(any(all(target_arch = "aarch64", target_feature = "dotprod"), target_feature = "avxvnni", target_feature = "relaxed-simd"))]
mod int8 {
    //! Groups of four bytes, for SDOT (signed inputs) and VPDPBUSD (unsigned inputs). WebAssembly's
    //! relaxed product is one of the two, and `signed` finds out which.
    use super::*;

    #[cfg(target_arch = "aarch64")]
    pub type Q = i8;
    #[cfg(not(target_arch = "aarch64"))]
    pub type Q = u8;

    /// Whether the product takes inputs of -128..128, and not 0..256.
    #[inline(always)]
    #[cfg(not(target_arch = "wasm32"))]
    fn signed() -> bool {
        cfg!(target_arch = "aarch64")
    }

    #[cfg(target_arch = "wasm32")]
    fn probe(input: u8) -> i32 {
        unsafe { dot(I::splat(0), [core::hint::black_box(input); 4].as_ptr(), [core::hint::black_box(-128i8); 16].as_ptr())[0] }
    }

    #[inline(always)]
    #[cfg(target_arch = "wasm32")]
    fn signed() -> bool {
        probe(255) == 4 * 128
    }

    /// Whether the product is exact for all inputs. Where it isn't, the other .wasm file has to do.
    #[cfg(target_arch = "wasm32")]
    pub fn fits() -> bool {
        signed() || probe(255) == -4 * 128 * 255
    }

    /// What an input has more than x / step.
    #[inline(always)]
    pub fn offset(zero: i32) -> i32 {
        if signed() { zero - 128 } else { zero }
    }

    #[inline(always)]
    pub unsafe fn offsets(sums: *const I, zero: i32) -> (I, I) {
        let z = I::splat(offset(zero));
        unsafe { (sums.read_unaligned() * z, sums.add(1).read_unaligned() * z) }
    }

    /// Adds the sums of four products to each lane. `a` is one group of inputs for all of them.
    #[inline(always)]
    #[cfg(target_arch = "x86_64")]
    unsafe fn dot(acc: I, a: *const u8, w: *const i8) -> I {
        use core::arch::x86_64::*;
        unsafe {
            let a = _mm256_set1_epi32(a.cast::<i32>().read_unaligned());
            _mm256_dpbusd_avx_epi32(acc.into(), a, _mm256_loadu_si256(w.cast())).into()
        }
    }

    #[inline(always)]
    #[cfg(target_arch = "wasm32")]
    unsafe fn dot(acc: I, a: *const u8, w: *const i8) -> I {
        use core::arch::wasm32::*;
        unsafe { i32x4_relaxed_dot_i8x16_i7x16_add(v128_load(w.cast()), v128_load32_splat(a.cast()), acc.into()).into() }
    }

    /// `R` rows by a panel. SDOT takes one of four groups that a register holds, which spares the
    /// copies of each group to a whole register.
    #[inline(never)]
    #[cfg(target_arch = "aarch64")]
    unsafe fn many<const R: usize>(a: *const Q, stride: usize, w: *const i8, groups: usize, out: &mut [I; 12]) {
        use core::arch::aarch64::*;
        unsafe {
            let mut acc = [[vdupq_n_s32(0); 4]; R];
            let mut from = [vdupq_n_s8(0); R];
            macro_rules! step {
                ($g:expr, $lane:literal) => {
                    let w = w.add(4 * PANEL * $g);
                    let w = [vld1q_s8(w), vld1q_s8(w.add(16)), vld1q_s8(w.add(32)), vld1q_s8(w.add(48))];
                    for r in 0..R {
                        for c in 0..4 {
                            acc[r][c] = vdotq_laneq_s32::<$lane>(acc[r][c], w[c], from[r]);
                        }
                    }
                };
            }
            let whole = groups / 4 * 4;
            let mut g = 0;
            while g < whole {
                for r in 0..R {
                    from[r] = vld1q_s8(a.add(r * stride + 4 * g));
                }
                step!(g, 0);
                step!(g + 1, 1);
                step!(g + 2, 2);
                step!(g + 3, 3);
                g += 4;
            }
            while g < groups {
                for r in 0..R {
                    from[r] = vreinterpretq_s8_s32(vld1q_dup_s32(a.add(r * stride + 4 * g).cast()));
                }
                step!(g, 0);
                g += 1;
            }
            for r in 0..R {
                out[2 * r] = core::mem::transmute([acc[r][0], acc[r][1]]);
                out[2 * r + 1] = core::mem::transmute([acc[r][2], acc[r][3]]);
            }
        }
    }

    /// `R` rows by a panel.
    #[inline(never)]
    #[cfg(not(target_arch = "aarch64"))]
    unsafe fn many<const R: usize>(a: *const Q, stride: usize, w: *const i8, groups: usize, out: &mut [I; 12]) {
        let mut acc = [[I::splat(0); 2]; R];
        for g in 0..groups {
            unsafe {
                let w = w.add(4 * PANEL * g);
                for (r, acc) in acc.iter_mut().enumerate() {
                    let a = a.add(r * stride + 4 * g);
                    acc[0] = dot(acc[0], a, w);
                    acc[1] = dot(acc[1], a, w.add(4 * W));
                }
            }
        }
        for (r, acc) in acc.iter().enumerate() {
            out[2 * r] = acc[0];
            out[2 * r + 1] = acc[1];
        }
    }

    /// How many inputs one 32-bit lane of the kernel takes.
    pub const GROUP: usize = 4;

    /// How many of the `rest` rows to take next: as many as leave registers for the weights and inputs, but
    /// eight and nine go better as fours. In V8, 6 would take a third of the speed of 4.
    pub fn rows(rest: usize) -> usize {
        if cfg!(target_arch = "x86_64") && rest >= 6 && rest != 8 && rest != 9 { 6 } else if rest >= 4 { 4 } else { 1 }
    }

    pub unsafe fn kernel(rows: usize, a: *const Q, stride: usize, w: *const i8, groups: usize, out: &mut [I; 12]) {
        unsafe {
            match rows {
                6 => many::<6>(a, stride, w, groups, out),
                4 => many::<4>(a, stride, w, groups, out),
                _ => many::<1>(a, stride, w, groups, out),
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub use int8::fits;
pub use int8::{GROUP, Q};
use int8::{kernel, offset, offsets, rows};
