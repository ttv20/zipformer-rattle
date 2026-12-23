//! The hot loops in floats: matrix products and the activation functions. linear.rs has those in INT8.
//!
//! One source for every target. A vector has `W` lanes, and a panel has `NR` = 2 W columns.
//! Rattle compiles the portable code. rustc's builds replace the matrix kernel, a minimum and a maximum on
//! ARM, and the fused multiply-add of relaxed WebAssembly, by the instructions.

use crate::team::{Shared, Team};
use std::simd::prelude::*;

#[cfg(not(target_arch = "wasm32"))]
pub const W: usize = 8;
#[cfg(target_arch = "wasm32")]
pub const W: usize = 4;
pub const NR: usize = 2 * W;

pub type F = Simd<f32, W>;
pub type I = Simd<i32, W>;

pub trait Fuse {
    /// self * a + b, in one instruction where there is one.
    fn fuse(self, a: Self, b: Self) -> Self;
}

impl Fuse for F {
    #[inline(always)]
    #[cfg(not(target_arch = "wasm32"))]
    fn fuse(self, a: F, b: F) -> F {
        std::simd::StdFloat::mul_add(self, a, b)
    }

    #[inline(always)]
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    fn fuse(self, a: F, b: F) -> F {
        core::arch::wasm32::f32x4_relaxed_madd(self.into(), a.into(), b.into()).into()
    }

    #[inline(always)]
    #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
    fn fuse(self, a: F, b: F) -> F {
        self * a + b
    }
}

#[inline(always)]
pub unsafe fn ld(p: *const f32) -> F {
    unsafe { p.cast::<F>().read_unaligned() }
}

#[inline(always)]
pub unsafe fn st(p: *mut f32, v: F) {
    unsafe { p.cast::<F>().write_unaligned(v) }
}

#[inline(always)]
pub fn bits(v: F) -> I {
    // SAFETY: both are `W` lanes of 32 bits, and any bits are a number.
    unsafe { core::mem::transmute::<F, I>(v) }
}

#[inline(always)]
pub fn float(v: I) -> F {
    // SAFETY: as in `bits`.
    unsafe { core::mem::transmute::<I, F>(v) }
}

/// Makes room for `n` numbers. What they hold is arbitrary.
pub fn room<T: Copy + Default>(v: &mut Vec<T>, n: usize) -> &mut [T] {
    if v.len() < n {
        v.resize(n, T::default());
    }
    &mut v[..n]
}

// ---------------------------------------------------------------------------------------------
/// 1.5 * 2^23. Adding it to a small float leaves the nearest whole number in the low bits, ties to even.
pub const MAGIC: f32 = 12582912.0;


// ---------------------------------------------------------------------------------------------
// Floats

/// Packs a [k, n] matrix, whose row i starts at `i * step`, into panels of `NR` columns.
pub fn pack_rows(b: &[f32], step: usize, k: usize, n: usize, out: &mut Vec<f32>) {
    let out = room(out, n.div_ceil(NR) * k * NR);
    for (p, panel) in out.chunks_exact_mut(k * NR).enumerate() {
        let cols = NR.min(n - p * NR);
        for (i, to) in panel.chunks_exact_mut(NR).enumerate() {
            to[..cols].copy_from_slice(&b[i * step + p * NR..][..cols]);
            to[cols..].fill(0.0);
        }
    }
}

/// The same for a matrix whose column j starts at `j * step`.
pub fn pack_columns(b: &[f32], step: usize, k: usize, n: usize, out: &mut [f32]) {
    for (p, panel) in out.chunks_exact_mut(k * NR).enumerate() {
        let cols = NR.min(n - p * NR);
        if cols < NR {
            panel.fill(0.0);
        }
        for c in 0..cols {
            let from = &b[(p * NR + c) * step..][..k];
            for (to, v) in panel.chunks_exact_mut(NR).zip(from) {
                to[c] = *v;
            }
        }
    }
}

/// `out` = `a` * `b`, for `m` rows of `a` that are `lda` apart, and `b` from `pack_rows` or `pack_columns`. Rows of `out` are `ldo` apart.
///
/// # Safety
/// `out` has room for `m` rows of `n`, that nobody else uses.
pub unsafe fn gemm(a: &[f32], lda: usize, m: usize, b: &[f32], k: usize, n: usize, out: *mut f32, ldo: usize) {
    if m == 0 || n == 0 {
        return;
    }
    let panels = n.div_ceil(NR);
    assert!(a.len() >= (m - 1) * lda + k && b.len() >= panels * k * NR);
    let mut from = 0;
    while from < m {
        let to = (from + 8 * MR).min(m);
        for p in 0..panels {
            let cols = NR.min(n - p * NR);
            let mut r = from;
            while r < to {
                let rows = if to - r >= MR { MR } else { 1 };
                // SAFETY: the assertion above covers every row and panel.
                unsafe {
                    let a = a.as_ptr().add(r * lda);
                    let b = b.as_ptr().add(p * k * NR);
                    let o = out.add(r * ldo + p * NR);
                    if cols == NR {
                        if rows == MR { many(a, lda, b, k, o, ldo) } else { single(a, b, k, o) }
                    } else {
                        let mut tail = [0f32; MR * NR];
                        if rows == MR { many(a, lda, b, k, tail.as_mut_ptr(), NR) } else { single(a, b, k, tail.as_mut_ptr()) }
                        for i in 0..rows {
                            for c in 0..cols {
                                *o.add(i * ldo + c) = tail[i * NR + c];
                            }
                        }
                    }
                }
                r += rows;
            }
        }
        from = to;
    }
}

/// Rows of the float kernel: as many as leave registers for a panel's row and one input.
#[cfg(target_arch = "x86_64")]
const MR: usize = 6;
#[cfg(not(target_arch = "x86_64"))]
const MR: usize = 4;

macro_rules! rows {
    ($a:ident $lda:ident $b:ident $k:ident $o:ident $ldo:ident: $($r:literal $l:ident $h:ident),*) => {
        $(let (mut $l, mut $h) = (F::splat(0.0), F::splat(0.0));)*
        let (mut p, mut q) = ($a, $b);
        for _ in 0..$k {
            let (l, h) = (ld(q), ld(q.add(W)));
            $(
                let v = F::splat(*p.add($lda.wrapping_mul($r)));
                $l = v.fuse(l, $l);
                $h = v.fuse(h, $h);
            )*
            p = p.add(1);
            q = q.add(NR);
        }
        $(
            st($o.add($r * $ldo), $l);
            st($o.add($r * $ldo + W), $h);
        )*
    };
}

#[inline(never)]
#[cfg(target_arch = "x86_64")]
unsafe fn many(a: *const f32, lda: usize, b: *const f32, k: usize, o: *mut f32, ldo: usize) {
    unsafe { rows!(a lda b k o ldo: 0 a0 a1, 1 b0 b1, 2 c0 c1, 3 d0 d1, 4 e0 e1, 5 f0 f1); }
}

#[inline(never)]
#[cfg(target_arch = "wasm32")]
unsafe fn many(a: *const f32, lda: usize, b: *const f32, k: usize, o: *mut f32, ldo: usize) {
    unsafe { rows!(a lda b k o ldo: 0 a0 a1, 1 b0 b1, 2 c0 c1, 3 d0 d1); }
}

/// FMLA by one of four inputs that a register holds, as in the INT8 kernel.
#[inline(never)]
#[cfg(target_arch = "aarch64")]
unsafe fn many(a: *const f32, lda: usize, b: *const f32, k: usize, o: *mut f32, ldo: usize) {
    use core::arch::aarch64::*;
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); 4]; MR];
        let mut from = [vdupq_n_f32(0.0); MR];
        macro_rules! step {
            ($i:expr, $lane:literal) => {
                let b = b.add($i * NR);
                let b = [vld1q_f32(b), vld1q_f32(b.add(4)), vld1q_f32(b.add(8)), vld1q_f32(b.add(12))];
                for r in 0..MR {
                    for c in 0..4 {
                        acc[r][c] = vfmaq_laneq_f32::<$lane>(acc[r][c], b[c], from[r]);
                    }
                }
            };
        }
        let whole = k / 4 * 4;
        let mut i = 0;
        while i < whole {
            for r in 0..MR {
                from[r] = vld1q_f32(a.add(r * lda + i));
            }
            step!(i, 0);
            step!(i + 1, 1);
            step!(i + 2, 2);
            step!(i + 3, 3);
            i += 4;
        }
        while i < k {
            for r in 0..MR {
                from[r] = vld1q_dup_f32(a.add(r * lda + i));
            }
            step!(i, 0);
            i += 1;
        }
        for r in 0..MR {
            for c in 0..4 {
                vst1q_f32(o.add(r * ldo + 4 * c), acc[r][c]);
            }
        }
    }
}

#[inline(never)]
unsafe fn single(a: *const f32, b: *const f32, k: usize, o: *mut f32) {
    let zero = 0usize;
    unsafe { rows!(a zero b k o zero: 0 a0 a1); }
}

/// 8 `W` channels of a depthwise convolution at one place: the bias, plus the sum of `rows` * `cols`
/// inputs times weights. Inputs lie `dim` apart in a row and rows lie `line` apart, and weights lie `dim`
/// apart. As many sums as this keep the multipliers busy while each waits for its last step.
///
/// # Safety
/// All of these have to be there, for 8 `W` channels each.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn taps(bias: *const f32, x: *const f32, line: usize, rows: usize, cols: usize, w: *const f32, dim: usize, o: *mut f32) {
    macro_rules! sums {
        ($($i:literal $v:ident),*) => {
            $(let mut $v = ld(bias.add($i * W));)*
            let (mut row, mut q) = (x, w);
            for _ in 0..rows {
                let mut p = row;
                for _ in 0..cols {
                    $($v = ld(p.add($i * W)).fuse(ld(q.add($i * W)), $v);)*
                    // The last ones may leave the slice, so they wrap and aren't used.
                    p = p.wrapping_add(dim);
                    q = q.wrapping_add(dim);
                }
                row = row.wrapping_add(line);
            }
            $(st(o.add($i * W), $v);)*
        };
    }
    unsafe { sums!(0 a, 1 b, 2 c, 3 d, 4 e, 5 f, 6 g, 7 h); }
}

/// One frame of the first convolution: 3 by 3 inputs of one channel to 8. `x` has three lines, and `w`
/// is from `pack`.
#[inline(never)]
pub fn first(x: &[f32], w: &[f32], bias: &[f32], stride: usize, out: &mut [f32]) {
    let (line, cols) = (x.len() / 3, out.len() / 8);
    assert!(cols > 0 && line >= (cols - 1) * stride + 3 && w.len() >= 8 * NR + 8 && bias.len() >= 8);
    for c in 0..cols {
        for v in (0..8).step_by(W) {
            // SAFETY: the assertion covers three inputs of each line, nine rows of weights and 8 numbers of `out`.
            unsafe {
                let mut p = x.as_ptr().add(c * stride);
                let mut q = w.as_ptr().add(v);
                let mut all = ld(bias.as_ptr().add(v));
                for _ in 0..3 {
                    for j in 0..3 {
                        all = F::splat(*p.add(j)).fuse(ld(q), all);
                        q = q.wrapping_add(NR);
                    }
                    p = p.wrapping_add(line);
                }
                st(out.as_mut_ptr().add(c * 8 + v), all);
            }
        }
    }
}

/// Applies `f` to every number, and may read and write past the last one within a copy.
#[inline(always)]
pub fn each(x: &mut [f32], f: impl Fn(F) -> F) {
    let whole = x.len() / W * W;
    let mut i = 0;
    while i < whole {
        // SAFETY: i + W <= x.len()
        unsafe {
            let p = x.as_mut_ptr().add(i);
            st(p, f(ld(p)));
        }
        i += W;
    }
    if whole < x.len() {
        let mut tail = [0f32; W];
        let rest = x.len() - whole;
        tail[..rest].copy_from_slice(&x[whole..]);
        let v = f(F::from_array(tail)).to_array();
        x[whole..].copy_from_slice(&v[..rest]);
    }
}

/// Applies `f` to pairs from `x` and `y`, into `x`. Both have the same length, a multiple of `W`,
/// or the last few go one at a time through a copy.
#[inline(always)]
pub fn zip(x: &mut [f32], y: &[f32], f: impl Fn(F, F) -> F) {
    assert!(x.len() == y.len());
    let whole = x.len() / W * W;
    let mut i = 0;
    while i < whole {
        // SAFETY: i + W <= the length of both
        unsafe {
            let p = x.as_mut_ptr().add(i);
            st(p, f(ld(p), ld(y.as_ptr().add(i))));
        }
        i += W;
    }
    if whole < x.len() {
        let (mut a, mut b) = ([0f32; W], [0f32; W]);
        let rest = x.len() - whole;
        a[..rest].copy_from_slice(&x[whole..]);
        b[..rest].copy_from_slice(&y[whole..]);
        let v = f(F::from_array(a), F::from_array(b)).to_array();
        x[whole..].copy_from_slice(&v[..rest]);
    }
}

/// The larger of two, in one instruction.
#[inline(always)]
pub fn larger(a: F, b: F) -> F {
    #[cfg(target_arch = "aarch64")]
    return a.simd_max(b);
    #[cfg(not(target_arch = "aarch64"))]
    a.simd_gt(b).select(a, b)
}

#[inline(always)]
pub fn smaller(a: F, b: F) -> F {
    #[cfg(target_arch = "aarch64")]
    return a.simd_min(b);
    #[cfg(not(target_arch = "aarch64"))]
    a.simd_lt(b).select(a, b)
}

/// e^x to 8e-5 of itself, for x in -87..88. The INT8 layers around round off far more.
#[inline(always)]
fn exp_within(x: F) -> F {
    let magic = F::splat(MAGIC);
    let whole = x.fuse(F::splat(core::f32::consts::LOG2_E), magic);
    let r = (whole - magic).fuse(F::splat(-core::f32::consts::LN_2), x);
    let p = F::splat(0.165_668_224);
    let p = p.fuse(r, F::splat(0.504_964_249));
    let p = p.fuse(r, F::splat(1.000_164_25));
    let p = p.fuse(r, F::splat(0.999_928_045));
    // Times 2^n: the low bits of `whole` hold n, and adding it to the exponent multiplies.
    float(bits(p) + (bits(whole) << I::splat(23)))
}

/// e^x, or almost 0 below -87.
#[inline(always)]
pub fn exp(x: F) -> F {
    let high = F::splat(88.0);
    let x = x.simd_lt(high).select(x, high);
    exp_within(larger(x, F::splat(-87.0)))
}

/// log(1 + e^x), to 1.2e-4
#[inline(always)]
fn softplus(x: F) -> F {
    // What it has more than max(x, 0) falls like e^-|x|. The 8th root of that is almost straight.
    let far = smaller(float(bits(x) & I::splat(i32::MAX)), F::splat(12.0));
    let p = F::splat(-0.000_122_835_72);
    let p = p.fuse(far, F::splat(0.001_865_708_2));
    let p = p.fuse(far, F::splat(-0.005_765_577_4));
    let p = p.fuse(far, F::splat(-0.086_263_752));
    let p = p.fuse(far, F::splat(0.955_240_44));
    let p = p * p;
    let p = p * p;
    p.fuse(p, larger(x, F::splat(0.0)))
}

/// Applies `f` to parts of `x`.
pub fn share(x: &mut [f32], team: &Team, f: fn(&mut [f32])) {
    let (n, x) = (x.len(), Shared::new(x));
    // SAFETY: each task has its own part.
    team.run(n.div_ceil(PART), &|i, _| f(unsafe { x.part(i * PART, PART.min(n - i * PART)) }));
}

const PART: usize = 8192;

#[inline(never)]
pub fn swoosh_l(x: &mut [f32]) {
    each(x, |v| v.fuse(F::splat(-0.08), softplus(v - F::splat(4.0)) - F::splat(0.035)));
}

#[inline(never)]
pub fn swoosh_r(x: &mut [f32]) {
    each(x, |v| v.fuse(F::splat(-0.08), softplus(v - F::splat(1.0)) - F::splat(0.313_261_7)));
}

#[inline(always)]
pub fn sigmoid(x: F) -> F {
    F::splat(1.0) / (F::splat(1.0) + exp(F::splat(0.0) - x))
}

#[inline(always)]
pub fn tanh(x: F) -> F {
    F::splat(1.0) - F::splat(2.0) / (F::splat(1.0) + exp(x + x))
}

/// Turns scores into weights that sum to 1.
#[inline(never)]
pub fn softmax(x: &mut [f32]) {
    let top = F::splat(max(x));
    let mut all = F::splat(0.0);
    let whole = x.len() / W * W;
    let mut i = 0;
    while i < whole {
        // SAFETY: i + W <= x.len()
        unsafe {
            let p = x.as_mut_ptr().add(i);
            // The scores are at most `top`, so only the low end needs care.
            let v = exp_within(larger(ld(p) - top, F::splat(-87.0)));
            st(p, v);
            all += v;
        }
        i += W;
    }
    each(&mut x[whole..], |v| exp(v - top));
    let scale = F::splat(1.0 / (sum(&all.to_array()) + sum(&x[whole..])));
    each(x, |v| v * scale);
}

pub fn max(x: &[f32]) -> f32 {
    let least = F::splat(f32::MIN);
    let (mut a, mut b) = (least, least);
    let parts = x.chunks_exact(2 * W);
    let rest = parts.remainder();
    for p in parts {
        a = larger(F::from_slice(&p[..W]), a);
        b = larger(F::from_slice(&p[W..]), b);
    }
    larger(a, b).to_array().iter().chain(rest).fold(f32::MIN, |all, v| all.max(*v))
}

/// The sum of e^(x - top).
#[inline(never)]
pub fn sum_exp(x: &[f32], top: f32) -> f32 {
    let mut all = F::splat(0.0);
    let parts = x.chunks_exact(W);
    let mut last = [f32::NEG_INFINITY; W];
    last[..parts.remainder().len()].copy_from_slice(parts.remainder());
    for c in parts {
        all += exp(F::from_slice(c) - F::splat(top));
    }
    all += exp(F::from_array(last) - F::splat(top));
    all.to_array().iter().sum()
}

pub fn sum(x: &[f32]) -> f32 {
    let mut all = F::splat(0.0);
    let parts = x.chunks_exact(W);
    let mut rest = 0.0;
    for v in parts.remainder() {
        rest += *v;
    }
    for c in parts {
        all += F::from_slice(c);
    }
    for v in all.to_array() {
        rest += v;
    }
    rest
}
