//! The hot loops in floats: matrix products and the activation functions. linear.rs has those in INT8.
//!
//! One source for every target. A vector has `W` lanes, and a panel has `NR` = 2 W columns.
//! Rattle compiles the portable code. rustc's builds replace the matrix kernel, a minimum and a maximum on
//! ARM, and the fused multiply-add of relaxed WebAssembly, by the instructions.

use crate::team::{Shared, Team};
use std::ops::{Add, Div, Mul, Sub};
use std::simd::prelude::*;

#[cfg(not(target_arch = "wasm32"))]
pub const W: usize = 8;
#[cfg(target_arch = "wasm32")]
pub const W: usize = 4;
pub const NR: usize = 2 * W;

pub type F = Simd<f32, W>;
pub type I = Simd<i32, W>;

/// What the encoder computes in. Processors that have the arithmetic of 16 bits do twice as many at once, and
/// what they round off is less than what the INT8 layers do.
#[cfg(target_feature = "fp16")]
pub type Real = f16;
#[cfg(not(target_feature = "fp16"))]
pub type Real = f32;
pub type V = Simd<Real, W>;

/// `f32`, or the encoder's `Real`.
pub trait Number: Copy + Default + Send + Sync {
    type Lanes: Lanes;
    fn of(v: f32) -> Self;
    fn wide(self) -> f32;
}

/// `W` numbers of a kind.
pub trait Lanes: Copy + Fuse + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> {
    /// Where e^x is still an ordinary number.
    const LOW: f32;
    const HIGH: f32;
    /// Copies of one number.
    fn all(v: f32) -> Self;
    fn narrow(v: F) -> Self;
    fn wide(self) -> F;
    fn larger(self, b: Self) -> Self;
    fn smaller(self, b: Self) -> Self;
    fn magnitude(self) -> Self;
    /// The nearest whole number n to x / ln 2, with x - n ln 2.
    fn halvings(self) -> (Self, Self);
    /// Times 2^n, for an n from `halvings`.
    fn doubled(self, n: Self) -> Self;
    /// The whole numbers nearest to the products of `a` and `b` with `per`, which 16 bits hold.
    fn nearest(a: Self, b: Self, per: f32) -> Simd<i16, NR>;
}

impl Number for f32 {
    type Lanes = F;

    #[inline(always)]
    fn of(v: f32) -> f32 {
        v
    }

    #[inline(always)]
    fn wide(self) -> f32 {
        self
    }
}

impl Lanes for F {
    const LOW: f32 = -87.0;
    const HIGH: f32 = 88.0;

    #[inline(always)]
    fn all(v: f32) -> F {
        F::splat(v)
    }

    #[inline(always)]
    fn narrow(v: F) -> F {
        v
    }

    #[inline(always)]
    fn wide(self) -> F {
        self
    }

    #[inline(always)]
    fn larger(self, b: F) -> F {
        #[cfg(target_arch = "aarch64")]
        return arm(self, b, |a, b| unsafe { core::arch::aarch64::vmaxq_f32(a, b) });
        #[cfg(not(target_arch = "aarch64"))]
        self.simd_gt(b).select(self, b)
    }

    #[inline(always)]
    fn smaller(self, b: F) -> F {
        #[cfg(target_arch = "aarch64")]
        return arm(self, b, |a, b| unsafe { core::arch::aarch64::vminq_f32(a, b) });
        #[cfg(not(target_arch = "aarch64"))]
        self.simd_lt(b).select(self, b)
    }

    #[inline(always)]
    fn magnitude(self) -> F {
        float(bits(self) & I::splat(i32::MAX))
    }

    /// The low bits of n + `MAGIC` hold n.
    #[inline(always)]
    fn halvings(self) -> (F, F) {
        let n = self.fuse(F::splat(core::f32::consts::LOG2_E), F::splat(MAGIC));
        (n, (n - F::splat(MAGIC)).fuse(F::splat(-core::f32::consts::LN_2), self))
    }

    /// Adding to the exponent multiplies.
    #[inline(always)]
    fn doubled(self, n: F) -> F {
        float(bits(self) + (bits(n) << I::splat(23)))
    }

    #[inline(always)]
    fn nearest(a: F, b: F, per: f32) -> Simd<i16, NR> {
        // The low half of the bits is the number, as none is above 255 by much.
        let (per, magic) = (F::splat(per), F::splat(MAGIC));
        let both = [bits(a.fuse(per, magic)), bits(b.fuse(per, magic))];
        // SAFETY: two vectors of W lanes lie like one of 2 W.
        unsafe { core::mem::transmute::<[I; 2], Simd<i32, NR>>(both) }.cast::<i16>()
    }
}

#[inline(always)]
#[cfg(target_arch = "aarch64")]
fn arm(a: F, b: F, f: impl Fn(core::arch::aarch64::float32x4_t, core::arch::aarch64::float32x4_t) -> core::arch::aarch64::float32x4_t) -> F {
    // SAFETY: a vector is two of ARM's.
    unsafe {
        let (a, b): ([_; 2], [_; 2]) = (core::mem::transmute(a), core::mem::transmute(b));
        core::mem::transmute([f(a[0], b[0]), f(a[1], b[1])])
    }
}

#[cfg(target_feature = "fp16")]
mod half {
    use super::*;
    use core::arch::aarch64::*;

    impl Number for f16 {
        type Lanes = V;

        #[inline(always)]
        fn of(v: f32) -> f16 {
            v as f16
        }

        #[inline(always)]
        fn wide(self) -> f32 {
            self as f32
        }
    }

    // SAFETY, below: `V` lies like one of ARM's vectors, and the build is for processors that have these.
    impl Lanes for V {
        const LOW: f32 = -9.7;
        const HIGH: f32 = 10.2;

        #[inline(always)]
        fn all(v: f32) -> V {
            V::splat(v as f16)
        }

        #[inline(always)]
        fn narrow(v: F) -> V {
            v.cast::<f16>()
        }

        #[inline(always)]
        fn wide(self) -> F {
            self.cast::<f32>()
        }

        #[inline(always)]
        fn larger(self, b: V) -> V {
            unsafe { vmaxq_f16(self.into(), b.into()).into() }
        }

        #[inline(always)]
        fn smaller(self, b: V) -> V {
            unsafe { vminq_f16(self.into(), b.into()).into() }
        }

        #[inline(always)]
        fn magnitude(self) -> V {
            unsafe { vabsq_f16(self.into()).into() }
        }

        #[inline(always)]
        fn halvings(self) -> (V, V) {
            let n: V = unsafe { vrndnq_f16((self * V::all(core::f32::consts::LOG2_E)).into()).into() };
            // ln 2 in two parts, as 11 bits of it are too few.
            (n, n.fuse(V::all(2.121_944_4e-4), n.fuse(V::all(-0.693_359_4), self)))
        }

        #[inline(always)]
        fn doubled(self, n: V) -> V {
            unsafe { vreinterpretq_f16_s16(vaddq_s16(vreinterpretq_s16_f16(self.into()), vshlq_n_s16::<10>(vcvtq_s16_f16(n.into())))).into() }
        }

        #[inline(always)]
        fn nearest(a: V, b: V, per: f32) -> Simd<i16, NR> {
            let one = |v: V| unsafe { vcvtnq_s16_f16((v * V::all(per)).into()) };
            unsafe { core::mem::transmute([one(a), one(b)]) }
        }
    }

    impl Fuse for V {
        #[inline(always)]
        fn fuse(self, a: V, b: V) -> V {
            std::simd::StdFloat::mul_add(self, a, b)
        }
    }
}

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
pub unsafe fn ld<T: Number>(p: *const T) -> T::Lanes {
    unsafe { p.cast::<T::Lanes>().read_unaligned() }
}

#[inline(always)]
pub unsafe fn st<T: Number>(p: *mut T, v: T::Lanes) {
    unsafe { p.cast::<T::Lanes>().write_unaligned(v) }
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
        // The system's own zeros, which cost nothing until some thread writes there.
        *v = vec![T::default(); n];
    }
    &mut v[..n]
}

// ---------------------------------------------------------------------------------------------
/// 1.5 * 2^23. Adding it to a small float leaves the nearest whole number in the low bits, ties to even.
pub const MAGIC: f32 = 12582912.0;

// ---------------------------------------------------------------------------------------------
// Floats

/// Packs a [k, n] matrix, whose row i starts at `i * step`, into panels of `P` columns.
pub fn pack_rows<const P: usize>(b: &[Real], step: usize, k: usize, n: usize, out: &mut [Real]) {
    for (p, panel) in out.chunks_exact_mut(k * P).enumerate() {
        let cols = P.min(n - p * P);
        for (i, to) in panel.chunks_exact_mut(P).enumerate() {
            to[..cols].copy_from_slice(&b[i * step + p * P..][..cols]);
            to[cols..].fill(0.0);
        }
    }
}

/// The same for a matrix whose column j starts at `j * step`, in panels of `NR`.
pub fn pack_columns(b: &[Real], step: usize, k: usize, n: usize, out: &mut [Real]) {
    for (p, panel) in out.chunks_exact_mut(k * NR).enumerate() {
        let cols = NR.min(n - p * NR);
        if cols < NR {
            panel.fill(0.0);
        }
        // Four by four at a time, as single numbers would take several times as long.
        let whole = if k % 4 == 0 { cols / 4 * 4 } else { 0 };
        for c in (0..whole).step_by(4) {
            let from: [&[Real]; 4] = core::array::from_fn(|j| &b[(p * NR + c + j) * step..][..k]);
            for (i, to) in panel.chunks_exact_mut(4 * NR).enumerate() {
                let v = from.map(|x| Simd::<Real, 4>::from_slice(&x[4 * i..]));
                let ((a, b), (d, e)) = (v[0].interleave(v[2]), v[1].interleave(v[3]));
                let ((a, b), (d, e)) = (a.interleave(d), b.interleave(e));
                for (j, v) in [a, b, d, e].iter().enumerate() {
                    v.copy_to_slice(&mut to[j * NR + c..][..4]);
                }
            }
        }
        for c in whole..cols {
            let from = &b[(p * NR + c) * step..][..k];
            for (to, v) in panel.chunks_exact_mut(NR).zip(from) {
                to[c] = *v;
            }
        }
    }
}

/// `out` = `a` * `b`, for `m` rows of `a` that are `lda` apart, and `b` in panels of `P`, from `pack_rows` or
/// `pack_columns`. Rows of `out` are `ldo` apart.
///
/// # Safety
/// `out` has room for `m` rows of `n`, that nobody else uses.
pub unsafe fn gemm<const P: usize>(a: &[Real], lda: usize, m: usize, b: &[Real], k: usize, n: usize, out: *mut Real, ldo: usize) {
    if m == 0 || n == 0 {
        return;
    }
    let (panels, mr) = (n.div_ceil(P), if P == NR { MR } else { NARROW_MR });
    assert!(P == NR || P == NARROW);
    assert!(a.len() >= (m - 1) * lda + k && b.len() >= panels * k * P);
    let mut from = 0;
    while from < m {
        let to = (from + 8 * mr).min(m);
        for p in 0..panels {
            let cols = P.min(n - p * P);
            let mut r = from;
            while r < to {
                let rows = if to - r >= mr { mr } else if HALF { 1 << (to - r).ilog2() } else { 1 };
                // SAFETY: the assertion above covers every row and panel.
                unsafe {
                    let a = a.as_ptr().add(r * lda);
                    let b = b.as_ptr().add(p * k * P);
                    let o = out.add(r * ldo + p * P);
                    if cols == P {
                        kernel::<P>(rows, a, lda, b, k, o, ldo);
                    } else {
                        let mut tail = [Real::default(); 8 * NR];
                        kernel::<P>(rows, a, lda, b, k, tail.as_mut_ptr(), P);
                        for i in 0..rows {
                            for c in 0..cols {
                                *o.add(i * ldo + c) = tail[i * P + c];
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
const MR: usize = if HALF { 8 } else if cfg!(target_arch = "x86_64") { 6 } else { 4 };
const HALF: bool = cfg!(target_feature = "fp16");

/// The columns of a panel for the 12 numbers of an attention head's value, and the kernel's rows for it. Vectors
/// of eight would gain nothing.
pub const NARROW: usize = if HALF || cfg!(target_arch = "x86_64") { NR } else { 12 };
const NARROW_MR: usize = if cfg!(target_arch = "aarch64") { 6 } else { MR };

/// `rows` rows, which are 1 or those of the panel's width, by a panel of `P` columns.
#[inline(always)]
unsafe fn kernel<const P: usize>(rows: usize, a: *const Real, lda: usize, b: *const Real, k: usize, o: *mut Real, ldo: usize) {
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if rows == 1 { single(a, b, k, o) } else { many(a, lda, b, k, o, ldo) }
        #[cfg(target_feature = "fp16")]
        match rows {
            8 => many::<8, 2>(a, lda, b, k, o, ldo),
            4 => many::<4, 2>(a, lda, b, k, o, ldo),
            2 => many::<2, 2>(a, lda, b, k, o, ldo),
            _ => many::<1, 2>(a, lda, b, k, o, ldo),
        }
        #[cfg(not(any(target_arch = "x86_64", target_feature = "fp16")))]
        match (P / 4, rows) {
            (3, 1) => many::<1, 3>(a, lda, b, k, o, ldo),
            (3, _) => many::<NARROW_MR, 3>(a, lda, b, k, o, ldo),
            (_, 1) => many::<1, { NR / 4 }>(a, lda, b, k, o, ldo),
            _ => many::<MR, { NR / 4 }>(a, lda, b, k, o, ldo),
        }
    }
}

#[cfg(target_arch = "x86_64")]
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
unsafe fn many<const R: usize, const C: usize>(a: *const f32, lda: usize, b: *const f32, k: usize, o: *mut f32, ldo: usize) {
    unsafe {
        let mut acc = [[F::splat(0.0); C]; R];
        for i in 0..k {
            let b: [F; C] = core::array::from_fn(|c| ld(b.add(i * C * W + c * W)));
            for r in 0..R {
                let v = F::splat(*a.add(r * lda + i));
                for c in 0..C {
                    acc[r][c] = v.fuse(b[c], acc[r][c]);
                }
            }
        }
        for r in 0..R {
            for c in 0..C {
                st(o.add(r * ldo + c * W), acc[r][c]);
            }
        }
    }
}

/// FMLA by one of the inputs that a register holds, as in the INT8 kernel.
#[inline(never)]
#[cfg(target_arch = "aarch64")]
unsafe fn many<const R: usize, const C: usize>(a: *const Real, lda: usize, b: *const Real, k: usize, o: *mut Real, ldo: usize) {
    use core::arch::aarch64::*;
    #[cfg(not(target_feature = "fp16"))]
    use {vdupq_n_f32 as fill, vfmaq_laneq_f32 as fuse, vld1q_dup_f32 as copies, vld1q_f32 as load, vst1q_f32 as store};
    #[cfg(target_feature = "fp16")]
    use {vdupq_n_f16 as fill, vfmaq_laneq_f16 as fuse, vld1q_dup_f16 as copies, vld1q_f16 as load, vst1q_f16 as store};
    const LANES: usize = 16 / size_of::<Real>();
    unsafe {
        let mut acc = [[fill(0.0); C]; R];
        let mut from = [fill(0.0); R];
        macro_rules! step {
            ($i:expr, $($lane:literal)*) => {
                $(
                    let row: [_; C] = core::array::from_fn(|c| load(b.add(($i + $lane) * LANES * C + LANES * c)));
                    for r in 0..R {
                        for c in 0..C {
                            acc[r][c] = fuse::<$lane>(acc[r][c], row[c], from[r]);
                        }
                    }
                )*
            };
        }
        let whole = k / LANES * LANES;
        let mut i = 0;
        while i < whole {
            for r in 0..R {
                from[r] = load(a.add(r * lda + i));
            }
            step!(i, 0 1 2 3);
            #[cfg(target_feature = "fp16")]
            step!(i, 4 5 6 7);
            i += LANES;
        }
        while i < k {
            for r in 0..R {
                from[r] = copies(a.add(r * lda + i));
            }
            step!(i, 0);
            i += 1;
        }
        for r in 0..R {
            for c in 0..C {
                store(o.add(r * ldo + LANES * c), acc[r][c]);
            }
        }
    }
}

#[inline(never)]
#[cfg(target_arch = "x86_64")]
unsafe fn single(a: *const f32, b: *const f32, k: usize, o: *mut f32) {
    let zero = 0usize;
    unsafe { rows!(a zero b k o zero: 0 a0 a1); }
}

/// 8 `W` channels of a depthwise convolution at one place: the bias, plus the sum of `rows` * `cols`
/// inputs times weights. Both lie `dim` apart in a row. The inputs' rows lie `line` apart, and the weights'
/// `tall`. As many sums as this keep the multipliers busy while each waits for its last step.
///
/// # Safety
/// All of these have to be there, for 8 `W` channels each.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn taps(bias: *const Real, x: *const Real, line: usize, rows: usize, cols: usize, w: *const Real, dim: usize, tall: usize, o: *mut Real) {
    macro_rules! sums {
        ($($i:literal $v:ident),*) => {
            $(let mut $v = ld(bias.add($i * W));)*
            let (mut row, mut all) = (x, w);
            for _ in 0..rows {
                let (mut p, mut q) = (row, all);
                for _ in 0..cols {
                    $($v = ld(p.add($i * W)).fuse(ld(q.add($i * W)), $v);)*
                    // The last ones may leave the slice, so they wrap and aren't used.
                    p = p.wrapping_add(dim);
                    q = q.wrapping_add(dim);
                }
                row = row.wrapping_add(line);
                all = all.wrapping_add(tall);
            }
            $(st(o.add($i * W), $v);)*
        };
    }
    unsafe { sums!(0 a, 1 b, 2 c, 3 d, 4 e, 5 f, 6 g, 7 h); }
}

/// One frame of the first convolution: 3 by 3 inputs of one channel to 8. `x` has three lines, and `w`
/// is from `pack_rows`.
#[inline(never)]
pub fn first(x: &[Real], w: &[Real], bias: &[Real], stride: usize, out: &mut [Real]) {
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
                        all = V::splat(*p.add(j)).fuse(ld(q), all);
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
pub fn each<T: Number>(x: &mut [T], f: impl Fn(T::Lanes) -> T::Lanes) {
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
        let mut tail = [T::default(); W];
        let rest = x.len() - whole;
        tail[..rest].copy_from_slice(&x[whole..]);
        // SAFETY: `tail` is a vector.
        unsafe { st(tail.as_mut_ptr(), f(ld(tail.as_ptr()))) };
        x[whole..].copy_from_slice(&tail[..rest]);
    }
}

/// Applies `f` to pairs from `x` and `y`, into `x`. Both have the same length, a multiple of `W`,
/// or the last few go one at a time through a copy.
#[inline(always)]
pub fn zip<T: Number>(x: &mut [T], y: &[T], f: impl Fn(T::Lanes, T::Lanes) -> T::Lanes) {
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
        let (mut a, mut b) = ([T::default(); W], [T::default(); W]);
        let rest = x.len() - whole;
        a[..rest].copy_from_slice(&x[whole..]);
        b[..rest].copy_from_slice(&y[whole..]);
        // SAFETY: both are vectors.
        unsafe { st(a.as_mut_ptr(), f(ld(a.as_ptr()), ld(b.as_ptr()))) };
        x[whole..].copy_from_slice(&a[..rest]);
    }
}

/// e^x to 8e-5 of itself, between `LOW` and `HIGH`. The INT8 layers around round off far more.
#[inline(always)]
fn exp_within<L: Lanes>(x: L) -> L {
    let (n, r) = x.halvings();
    let p = L::all(0.165_668_224);
    let p = p.fuse(r, L::all(0.504_964_249));
    let p = p.fuse(r, L::all(1.000_164_25));
    let p = p.fuse(r, L::all(0.999_928_045));
    p.doubled(n)
}

/// e^x, or almost 0 below `LOW`.
#[inline(always)]
pub fn exp<L: Lanes>(x: L) -> L {
    exp_within(x.smaller(L::all(L::HIGH)).larger(L::all(L::LOW)))
}

/// log(1 + e^x), to 1.2e-4
#[inline(always)]
fn softplus(x: V) -> V {
    // What it has more than max(x, 0) falls like e^-|x|. The 8th root of that is almost straight.
    let far = x.magnitude().smaller(V::all(12.0));
    let p = V::all(-0.000_122_835_72);
    let p = p.fuse(far, V::all(0.001_865_708_2));
    let p = p.fuse(far, V::all(-0.005_765_577_4));
    let p = p.fuse(far, V::all(-0.086_263_752));
    let p = p.fuse(far, V::all(0.955_240_44));
    let p = p * p;
    let p = p * p;
    p.fuse(p, x.larger(V::all(0.0)))
}

/// Applies `f` to parts of `x`.
pub fn share(x: &mut [Real], team: &Team, f: fn(&mut [Real])) {
    let (n, x) = (x.len(), Shared::new(x));
    // SAFETY: each task has its own part.
    team.run(n.div_ceil(PART), &|i, _| f(unsafe { x.part(i * PART, PART.min(n - i * PART)) }));
}

const PART: usize = 8192;

#[inline(never)]
pub fn swoosh_l(x: &mut [Real]) {
    each(x, |v| v.fuse(V::all(-0.08), softplus(v - V::all(4.0)) - V::all(0.035)));
}

#[inline(never)]
pub fn swoosh_r(x: &mut [Real]) {
    each(x, |v| v.fuse(V::all(-0.08), softplus(v - V::all(1.0)) - V::all(0.313_261_7)));
}

#[inline(always)]
pub fn sigmoid(x: V) -> V {
    V::all(1.0) / (V::all(1.0) + exp(V::all(0.0) - x))
}

#[inline(always)]
pub fn tanh<L: Lanes>(x: L) -> L {
    L::all(1.0) - L::all(2.0) / (L::all(1.0) + exp(x + x))
}

/// Turns scores into weights that sum to 1.
#[inline(never)]
pub fn softmax(x: &mut [Real]) {
    // In 16 bits the best source gets e^5, so that far less than it is still a number.
    let top = V::splat(max(x)) - V::all(if HALF { 5.0 } else { 0.0 });
    let mut all = F::splat(0.0);
    let whole = x.len() / W * W;
    let mut i = 0;
    while i < whole {
        // SAFETY: i + W <= x.len()
        unsafe {
            let p = x.as_mut_ptr().add(i);
            // The scores are at most a little above `top`, so only the low end needs care.
            let v = exp_within((ld(p) - top).larger(V::all(V::LOW)));
            st(p, v);
            all += v.wide();
        }
        i += W;
    }
    each(&mut x[whole..], |v| exp(v - top));
    let scale = 1.0 / (sum(&all.to_array()) + sum(&x[whole..]));
    if HALF {
        // The scale alone may be too small for 16 bits.
        each(x, |v| v * V::all(1.0 / 64.0) * V::all(64.0 * scale));
    } else {
        each(x, |v| v * V::all(scale));
    }
}

pub fn max<T: Number + PartialOrd>(x: &[T]) -> T {
    let least = T::Lanes::all(-60000.0);
    let (mut a, mut b) = (least, least);
    let parts = x.chunks_exact(2 * W);
    let rest = parts.remainder();
    let mut best = [T::of(-60000.0); W];
    // SAFETY: a part has two vectors, and `best` is one.
    unsafe {
        for p in parts {
            a = ld(p.as_ptr()).larger(a);
            b = ld(p.as_ptr().add(W)).larger(b);
        }
        st(best.as_mut_ptr(), a.larger(b));
    }
    best.iter().chain(rest).fold(best[0], |all, v| if *v > all { *v } else { all })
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

pub fn sum<T: Number>(x: &[T]) -> f32 {
    let parts = x.chunks_exact(W);
    let rest = parts.remainder();
    // SAFETY: a part is a vector.
    let all = parts.fold(F::splat(0.0), |all, c| all + unsafe { ld(c.as_ptr()) }.wide()).to_array();
    rest.iter().map(|v| v.wide()).chain(all).sum()
}
