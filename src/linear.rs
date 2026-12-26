//! The INT8 matrix products. Rattle compiles the portable code (its backend turns `madd` into VPMADDWD).
//! rustc's builds take groups of four bytes instead, where the processor has an instruction for those.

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
    /// For each panel, how its products may be added. See `int8::care`.
    care: Vec<u8>,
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

/// For tools/shrink.py: where each layer's weights are in the file, the sum of its rows'
/// products with themselves and then of the rows, and how many rows there were.
#[cfg(feature = "calibrate")]
pub static SEEN: std::sync::Mutex<Vec<(usize, Vec<f32>, usize)>> = std::sync::Mutex::new(Vec::new());

#[cfg(feature = "calibrate")]
fn see(x: &[f32], t: usize, k: usize, of: usize) {
    let mut all = SEEN.lock().unwrap();
    let i = all.iter().position(|s| s.0 == of).unwrap_or(all.len());
    if i == all.len() {
        all.push((of, vec![0f32; k * k + k], 0));
    }
    let turned: Vec<f32> = (0..k * t).map(|i| x[i % t * k + i / t]).collect();
    let (mut packed, mut made) = (vec![0f32; t * k.next_multiple_of(NR)], vec![0f32; k * k]);
    pack_rows::<NR>(x, k, t, k, &mut packed);
    // SAFETY: `made` has k rows of k.
    unsafe { gemm::<NR>(&turned, t, k, &packed, t, k, made.as_mut_ptr(), k) };
    zip(&mut all[i].1[..k * k], &made, |a, b| a + b);
    x.chunks_exact(k).for_each(|row| zip(&mut all[i].1[k * k..], row, |a, b| a + b));
    all[i].2 += t;
}

impl Linear {
    pub fn new(k: usize, n: usize, w: Weights, sums: Vec<i32>, scale: Vec<f32>, bias: Vec<f32>) -> Linear {
        let wide = n.next_multiple_of(PANEL);
        let size = k.next_multiple_of(4) * PANEL;
        assert!(sums.len() == wide && scale.len() == wide && bias.len() == wide);
        // SAFETY: the file has a whole panel for each `PANEL` columns.
        let care = (0..wide / PANEL).map(|p| care(unsafe { std::slice::from_raw_parts(w.at().add(p * size), size) })).collect();
        Linear { k, n, w, sums, care, scale, bias }
    }

    /// `out` = `x` * weights + bias, for `t` rows.
    pub fn run<A: Number, B: Number>(&self, x: &[A], t: usize, out: &mut [B], q: &mut Vec<Q>, team: &Team) {
        self.go::<A, B, false, false>(x, t, out, q, team);
    }

    /// `out` += `x` * weights + bias
    pub fn add(&self, x: &[Real], t: usize, out: &mut [Real], q: &mut Vec<Q>, team: &Team) {
        self.go::<Real, Real, true, false>(x, t, out, q, team);
    }

    /// `run` for at most `ROWS` rows, each with a range of its own, so that it doesn't depend on the others. For zapformer-rust.
    #[allow(dead_code)]
    pub fn run_each<A: Number, B: Number>(&self, x: &[A], t: usize, out: &mut [B], q: &mut Vec<Q>, team: &Team) {
        assert!(t <= ROWS);
        self.go::<A, B, false, true>(x, t, out, q, team);
    }

    /// The same for `add`. For diarization-rust.
    #[allow(dead_code)]
    pub fn add_each(&self, x: &[Real], t: usize, out: &mut [Real], q: &mut Vec<Q>, team: &Team) {
        assert!(t <= ROWS);
        self.go::<Real, Real, true, true>(x, t, out, q, team);
    }

    fn go<A: Number, B: Number, const ADD: bool, const OWN: bool>(&self, x: &[A], t: usize, out: &mut [B], q: &mut Vec<Q>, team: &Team) {
        let (k, n) = (self.k, self.n);
        assert!(x.len() >= t * k && out.len() >= t * n);
        #[cfg(feature = "calibrate")]
        see(&x[..t * k].iter().map(|v| v.wide()).collect::<Vec<f32>>(), t, k, self.w.from);
        // The file pads the inputs to whole groups of four.
        let stride = k.next_multiple_of(4);
        let q = room(q, t * stride);
        let mut ranges = [(0f32, 0i32); ROWS];
        if OWN {
            for (r, range) in ranges[..t].iter_mut().enumerate() {
                *range = quantize(&x[r * k..][..k], k, stride, &mut q[r * stride..][..stride], team);
            }
        } else {
            ranges = [quantize(&x[..t * k], k, stride, q, team); ROWS];
        }
        let panels = n.div_ceil(NR);
        let groups = stride / GROUP;
        // Blocks of rows whose inputs stay in the cache while every panel passes over them.
        // Threads take a block each, or a part of the panels if the blocks are few. They take twice as many
        // tasks as there are threads, as a phone's cores differ in speed.
        let blocks = t.div_ceil(48);
        let parts = if team.threads > 1 && blocks < 2 * team.threads && t * k * n > SMALL { panels.min((2 * team.threads).div_ceil(blocks)) } else { 1 };
        let out = Shared::new(out);
        let q = &*q;
        team.run(blocks * parts, &|task, _| {
            let (from, part) = (task / parts * 48, task % parts);
            let to = (from + 48).min(t);
            for p in panels * part / parts..panels * (part + 1) / parts {
                let cols = NR.min(n - p * NR);
                let mut r = from;
                while r < to {
                    let rows = rows(to - r, groups);
                    let mut acc = [I::splat(0); 2 * ROWS];
                    // SAFETY: `room` and the assertion above give each pointer its rows, and `new` its panel.
                    unsafe {
                        let a = q.as_ptr().add(r * stride);
                        let w = self.w.at().add((p * NR / PANEL * groups * PANEL + p * NR % PANEL) * GROUP);
                        kernel(rows, a, stride, w, groups, self.care[p * NR / PANEL], &mut acc);
                        let bias = self.bias.as_ptr().add(p * NR);
                        let (b0, b1) = (ld(bias), ld(bias.add(W)));
                        let sums = self.sums.as_ptr().add(p * NR).cast::<I>();
                        let scale = self.scale.as_ptr().add(p * NR);
                        // Out of the loop, as the compiler can't know that nothing in it changes them.
                        let of = |(step, zero): (f32, i32)| (offsets(sums, zero), (ld(scale) * F::splat(step), ld(scale.add(W)) * F::splat(step)));
                        let same = of(ranges[0]);
                        for i in 0..rows {
                            let ((z0, z1), (s0, s1)) = if OWN { of(ranges[r + i]) } else { same };
                            let lo = B::Lanes::narrow(to_float(acc[2 * i] - z0).fuse(s0, b0));
                            let hi = B::Lanes::narrow(to_float(acc[2 * i + 1] - z1).fuse(s1, b1));
                            let o = out.at((r + i) * n + p * NR);
                            if cols == NR {
                                put::<B, ADD>(o, lo, hi);
                            } else {
                                let mut tail = [B::default(); NR];
                                std::ptr::copy_nonoverlapping(o, tail.as_mut_ptr(), cols);
                                put::<B, ADD>(tail.as_mut_ptr(), lo, hi);
                                std::ptr::copy_nonoverlapping(tail.as_ptr(), o, cols);
                            }
                        }
                    }
                    r += rows;
                }
            }
        });
    }
}

/// Writes a panel's columns of a row, or adds to them.
#[inline(always)]
unsafe fn put<T: Number, const ADD: bool>(to: *mut T, lo: T::Lanes, hi: T::Lanes) {
    unsafe {
        let (lo, hi) = if ADD { (ld(to) + lo, ld(to.add(W)) + hi) } else { (lo, hi) };
        st(to, lo);
        st(to.add(W), hi);
    }
}

/// The most rows that a kernel takes.
pub const ROWS: usize = 8;
/// A kernel's sums for each row: two vectors, of a panel's columns.
type Sums = [I; 2 * ROWS];

/// The multiplications that are too few to share.
const SMALL: usize = 200_000;

/// The least and the most of these numbers and 0. Four sums at a time, so that none waits for the last.
pub fn range<T: Number>(x: &[T]) -> (f32, f32) {
    let zero = T::Lanes::all(0.0);
    let (mut a, mut b, mut c, mut d) = ((zero, zero), (zero, zero), (zero, zero), (zero, zero));
    let more = |all: (T::Lanes, T::Lanes), v: T::Lanes| (v.smaller(all.0), v.larger(all.1));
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
    let lo = a.0.smaller(b.0).smaller(c.0.smaller(d.0)).wide().to_array();
    let hi = a.1.larger(b.1).larger(c.1.larger(d.1)).wide().to_array();
    let rest = rest.iter().map(|v| v.wide());
    let least = lo.into_iter().chain(rest.clone()).fold(0f32, f32::min);
    let most = hi.into_iter().chain(rest).fold(0f32, f32::max);
    (least, most)
}

#[inline(always)]
fn nearest(x: f32) -> f32 {
    (x + MAGIC) - MAGIC
}

/// Writes x / step as whole numbers, for `x` in rows of `k`, and gives the step and the zero point, which
/// are those that ONNX's DynamicQuantizeLinear picks.
fn quantize<T: Number>(x: &[T], k: usize, stride: usize, q: &mut [Q], team: &Team) -> (f32, i32) {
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

fn round<T: Number>(x: &[T], k: usize, stride: usize, q: &mut [Q], step: f32, zero: f32) {
    type H = Simd<i16, NR>;
    let per = 1.0 / step;
    let (lo, hi) = (H::splat(-zero as i16), H::splat((255.0 - zero) as i16));
    let more = offset(zero as i32) as i16;
    let whole = k / NR * NR;
    for (from, to) in x.chunks_exact(k).zip(q.chunks_exact_mut(stride)) {
        let mut i = 0;
        while i < whole {
            // SAFETY: i + NR <= k <= stride
            unsafe {
                let v = T::Lanes::nearest(ld(from.as_ptr().add(i)), ld(from.as_ptr().add(i + W)), per).simd_max(lo).simd_min(hi) + H::splat(more);
                to.as_mut_ptr().add(i).cast::<Simd<Q, NR>>().write_unaligned(v.cast::<Q>());
            }
            i += NR;
        }
        while i < stride {
            // What pads a row is multiplied by weights that are 0.
            to[i] = if i < k { (nearest(from[i].wide() * per).clamp(-zero, 255.0 - zero) as i32 + more as i32) as Q } else { 0 };
            i += 1;
        }
    }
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

/// The sums of the products of neighbors.
#[inline(always)]
#[cfg(target_arch = "wasm32")]
fn madd(a: Simd<i16, NR>, b: Simd<i16, NR>) -> I {
    core::arch::wasm32::i32x4_dot_i16x8(a.into(), b.into()).into()
}

#[cfg(not(any(all(target_arch = "aarch64", target_feature = "dotprod"), all(target_arch = "x86_64", not(feature = "rattle")), target_feature = "relaxed-simd")))]
mod int8 {
    //! Pairs of 16-bit numbers. The inputs have no zero point left in them.
    use super::*;

    pub type Q = i16;
    /// How many inputs one 32-bit lane of the kernel takes.
    pub const GROUP: usize = 2;

    /// How many of the `rest` rows to take next. Six would leave no register for the weights.
    pub fn rows(rest: usize, _groups: usize) -> usize {
        if rest >= 4 { 4 } else { 1 }
    }

    pub fn care(_panel: &[i8]) -> u8 {
        0
    }

    #[cfg(target_arch = "wasm32")]
    pub fn fits() -> bool {
        true
    }

    #[inline(always)]
    pub fn offset(_zero: i32) -> i32 {
        0
    }

    #[inline(always)]
    pub unsafe fn offsets(_sums: *const I, _zero: i32) -> (I, I) {
        (I::splat(0), I::splat(0))
    }

    pub use rows::kernel;

    #[cfg(target_arch = "aarch64")]
    mod rows {
        //! For ARM processors without `dotprod`: a product with one lane of the inputs adds up at once.
        use super::*;

        pub unsafe fn kernel(rows: usize, a: *const Q, stride: usize, w: *const i8, pairs: usize, _care: u8, out: &mut Sums) {
            unsafe { if rows == 4 { by_lane::<4>(a, stride, w, pairs, out) } else { by_lane::<1>(a, stride, w, pairs, out) } }
        }

        /// R rows by a panel.
        #[inline(never)]
        unsafe fn by_lane<const R: usize>(a: *const Q, stride: usize, w: *const i8, pairs: usize, out: &mut Sums) {
            use core::arch::aarch64::*;
            unsafe {
                let mut acc = [[vdupq_n_s32(0); 4]; R];
                for g in 0..pairs {
                    let w = vld2q_s8(w.add(2 * PANEL * g));
                    let first = [vmovl_s8(vget_low_s8(w.0)), vmovl_high_s8(w.0)];
                    let second = [vmovl_s8(vget_low_s8(w.1)), vmovl_high_s8(w.1)];
                    for r in 0..R {
                        let x = vreinterpret_s16_s32(vld1_dup_s32(a.add(r * stride + 2 * g).cast()));
                        for h in 0..2 {
                            let (low, high) = (acc[r][2 * h], acc[r][2 * h + 1]);
                            acc[r][2 * h] = vmlal_lane_s16::<1>(vmlal_lane_s16::<0>(low, vget_low_s16(first[h]), x), vget_low_s16(second[h]), x);
                            acc[r][2 * h + 1] = vmlal_high_lane_s16::<1>(vmlal_high_lane_s16::<0>(high, first[h], x), second[h], x);
                        }
                    }
                }
                for r in 0..R {
                    out[2 * r] = core::mem::transmute([acc[r][0], acc[r][1]]);
                    out[2 * r + 1] = core::mem::transmute([acc[r][2], acc[r][3]]);
                }
            }
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    mod rows {
        use super::*;

        type H = Simd<i16, NR>;

        pub unsafe fn kernel(rows: usize, a: *const Q, stride: usize, w: *const i8, pairs: usize, _care: u8, out: &mut Sums) {
            unsafe { if rows == 4 { four(a, stride, w, pairs, out) } else { one(a, w, pairs, out) } }
        }

        /// The sums of the products of neighbors.
        #[inline(always)]
        #[cfg(not(target_arch = "wasm32"))]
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
        unsafe fn four(a: *const i16, stride: usize, w: *const i8, pairs: usize, out: &mut Sums) {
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
            out[..8].copy_from_slice(&[a0, a1, b0, b1, c0, c1, d0, d1]);
        }

        /// One row by a panel.
        #[inline(never)]
        unsafe fn one(a: *const i16, w: *const i8, pairs: usize, out: &mut Sums) {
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
}

#[cfg(any(all(target_arch = "aarch64", target_feature = "dotprod"), all(target_arch = "x86_64", not(feature = "rattle")), target_feature = "relaxed-simd"))]
mod int8 {
    //! Groups of four bytes, for SDOT (signed inputs) and VPDPBUSD (unsigned inputs), or VPMADDUBSW (also
    //! unsigned, and it adds in 16 bits, which not all weights fit). WebAssembly's relaxed product is one of
    //! the three, and `PRODUCT` tells which.
    use super::*;

    #[derive(Clone, Copy, PartialEq)]
    #[allow(dead_code)]
    pub enum Product {
        Signed,
        Unsigned,
        /// Unsigned, but the sum of two products stops at the ends of 16 bits.
        Short,
        Unknown,
    }

    #[inline(always)]
    #[cfg(not(target_arch = "wasm32"))]
    fn product() -> Product {
        if cfg!(target_arch = "aarch64") { Product::Signed } else if cfg!(target_feature = "avxvnni") { Product::Unsigned } else { Product::Short }
    }

    #[inline(always)]
    #[cfg(target_arch = "wasm32")]
    fn product() -> Product {
        // SAFETY: `dot` reads one group of inputs and a vector of weights, which are there.
        match unsafe { dot(I::splat(0), [core::hint::black_box(255u8); 4].as_ptr(), [core::hint::black_box(-128i8); 16].as_ptr())[0] } {
            512 => Product::Signed,
            -130_560 => Product::Unsigned,
            -65_536 => Product::Short,
            _ => Product::Unknown,
        }
    }

    /// Whether the product is one of those. Where it isn't, the other .wasm file has to do.
    #[cfg(target_arch = "wasm32")]
    pub fn fits() -> bool {
        product() != Product::Unknown
    }

    #[inline(always)]
    fn signed() -> bool {
        product() == Product::Signed
    }

    /// How many groups of a panel may be added in 16 bits, whatever the inputs: `LONG`, 1, or 0 if not even
    /// the two products that the instruction adds.
    pub fn care(panel: &[i8]) -> u8 {
        if product() != Product::Short {
            return 0;
        }
        // 255 * 128 is the most that fits.
        let (mut one, mut all) = (0, 0);
        for some in panel.chunks(LONG * 4 * PANEL) {
            let (mut up, mut down) = ([0i16; 2 * PANEL], [0i16; 2 * PANEL]);
            for group in some.chunks_exact(4 * PANEL) {
                for i in 0..2 * PANEL {
                    let (a, b) = (group[2 * i] as i16, group[2 * i + 1] as i16);
                    let (more, less) = (a.max(0) + b.max(0), -(a.min(0) + b.min(0)));
                    up[i] += more;
                    down[i] += less;
                    one = one.max(more).max(less);
                }
            }
            all = up.iter().chain(&down).fold(all, |all, v| all.max(*v));
        }
        if all <= 128 { LONG as u8 } else { (one <= 128) as u8 }
    }

    const LONG: usize = 8;

    #[cfg(target_arch = "aarch64")]
    pub type Q = i8;
    #[cfg(not(target_arch = "aarch64"))]
    pub type Q = u8;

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
    #[cfg(target_feature = "avxvnni")]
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

    /// `R` rows by `C` of a panel's four vectors of columns, from the one at `first`. SDOT takes one of four
    /// groups that a register holds, which spares the copies of each group to a whole register.
    #[inline(never)]
    #[cfg(target_arch = "aarch64")]
    unsafe fn many<const R: usize, const C: usize>(a: *const Q, stride: usize, w: *const i8, groups: usize, out: &mut Sums, first: usize) {
        use core::arch::aarch64::*;
        unsafe {
            let mut acc = [[vdupq_n_s32(0); C]; R];
            let mut from = [vdupq_n_s8(0); R];
            macro_rules! step {
                ($g:expr, $lane:literal) => {
                    let w: [int8x16_t; C] = core::array::from_fn(|c| vld1q_s8(w.add(4 * PANEL * $g + 16 * (first + c))));
                    for r in 0..R {
                        for c in 0..C {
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
                for c in 0..C / 2 {
                    out[2 * r + first / 2 + c] = core::mem::transmute([acc[r][2 * c], acc[r][2 * c + 1]]);
                }
            }
        }
    }

    /// For the product that adds in 16 bits.
    #[cfg(not(any(target_arch = "aarch64", target_feature = "avxvnni")))]
    mod short {
        use super::*;

        type H = Simd<i16, NR>;

        /// `R` rows by a panel, whose products are added in 16 bits, those of `MANY` groups at once.
        #[inline(never)]
        pub unsafe fn short<const R: usize, const MANY: usize>(a: *const Q, stride: usize, w: *const i8, groups: usize, out: &mut Sums) {
            let mut acc = [[I::splat(0); 2]; R];
            let mut g = 0;
            while g < groups {
                let to = if g + MANY <= groups { g + MANY } else { groups };
                for (r, acc) in acc.iter_mut().enumerate() {
                    let mut all = [H::splat(0); 2];
                    for g in g..to {
                        unsafe {
                            let a = I::splat(a.add(r * stride + 4 * g).cast::<i32>().read_unaligned());
                            let w = w.add(4 * PANEL * g);
                            for c in 0..2 {
                                all[c] += pairs(a, w.add(4 * W * c));
                            }
                        }
                    }
                    acc[0] += madd(all[0], H::splat(1));
                    acc[1] += madd(all[1], H::splat(1));
                }
                g = to;
            }
            for (r, acc) in acc.iter().enumerate() {
                out[2 * r] = acc[0];
                out[2 * r + 1] = acc[1];
            }
        }

        /// `R` rows by a panel whose products don't fit there. Each half of it has room for its weights in 16 bits.
        #[inline(never)]
        pub unsafe fn wide<const R: usize>(a: *const Q, stride: usize, w: *const i8, groups: usize, out: &mut Sums) {
            for half in 0..2 {
                // Two sums for each column, of the first and the last two inputs of each group.
                let mut acc = [[I::splat(0); 2]; R];
                for g in 0..groups {
                    unsafe {
                        let w = w.add(4 * PANEL * g + 4 * W * half).cast::<Simd<i8, NR>>();
                        let w = [w.read_unaligned().cast::<i16>(), w.add(1).read_unaligned().cast::<i16>()];
                        for (r, acc) in acc.iter_mut().enumerate() {
                            let a = Simd::<u32, { NR / 4 }>::splat(a.add(r * stride + 4 * g).cast::<u32>().read_unaligned());
                            let a = core::mem::transmute::<Simd<u32, { NR / 4 }>, Simd<u8, NR>>(a).cast::<i16>();
                            acc[0] += madd(a, w[0]);
                            acc[1] += madd(a, w[1]);
                        }
                    }
                }
                for (r, acc) in acc.iter().enumerate() {
                    let (first, last) = acc[0].deinterleave(acc[1]);
                    out[2 * r + half] = first + last;
                }
            }
        }

        /// The sums of two products each.
        #[inline(always)]
        #[cfg(target_arch = "x86_64")]
        unsafe fn pairs(a: I, w: *const i8) -> H {
            use core::arch::x86_64::*;
            unsafe { _mm256_maddubs_epi16(a.into(), _mm256_loadu_si256(w.cast())).into() }
        }

        #[inline(always)]
        #[cfg(target_arch = "wasm32")]
        unsafe fn pairs(a: I, w: *const i8) -> H {
            use core::arch::wasm32::*;
            unsafe { i16x8_relaxed_dot_i8x16_i7x16(v128_load(w.cast()), a.into()).into() }
        }

        /// The sums of the products of neighbors.
        #[inline(always)]
        #[cfg(target_arch = "x86_64")]
        fn madd(a: H, b: H) -> I {
            // SAFETY: every build for x86-64 has AVX2.
            unsafe { core::arch::x86_64::_mm256_madd_epi16(a.into(), b.into()).into() }
        }
    }

    /// `R` rows by a panel.
    #[inline(never)]
    #[cfg(any(target_arch = "wasm32", target_feature = "avxvnni"))]
    unsafe fn many<const R: usize>(a: *const Q, stride: usize, w: *const i8, groups: usize, out: &mut Sums) {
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
    /// On ARM, eight rows by half a panel need fewer loads, as long as their inputs stay in the cache.
    pub fn rows(rest: usize, groups: usize) -> usize {
        if cfg!(target_arch = "aarch64") && rest >= 8 && groups <= 256 { return 8; }
        if cfg!(target_arch = "x86_64") && rest >= 6 && rest != 8 && rest != 9 { 6 } else { rest.min(4) }
    }

    pub unsafe fn kernel(rows: usize, a: *const Q, stride: usize, w: *const i8, groups: usize, care: u8, out: &mut Sums) {
        let _ = care; // only the product that adds in 16 bits asks
        #[cfg(target_arch = "aarch64")]
        unsafe {
            match rows {
                8 => {
                    many::<8, 2>(a, stride, w, groups, out, 0);
                    many::<8, 2>(a, stride, w, groups, out, 2);
                }
                4 => many::<4, 4>(a, stride, w, groups, out, 0),
                3 => many::<3, 4>(a, stride, w, groups, out, 0),
                2 => many::<2, 4>(a, stride, w, groups, out, 0),
                _ => many::<1, 4>(a, stride, w, groups, out, 0),
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        macro_rules! all {
            ($f:ident $(, $many:expr)?) => {
                match rows {
                    6 => $f::<6 $(, { $many })?>(a, stride, w, groups, out),
                    4 => $f::<4 $(, { $many })?>(a, stride, w, groups, out),
                    3 => $f::<3 $(, { $many })?>(a, stride, w, groups, out),
                    2 => $f::<2 $(, { $many })?>(a, stride, w, groups, out),
                    _ => $f::<1 $(, { $many })?>(a, stride, w, groups, out),
                }
            };
        }
        #[cfg(any(target_arch = "wasm32", target_feature = "avxvnni"))]
        if product() != Product::Short {
            return unsafe { all!(many) };
        }
        #[cfg(not(any(target_arch = "aarch64", target_feature = "avxvnni")))]
        unsafe {
            use short::{short, wide};
            match care as usize {
                LONG => all!(short, LONG),
                1 => all!(short, 1),
                _ => all!(wide),
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub use int8::fits;
pub use int8::{GROUP, Q};
use int8::{care, kernel, offset, offsets, rows};
