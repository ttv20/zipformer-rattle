//! The Zipformer2 encoder, for whole recordings and for chunks of a stream.
//!
//! A sequence is a slice of rows, [frames, channels]. In a stream each layer keeps what its
//! attention and convolutions need of the past. A recording, or a part of one, is a stream of one chunk.

use crate::linear::{self, Linear};
use crate::fbank::BANDS;
use crate::kern::{self, F, Fuse, Lanes, NARROW, NR, Number, Real, V, W, gemm, pack_rows, room};
use crate::model::File;
use crate::team::{Shared, Team};
use std::sync::{Arc, Mutex};

const KEY: usize = 32; // of a query and a key, for each head
const POS: usize = 4; // of a position's query, for each head
const VALUE: usize = 12; // of a value, for each head
const PE: usize = 48; // of a position's encoding
const FRAMES: usize = 48; // in a block of the feed forward modules
const STRIP: usize = 48 / size_of::<Real>(); // frames whose attention weights are made at once
const TABLE: usize = 1 << 24; // numbers of attention weights to keep, those of some 40 seconds
const SHORT: usize = 2048; // frames of features, some 20 seconds, whose buffers wait for the next run

/// The buffers that every layer uses again.
#[derive(Default)]
struct Work {
    q: Vec<linear::Q>,
    a: Vec<Real>,
    b: Vec<Real>,
    c: Vec<Real>,
    pack: Vec<Real>,
    attention: Attention,
    start: Vec<Real>,
    team: Arc<Team>,
    desks: Vec<Desk>,
}

/// The buffers that a thread's tasks use again.
#[derive(Default)]
struct Desk {
    q: Vec<linear::Q>,
    a: Vec<Real>,
    b: Vec<Real>,
}

/// How much each frame takes of each source, in each head.
#[derive(Default)]
struct Attention {
    sources: usize,
    /// How many heads have their weights in `table`. Those of a long recording grow with the square of its length,
    /// so that they are made again wherever they are used.
    kept: usize,
    /// [frames, heads * (2 * KEY + POS)]: each frame's queries, keys and queries of positions.
    asked: Vec<Real>,
    /// For each head, the keys of all sources, in columns for `gemm`.
    keys: Vec<Real>,
    /// [heads, frames, sources]
    table: Vec<Real>,
}

impl Attention {
    /// The weights of `n` frames from frame `from` in head `h`: out of the table of `t` frames, or made in `room`.
    fn rows<'a>(&'a self, layer: &Layer, near: &[Real], h: usize, from: usize, n: usize, t: usize, to: &'a mut Vec<Real>) -> &'a [Real] {
        let s = self.sources;
        if h < self.kept {
            return &self.table[(h * t + from) * s..][..n * s];
        }
        let to = room(to, n * s);
        self.make(layer, near, h, from, to);
        to
    }

    /// Makes the weights of the frames from frame `from` in head `h`.
    fn make(&self, layer: &Layer, near: &[Real], h: usize, from: usize, out: &mut [Real]) {
        let (s, all, distances) = (self.sources, layer.attend.n, near.len() / (layer.heads * POS));
        let size = s.next_multiple_of(NR) * KEY;
        let line = &near[h * POS * distances..][..POS * distances];
        // Strips of rows that stay in the cache until they are done.
        for (strip, out) in out.chunks_mut(STRIP * s).enumerate() {
            let from = from + STRIP * strip;
            let asked = &self.asked[from * all..];
            // SAFETY: `asked` has a row for each of `out`, and `keys` the head's sources.
            unsafe { gemm::<NR>(&asked[h * KEY..], all, out.len() / s, &self.keys[h * size..][..size], KEY, s, out.as_mut_ptr(), s) };
            for (i, row) in out.chunks_exact_mut(s).enumerate() {
                let query = &asked[i * all + 2 * layer.heads * KEY + h * POS..][..POS];
                // The newest source is as far from the end as this frame is from the start.
                nearness(row, query, line, distances, distances - from - i - s);
                kern::softmax(row);
            }
        }
    }
}

/// The last rows of a sequence, for the next chunk.
#[derive(Default, Clone)]
struct Past(Vec<Real>);

impl Past {
    /// Appends the new rows, gives all of them to `f`, and keeps the last `keep`.
    fn with<T>(&mut self, new: &[Real], dim: usize, keep: usize, f: impl FnOnce(&[Real]) -> T) -> T {
        if keep == 0 {
            return f(new);
        }
        self.0.extend_from_slice(new);
        let result = f(&self.0);
        let extra = self.0.len().saturating_sub(keep * dim);
        self.0.drain(..extra);
        result
    }
}

#[derive(Default, Clone)]
struct LayerPast {
    key: Past,
    mixed: Past,
    values: [Past; 2],
    /// Starts as zeros, half a kernel of them.
    convs: [Past; 2],
    /// For each head and number of a position's query, those of every distance, and how many distances.
    near: Vec<Real>,
    distances: usize,
}

struct Feed {
    up: Linear,
    down: Linear,
}

struct Conv {
    up: Linear,
    down: Linear,
    kernel: usize,
    /// [kernel, channels]: the causal one is as long as the other, with zeros after its middle.
    causal: Vec<Real>,
    chunk: Vec<Real>,
    both: Vec<Real>,
    bias_causal: Vec<Real>,
    bias_chunk: Vec<Real>,
    bias_both: Vec<Real>,
    /// What is added to the chunk's convolution's scale, 1, near either edge of a chunk.
    left: Vec<Real>,
    right: Vec<Real>,
}

struct Layer {
    dim: usize,
    heads: usize,
    attend: Linear,
    pos: Linear,
    feeds: [Feed; 3],
    mix_up: Linear,
    mix_down: Linear,
    values: [Feed; 2],
    convs: [Conv; 2],
    middle: Vec<Real>,
    bypass: Vec<Real>,
    norm: Vec<Real>,
    gain: f32,
}

fn feed(f: &File, name: &str) -> Feed {
    Feed { up: f.linear(&format!("{}.in_proj", name)), down: f.linear(&format!("{}.out_proj", name)) }
}

impl Conv {
    fn new(f: &File, name: &str) -> Conv {
        let Feed { up, down } = feed(f, name);
        let dim = down.k;
        let part = |p: &str| f.reals(&format!("{}.{}", name, p));
        let chunk = part("depthwise_conv.chunkwise_conv.weight");
        let mut causal = part("depthwise_conv.causal_conv.weight");
        causal.resize(chunk.len(), 0.0);
        let (bias_causal, bias_chunk) = (part("depthwise_conv.causal_conv.bias"), part("depthwise_conv.chunkwise_conv.bias"));
        let add = |a: &[Real], b: &[Real]| -> Vec<Real> { a.iter().zip(b).map(|(x, y)| x + y).collect() };
        Conv {
            up,
            down,
            kernel: chunk.len() / dim,
            both: add(&causal, &chunk),
            bias_both: add(&bias_causal, &bias_chunk),
            causal,
            chunk,
            bias_causal,
            bias_chunk,
            left: part("left"),
            right: part("right"),
        }
    }

    /// Adds the module's output to `x`.
    fn run(&self, x: &mut [Real], t: usize, past: &mut Past, streams: bool, w: &mut Work) {
        let (dim, half) = (self.down.k, self.kernel / 2);
        let team = &*w.team;
        self.up.run(x, t, room(&mut w.a, t * 2 * dim), &mut w.q, team);
        let part = (t / 8).clamp(4, 32);
        // Half of the channels gate the others. Zeros stand for the frames past either end.
        let rows = room(&mut w.b, (t + 2 * half) * dim);
        rows[(half + t) * dim..].fill(0.0);
        if streams && past.0.len() == half * dim {
            rows[..half * dim].copy_from_slice(&past.0);
        } else {
            rows[..half * dim].fill(0.0);
        }
        let (new, a) = (Shared::new(&mut rows[half * dim..][..t * dim]), &w.a);
        team.run(t.div_ceil(part), &|task, _| {
            for i in task * part..t.min((task + 1) * part) {
                // SAFETY: each row has one task, here and below.
                let (to, from) = (unsafe { new.part(i * dim, dim) }, &a[i * 2 * dim..][..2 * dim]);
                to.copy_from_slice(&from[..dim]);
                kern::zip(to, &from[dim..], |v, gate| v * kern::sigmoid(gate));
            }
        });
        if streams {
            past.0.clear();
            past.0.extend_from_slice(&rows[t * dim..(t + half) * dim]);
        }
        let out = room(&mut w.c, t * dim);
        let (rows, all) = (&*rows, Shared::new(out));
        team.run(t.div_ceil(part), &|task, _| {
            let (from, to) = (task * part, t.min((task + 1) * part));
            let out = unsafe { all.part(from * dim, (to - from) * dim) };
            self.filters(rows, from, t, out);
            kern::swoosh_r(out);
        });
        self.down.add(out, t, x, &mut w.q, team);
    }

    /// The convolution's rows of a chunk of `t` from row `from`.
    fn filters(&self, rows: &[Real], from: usize, t: usize, out: &mut [Real]) {
        let (dim, half) = (self.down.k, self.kernel / 2);
        let mut scale = vec![Real::default(); dim];
        let mut row = vec![Real::default(); dim];
        for (i, o) in out.chunks_exact_mut(dim).enumerate() {
            let i = from + i;
            let near = &rows[i * dim..];
            if i >= self.kernel && i + self.kernel < t {
                filter(near, &self.both, &self.bias_both, self.kernel, o);
                continue;
            }
            // The causal kernel sees the past, but the chunk's sees zeros there, and past the end.
            filter(near, &self.causal, &self.bias_causal, half + 1, o);
            let (hidden, last) = (half.saturating_sub(i), self.kernel.min(t + half - i));
            filter(&near[hidden * dim..], &self.chunk[hidden * dim..], &self.bias_chunk, last - hidden, &mut row);
            scale.fill(1.0);
            if i < self.kernel {
                kern::zip(&mut scale, &self.left[i * dim..][..dim], |a, b| a + b);
            }
            if i + self.kernel >= t {
                kern::zip(&mut scale, &self.right[(i + self.kernel - t) * dim..][..dim], |a, b| a + b);
            }
            for c in 0..dim {
                o[c] += row[c] * scale[c];
            }
        }
    }
}

/// One frame of a depthwise convolution: the sum over `n` rows of `x` times rows of `w`.
fn filter(x: &[Real], w: &[Real], bias: &[Real], n: usize, out: &mut [Real]) {
    let dim = out.len();
    assert!(dim % (8 * W) == 0 && x.len() >= n * dim && w.len() >= n * dim && bias.len() >= dim);
    for c in (0..dim).step_by(8 * W) {
        // SAFETY: the assertion covers `n` rows of `dim` numbers, and c + 8 W <= dim.
        unsafe { kern::taps(bias.as_ptr().add(c), x.as_ptr().add(c), 0, 1, n, w.as_ptr().add(c), dim, 0, out.as_mut_ptr().add(c)) }
    }
}

impl Layer {
    fn new(f: &File, name: &str, heads: usize) -> Layer {
        let part = |p: &str| format!("{}.{}", name, p);
        let norm = f.reals(&part("norm.bias"));
        Layer {
            dim: norm.len(),
            heads,
            attend: f.linear(&part("self_attn_weights.in_proj")),
            pos: f.linear(&part("pos")),
            feeds: [feed(f, &part("feed_forward1")), feed(f, &part("feed_forward2")), feed(f, &part("feed_forward3"))],
            mix_up: f.linear(&part("nonlin_attention.in_proj")),
            mix_down: f.linear(&part("nonlin_attention.out_proj")),
            values: [feed(f, &part("self_attn1")), feed(f, &part("self_attn2"))],
            convs: [Conv::new(f, &part("conv_module1")), Conv::new(f, &part("conv_module2"))],
            middle: f.reals(&part("bypass_mid.bypass_scale")),
            bypass: f.reals(&part("bypass.bypass_scale")),
            gain: (f.reals(&part("norm.log_scale"))[0].wide() as f64).exp() as f32,
            norm,
        }
    }

    /// Runs `t` frames through the layer, where `left` frames of the past may attend. `positions` is
    /// empty if the last chunk had as many.
    fn run(&self, x: &mut [Real], t: usize, positions: &[Real], left: usize, past: &mut LayerPast, w: &mut Work) {
        let dim = self.dim;
        room(&mut w.start, t * dim).copy_from_slice(x);
        self.weights(x, t, positions, left, past, w);
        self.feed(0, x, t, w);
        self.mix(x, t, left, past, w);
        self.attend(0, x, t, left, past, w);
        self.convs[0].run(x, t, &mut past.convs[0], left > 0, w);
        self.feed(1, x, t, w);
        {
            let (x, start) = (Shared::new(&mut *x), &w.start);
            // SAFETY: each row has one task.
            each_row(&w.team, t, |i| {
                skip(unsafe { x.part(i * dim, dim) }, &start[i * dim..], &self.middle);
            });
        }
        self.attend(1, x, t, left, past, w);
        self.convs[1].run(x, t, &mut past.convs[1], left > 0, w);
        self.feed(2, x, t, w);
        let (x, start) = (Shared::new(x), &w.start);
        // SAFETY: each row has one task.
        each_row(&w.team, t, |i| {
            let row = unsafe { x.part(i * dim, dim) };
            normalize(row, &self.norm, self.gain);
            skip(row, &start[i * dim..], &self.bypass);
        });
    }

    fn feed(&self, which: usize, x: &mut [Real], t: usize, w: &mut Work) {
        let Feed { up, down } = &self.feeds[which];
        // A block of frames at a time, so that the wide layer's output stays in the cache.
        let (dim, blocks) = (self.dim, t.div_ceil(FRAMES));
        let (x, desks) = (Shared::new(x), Shared::new(&mut w.desks));
        let one = |i: usize, me: usize, team: &Team| {
            let t = FRAMES.min(t - i * FRAMES);
            // SAFETY: each block has one task, and each thread its desk.
            let (x, desk) = unsafe { (x.part(i * FRAMES * dim, t * dim), &mut desks.part(me, 1)[0]) };
            let wide = room(&mut desk.a, t * up.n);
            up.run(x, t, wide, &mut desk.q, team);
            kern::share(wide, team, kern::swoosh_l);
            down.add(wide, t, x, &mut desk.q, team);
        };
        // Each thread takes whole blocks, or a part of each block if they are few.
        if blocks < 4 {
            (0..blocks).for_each(|i| one(i, 0, &w.team));
        } else {
            w.team.run(blocks, &|i, me| one(i, me, &Team::new(1)));
        }
    }

    /// Prepares the attention's weights.
    fn weights(&self, x: &[Real], t: usize, positions: &[Real], left: usize, past: &mut LayerPast, w: &mut Work) {
        let (heads, all) = (self.heads, self.attend.n);
        let keys = heads * KEY;
        let Work { q, b, c, attention, team, .. } = w;
        self.attend.run(x, t, room(&mut attention.asked, t * all), q, team);
        let new = room(b, t * keys);
        for (to, from) in new.chunks_exact_mut(keys).zip(attention.asked.chunks_exact(all)) {
            to.copy_from_slice(&from[keys..2 * keys]);
        }
        // Each frame's position relative to each source, from the oldest past to the newest frame.
        if !positions.is_empty() {
            past.distances = positions.len() / PE;
            let encoded = room(c, past.distances * heads * POS);
            self.pos.run(positions, past.distances, encoded, q, team);
            past.near.resize(encoded.len(), 0.0);
            for (i, row) in encoded.chunks_exact(heads * POS).enumerate() {
                for (j, v) in row.iter().enumerate() {
                    past.near[j * past.distances + i] = *v;
                }
            }
        }
        let near = &past.near;
        past.key.with(new, keys, left, |key| {
            let s = key.len() / keys;
            let size = s.next_multiple_of(NR) * KEY;
            let packed = Shared::new(room(&mut attention.keys, self.heads * size));
            // SAFETY: each head has one task, here and below.
            team.run(heads, &|h, _| kern::pack_columns(&key[h * KEY..], keys, KEY, s, unsafe { packed.part(h * size, size) }));
            attention.sources = s;
            attention.kept = heads.min(TABLE / (t * s));
        });
        let (s, kept) = (attention.sources, attention.kept);
        let mut table = std::mem::take(&mut attention.table);
        let all = Shared::new(room(&mut table, kept * t * s));
        let blocks = t.div_ceil(FRAMES);
        team.run(kept * blocks, &|i, _| {
            let (h, from) = (i / blocks, i % blocks * FRAMES);
            attention.make(self, near, h, from, unsafe { all.part((h * t + from) * s, FRAMES.min(t - from) * s) });
        });
        attention.table = table;
    }

    /// The gated module that shares the first head's weights.
    fn mix(&self, x: &mut [Real], t: usize, left: usize, past: &mut LayerPast, w: &mut Work) {
        let dim = self.mix_down.k;
        let Work { q, a, b, c, pack: packed, attention, team, desks, .. } = w;
        let s = attention.sources;
        self.mix_up.run(x, t, room(a, t * 3 * dim), q, team);
        let new = room(b, t * dim);
        let (all, from) = (Shared::new(new), &*a);
        // SAFETY: each row has one task.
        each_row(team, t, |i| {
            let (to, from) = (unsafe { all.part(i * dim, dim) }, &from[i * 3 * dim..][..2 * dim]);
            to.copy_from_slice(&from[dim..]);
            kern::zip(to, &from[..dim], |v, gate| v * kern::tanh(gate));
        });
        past.mixed.with(new, dim, left, |v| kern::pack_rows::<NR>(v, dim, s, dim, room(packed, s * dim.next_multiple_of(NR))));
        let mixed = room(c, t * dim);
        let (all, a, packed, attention, near) = (Shared::new(mixed), &*a, &*packed, &*attention, &past.near);
        let desks = Shared::new(desks);
        team.run(t.div_ceil(24), &|i, me| {
            let (from, n) = (i * 24, 24.min(t - i * 24));
            // SAFETY: each row has one task, and each thread its desk.
            let (mixed, desk) = unsafe { (all.part(from * dim, n * dim), &mut desks.part(me, 1)[0]) };
            let rows = attention.rows(self, near, 0, from, n, t, &mut desk.a);
            unsafe { gemm::<NR>(rows, s, n, packed, s, dim, mixed.as_mut_ptr(), dim) };
            for (to, from) in mixed.chunks_exact_mut(dim).zip(a[from * 3 * dim..].chunks_exact(3 * dim)) {
                kern::zip(to, &from[2 * dim..], |v, gate| v * gate);
            }
        });
        self.mix_down.add(mixed, t, x, q, team);
    }

    fn attend(&self, which: usize, x: &mut [Real], t: usize, left: usize, past: &mut LayerPast, w: &mut Work) {
        let Feed { up, down } = &self.values[which];
        let dim = up.n;
        let Work { q, a, b, pack: packed, attention, team, desks, .. } = w;
        let (s, near) = (attention.sources, &past.near);
        let new = room(a, t * dim);
        up.run(x, t, new, q, team);
        let mixed = room(b, t * dim);
        past.values[which].with(new, dim, left, |v| {
            let size = s * NARROW;
            let packed = Shared::new(room(packed, self.heads * size));
            // SAFETY: each head has one task here. Below, each thread has its desk, and each task its part of `mixed`.
            team.run(self.heads, &|h, _| kern::pack_rows::<NARROW>(&v[h * VALUE..], dim, s, VALUE, unsafe { packed.part(h * size, size) }));
            let (mixed, desks, attention) = (Shared::new(mixed), Shared::new(desks), &*attention);
            let blocks = t.div_ceil(FRAMES);
            team.run(self.heads * blocks, &|i, me| {
                let (h, from) = (i / blocks, i % blocks * FRAMES);
                let n = FRAMES.min(t - from);
                let rows = attention.rows(self, near, h, from, n, t, unsafe { &mut desks.part(me, 1)[0].b });
                unsafe { gemm::<NARROW>(rows, s, n, packed.part(h * size, size), s, VALUE, mixed.at(from * dim + h * VALUE), dim) };
            });
        });
        down.add(mixed, t, x, q, team);
    }
}

/// Adds a frame's scores of the sources by their distance: a query times each distance's encoding.
#[inline(never)]
fn nearness(row: &mut [Real], query: &[Real], line: &[Real], distances: usize, from: usize) {
    let s = row.len();
    let of = |d: usize| &line[d * distances + from..][..s];
    let (l0, l1, l2, l3) = (of(0), of(1), of(2), of(3));
    let v = |d: usize| V::splat(query[d]);
    let (q0, q1, q2, q3) = (v(0), v(1), v(2), v(3));
    let mut i = 0;
    while i + W <= s {
        // SAFETY: every slice has `s` numbers.
        unsafe {
            let p = row.as_mut_ptr().add(i);
            let sum = q0.fuse(kern::ld(l0.as_ptr().add(i)), kern::ld(p));
            let sum = q1.fuse(kern::ld(l1.as_ptr().add(i)), sum);
            let sum = q2.fuse(kern::ld(l2.as_ptr().add(i)), sum);
            kern::st(p, q3.fuse(kern::ld(l3.as_ptr().add(i)), sum));
        }
        i += W;
    }
    while i < s {
        row[i] += query[0] * l0[i] + query[1] * l1[i] + query[2] * l2[i] + query[3] * l3[i];
        i += 1;
    }
}

/// Runs `f`, which is quick, for each of `t` rows.
fn each_row(team: &Team, t: usize, f: impl Fn(usize) + Sync) {
    team.run(t.div_ceil(FRAMES), &|i, _| (i * FRAMES..t.min((i + 1) * FRAMES)).for_each(&f));
}

/// x = start + (x - start) * scale
fn skip(x: &mut [Real], start: &[Real], scale: &[Real]) {
    let dim = scale.len();
    for (x, start) in x.chunks_exact_mut(dim).zip(start.chunks_exact(dim)) {
        for i in 0..dim {
            x[i] = start[i] + (x[i] - start[i]) * scale[i];
        }
    }
}

/// BiasNorm: divides by the root mean square of x - bias.
fn normalize(x: &mut [Real], bias: &[Real], gain: f32) {
    let mut all = F::splat(0.0);
    for (x, b) in x.chunks_exact(W).zip(bias.chunks_exact(W)) {
        // SAFETY: both are vectors.
        let d = unsafe { kern::ld(x.as_ptr()) - kern::ld(b.as_ptr()) }.wide();
        all = d.fuse(d, all);
    }
    let mean = kern::sum(&all.to_array()) / x.len() as f32;
    let scale = V::all(gain / mean.sqrt());
    kern::each(x, |v| v * scale);
}

/// The encodings of the distances from -(s - 1) to t - 1.
fn positions(s: usize, t: usize, team: &Team) -> Vec<Real> {
    let mut out = vec![Real::default(); (s + t - 1) * PE];
    let all = Shared::new(&mut out);
    // SAFETY: each row has one task.
    each_row(team, s + t - 1, |i| {
        position(i as f64 - (s as f64 - 1.0), unsafe { all.part(i * PE, PE) });
    });
    out
}

fn position(x: f64, out: &mut [Real]) {
    let root = (PE as f64).sqrt();
    let near = root * ((x.abs() + root).ln() - root.ln());
    let near = if x < 0.0 { -near } else { near };
    let angle = (near / (PE as f64 / (2.0 * std::f64::consts::PI))).atan();
    for j in 0..PE / 2 {
        let a = angle * (j + 1) as f64;
        (out[2 * j], out[2 * j + 1]) = (Real::of(a.cos() as f32), Real::of(a.sin() as f32));
    }
    out[PE - 1] = 1.0; // for bias
}

/// The convolutions that halve the frame rate, on [frames, frequencies, channels].
struct Embed {
    convs: [Patch; 3],
    depth: Vec<Real>,
    depth_bias: Vec<Real>,
    wide: Patch,
    narrow: Patch,
    out: Linear,
    norm: Vec<Real>,
    gain: f32,
}

const CHANNELS: usize = 128;
const PLACES: usize = 19; // that the convolutions leave of a frame's bands
const PART: usize = 16; // frames of the image between the threads' meetings

/// A convolution as a matrix product, by what a patch holds.
struct Patch {
    size: usize,
    k: usize,
    n: usize,
    weights: Kernel,
}

/// The file has the small convolutions in floats.
enum Kernel {
    Float(Vec<Real>, Vec<Real>),
    Small(Linear),
}

impl Patch {
    fn new(f: &File, name: &str, size: usize) -> Patch {
        let key = format!("{}.weight", name);
        if f.find(&key).is_none() {
            let linear = f.linear(name);
            return Patch { size, k: linear.k, n: linear.n, weights: Kernel::Small(linear) };
        }
        let (k, n) = (f.dims(&key)[0], f.dims(&key)[1]);
        let mut packed = vec![Real::default(); k * n.next_multiple_of(NR)];
        pack_rows::<NR>(&f.reals(&key), n, k, n, &mut packed);
        Patch { size, k, n, weights: Kernel::Float(packed, f.reals(&format!("{}.bias", name))) }
    }

    /// Maps `rows` patches to `n` numbers each.
    fn apply(&self, patches: &[Real], rows: usize, out: &mut [Real], q: &mut Vec<linear::Q>, team: &Team) {
        assert!(out.len() >= rows * self.n);
        match &self.weights {
            Kernel::Small(linear) => linear.run(patches, rows, out, q, team),
            Kernel::Float(w, bias) => {
                // SAFETY: the assertion above.
                unsafe { gemm::<NR>(patches, self.k, rows, w, self.k, self.n, out.as_mut_ptr(), self.n) };
                for row in out[..rows * self.n].chunks_exact_mut(self.n) {
                    kern::zip(row, bias, |a, b| a + b);
                }
            }
        }
    }

    /// The first one, over 3 frames and 3 of the `BANDS`, with a zero on either side of them, to 8 channels.
    fn first(&self, x: &[Real], t: usize, team: &Team, desks: &mut [Desk], out: &mut Vec<Real>) -> (usize, usize) {
        const LINE: usize = BANDS + 2;
        let Kernel::Float(w, bias) = &self.weights else { panic!("the first convolution is in floats") };
        assert!((self.k, self.n) == (9, 8));
        let rows = t - 2;
        let (out, desks) = (Shared::new(room(out, rows * BANDS * 8)), Shared::new(desks));
        team.run(rows.div_ceil(4), &|block, me| {
            let n = 4.min(rows - block * 4);
            // SAFETY: each block has one task, and each thread its desk.
            let (out, desk) = unsafe { (out.part(block * 4 * BANDS * 8, n * BANDS * 8), &mut desks.part(me, 1)[0]) };
            let lines = room(&mut desk.a, 3 * LINE);
            for (r, out) in out.chunks_exact_mut(BANDS * 8).enumerate() {
                for (i, to) in lines.chunks_exact_mut(LINE).enumerate() {
                    (to[0], to[LINE - 1]) = (0.0, 0.0);
                    to[1..=BANDS].copy_from_slice(&x[(block * 4 + r + i) * BANDS..][..BANDS]);
                }
                kern::first(lines, w, bias, out);
            }
        });
        (rows, BANDS)
    }

    /// Runs over [t, f, channels] with these strides. Leaves the first `skip` numbers of `out` to the caller.
    #[allow(clippy::too_many_arguments)]
    fn run(&self, x: &[Real], t: usize, f: usize, stride: (usize, usize), team: &Team, desks: &mut [Desk], out: &mut Vec<Real>, skip: usize) -> (usize, usize) {
        let from = self.k / self.size / self.size;
        let (rows, cols) = ((t - self.size) / stride.0 + 1, (f - self.size) / stride.1 + 1);
        let out = &mut room(out, skip + rows * cols * self.n)[skip..];
        let (line, wide) = (self.size * from, f * from);
        let (out, desks) = (Shared::new(out), Shared::new(desks));
        // A few frames at a time, so that their patches stay in the cache.
        team.run(rows.div_ceil(4), &|block, me| {
            let n = 4.min(rows - block * 4);
            // SAFETY: each block has one task, and each thread its desk.
            let (out, desk) = unsafe { (out.part(block * 4 * cols * self.n, n * cols * self.n), &mut desks.part(me, 1)[0]) };
            let source = |r: usize, i: usize| &x[((block * 4 + r) * stride.0 + i) * wide..][..wide];
            let patches = room(&mut desk.a, n * cols * self.k);
            for (r, patches) in patches.chunks_exact_mut(cols * self.k).enumerate() {
                for i in 0..self.size {
                    let lines = source(r, i);
                    for (c, to) in patches.chunks_exact_mut(self.k).enumerate() {
                        to[i * line..][..line].copy_from_slice(&lines[c * stride.1 * from..][..line]);
                    }
                }
            }
            self.apply(patches, n * cols, out, &mut desk.q, &Team::new(1));
        });
        (rows, cols)
    }
}

impl Embed {
    fn new(f: &File) -> Embed {
        let part = |p: &str, size| Patch::new(f, &format!("encoder_embed.{}", p), size);
        Embed {
            convs: [part("conv.0", 3), part("conv.4", 3), part("conv.7", 3)],
            depth: f.reals("encoder_embed.convnext.depthwise_conv.weight"),
            depth_bias: f.reals("encoder_embed.convnext.depthwise_conv.bias"),
            wide: part("convnext.pointwise_conv1", 1),
            narrow: part("convnext.pointwise_conv2", 1),
            out: f.linear("encoder_embed.out"),
            norm: f.reals("encoder_embed.out_norm.bias"),
            gain: (f.reals("encoder_embed.out_norm.log_scale")[0].wide() as f64).exp() as f32,
        }
    }

    /// Gives the number of frames that it writes to `out`. A stream keeps three frames for later.
    fn run(&self, x: &[Real], t: usize, past: &mut Past, streams: bool, w: &mut Work, out: &mut Vec<Real>) -> usize {
        let Work { q, a, b, c, team, desks, .. } = w;
        let row = PLACES * CHANNELS;
        let (t, f) = self.convs[0].first(x, t, team, desks, a);
        kern::share(&mut a[..t * f * 8], team, kern::swoosh_r);
        let (t, f) = self.convs[1].run(a, t, f, (2, 2), team, desks, b, 0);
        kern::share(&mut b[..t * f * 32], team, kern::swoosh_r);
        // The image has room for the stream's past before it.
        let (t, f) = self.convs[2].run(b, t, f, (1, 2), team, desks, a, 3 * row);
        assert!(f == PLACES);
        kern::share(&mut a[3 * row..][..t * row], team, kern::swoosh_r);
        let made = if streams { t - 3 } else { t };
        let kept = if streams { a[made * row..(made + 3) * row].to_vec() } else { Vec::new() };
        let early = if past.0.len() == 3 * row { 0 } else { 3 };
        a[..past.0.len()].copy_from_slice(&past.0);
        assert!(self.depth.len() == 49 * CHANNELS && self.depth_bias.len() == CHANNELS);
        for from in (0..made).step_by(PART) {
            let n = (made - from).min(PART);
            let hidden = room(c, n * row);
            let (image, all, desks) = (&*a, Shared::new(hidden), Shared::new(&mut *desks));
            // So few frames in a task that the wide layer's output stays in the cache.
            team.run(n.div_ceil(4), &|task, me| {
                let (first, n) = (from + task * 4, (n - task * 4).min(4));
                // SAFETY: each frame has one task, and each thread its desk.
                let (hidden, desk) = unsafe { (all.part(task * 4 * row, n * row), &mut desks.part(me, 1)[0]) };
                for (i, o) in hidden.chunks_exact_mut(CHANNELS).enumerate() {
                    let (y, x) = (first + i / PLACES, i % PLACES);
                    // Seven frames by seven frequencies around this place, but for those that aren't there.
                    let (top, bottom) = (early.max(y) - y, 7.min(t + 3 - y));
                    let (left, right) = (3usize.saturating_sub(x), 7.min(PLACES + 3 - x));
                    let near = &image[((y + top) * PLACES + x + left - 3) * CHANNELS..][..((bottom - top - 1) * PLACES + right - left) * CHANNELS];
                    let w = &self.depth[(top * 7 + left) * CHANNELS..];
                    for c in (0..CHANNELS).step_by(8 * W) {
                        // SAFETY: `near` ends with the last input, and the assertion covers the weights.
                        unsafe {
                            let (bias, w) = (self.depth_bias.as_ptr().add(c), w.as_ptr().add(c));
                            kern::taps(bias, near.as_ptr().add(c), row, bottom - top, right - left, w, CHANNELS, 7 * CHANNELS, o.as_mut_ptr().add(c));
                        }
                    }
                }
                let alone = Team::new(1);
                let wide = room(&mut desk.a, n * PLACES * self.wide.n);
                self.wide.apply(hidden, n * PLACES, wide, &mut desk.q, &alone);
                kern::swoosh_l(wide);
                self.narrow.apply(wide, n * PLACES, hidden, &mut desk.q, &alone);
            });
            // Each frame takes the place of the one three before it, which nothing needs any more.
            for i in 0..n {
                let (to, new) = a[(from + i) * row..].split_at_mut(row);
                to.copy_from_slice(&new[2 * row..][..row]);
                kern::zip(to, &hidden[i * row..][..row], |x, y| x + y);
            }
        }
        past.0 = kept;
        let out = room(out, made * self.out.n);
        self.out.run(a, made, out, q, team);
        for row in out.chunks_exact_mut(self.out.n) {
            normalize(row, &self.norm, self.gain);
        }
        made
    }
}

struct Stack {
    layers: Vec<Layer>,
    /// The frames that become one, and their weights.
    factor: usize,
    down: Vec<Real>,
    bypass: Vec<Real>,
}

pub struct Encoder {
    embed: Embed,
    stacks: Vec<Stack>,
    down: Vec<Real>,
    pub modes: Vec<Mode>,
    /// The buffers of runs that ended, but for long ones. The system takes longer to give new memory than to let it be used again.
    spare: Mutex<Vec<Buffers>>,
}

/// The frames that a chunk reads past those that it moves on by.
pub const AHEAD: usize = 13;

/// A way to run the same weights: over a whole recording, or over a stream. Only these differ.
pub struct Mode {
    out: Linear,
    /// The frames of features that a chunk takes and moves on by, or 0 for a whole recording.
    pub chunk: usize,
    left: usize,
}

impl Mode {
    fn new(f: &File, name: &str) -> Mode {
        let c = f.words(&format!("{}config", name));
        Mode { out: f.linear(&format!("{}encoder_proj", name)), chunk: c[1] as usize, left: c[2] as usize }
    }
}

/// The buffers of one run.
#[derive(Default)]
struct Buffers {
    work: Work,
    x: Vec<Real>,
    small: Vec<Real>,
    all: Vec<Real>,
}

/// What a stream keeps between its chunks.
#[derive(Default)]
pub struct State {
    embed: Past,
    /// For each stack, those of its layers.
    layers: Vec<Vec<LayerPast>>,
    team: Arc<Team>,
    /// The encodings of distances, from -(`before` - 1).
    places: Vec<Real>,
    before: usize,
}

/// Weighted sums of as many frames as there are weights, of their first `dim` channels. The last one stands
/// for those that are missing.
fn shrink(x: &[Real], t: usize, full: usize, dim: usize, weights: &[Real], out: &mut Vec<Real>, team: &Team) -> usize {
    let n = weights.len();
    let made = t.div_ceil(n);
    let all = Shared::new(room(out, made * dim));
    each_row(team, made, |i| {
        // SAFETY: each row has one task.
        let to = unsafe { all.part(i * dim, dim) };
        to.fill(0.0);
        for (k, scale) in weights.iter().enumerate() {
            let from = &x[(i * n + k).min(t - 1) * full..][..dim];
            let scale = V::splat(*scale);
            kern::zip(to, from, |a, b| b.fuse(scale, a));
        }
    });
    made
}

impl State {
    pub fn new(team: Arc<Team>) -> State {
        State { team, ..State::default() }
    }
}

impl Encoder {
    pub fn new(f: &File) -> Encoder {
        let c = f.words("config");
        let n = c[0] as usize;
        let mut stacks = Vec::new();
        for s in 0..n {
            let layers = (0..c[3 + s]).map(|l| Layer::new(f, &format!("{}.{}", s, l), c[3 + n + s] as usize)).collect();
            let factor = c[3 + 2 * n + s] as usize;
            let (down, bypass) = if s == 0 {
                (vec![1.0], Vec::new())
            } else {
                (f.reals(&format!("down.{}", s)), f.reals(&format!("encoder.encoders.{}.out_combiner.bypass_scale", s)))
            };
            stacks.push(Stack { layers, factor, down, bypass });
        }
        Encoder {
            embed: Embed::new(f),
            stacks,
            down: f.reals(&format!("down.{}", n)),
            modes: ["", "live."].iter().filter(|m| f.find(&format!("{}config", m)).is_some()).map(|m| Mode::new(f, m)).collect(),
            spare: Mutex::default(),
        }
    }

    /// Encodes `t` frames of 80 features each, a chunk or a whole recording or a part of one. Gives a row for each 40 ms.
    pub fn run(&self, features: &[f32], t: usize, mode: &Mode, state: &mut State) -> Vec<f32> {
        if t < 9 {
            return Vec::new();
        }
        let mut buffers = self.spare.lock().unwrap().pop().unwrap_or_default();
        let out = self.run_in(&mut buffers, features, t, mode, state);
        if t <= SHORT {
            self.spare.lock().unwrap().push(buffers);
        }
        out
    }

    fn run_in(&self, buffers: &mut Buffers, features: &[f32], t: usize, mode: &Mode, state: &mut State) -> Vec<f32> {
        let streams = mode.chunk > 0;
        let State { embed, layers, team, places, before } = state;
        let Buffers { work, x, small, all } = buffers;
        work.team = team.clone();
        work.desks.resize_with(team.threads, Desk::default);
        small.clear();
        small.extend(features.iter().map(|v| Real::of(*v)));
        let t = self.embed.run(small, t, embed, streams, work, x);
        if layers.is_empty() {
            *layers = self.stacks.iter().map(|s| vec![LayerPast::default(); s.layers.len()]).collect();
        }
        // A row has a place for each channel of the widest stack, and a stack changes only its own. So at the end
        // each channel is from the last stack that has it.
        let (full, mut dim) = (mode.out.k, self.embed.out.n);
        let all = room(all, t * full);
        for (to, from) in all.chunks_exact_mut(full).zip(x.chunks_exact(dim)) {
            to[..dim].copy_from_slice(from);
        }
        for (stack, pasts) in self.stacks.iter().zip(layers) {
            let had = std::mem::replace(&mut dim, stack.layers[0].dim);
            if had < dim {
                all.chunks_exact_mut(full).for_each(|row| row[had..dim].fill(0.0));
            }
            let left = mode.left / stack.factor;
            let n = shrink(all, t, full, dim, &stack.down, small, &work.team);
            let y = &mut small[..n * dim];
            let known = pasts[0].key.0.len() / (stack.layers[0].heads * KEY);
            let sources = known.min(left) + n;
            let same = pasts[0].distances == sources + n - 1;
            // The first stack has the most frames, so the others find theirs in its table, and so do later chunks.
            if !same && (sources > *before || *before + n - 1 > places.len() / PE) {
                *before = left + n;
                *places = positions(*before, n, &work.team);
            }
            let table = if same { &[] } else { &places[(*before - sources) * PE..][..(sources + n - 1) * PE] };
            for (layer, past) in stack.layers.iter().zip(pasts) {
                layer.run(y, n, table, left, past, work);
            }
            let (all, y) = (Shared::new(&mut *all), &*y);
            each_row(&work.team, t, |i| {
                // SAFETY: each row has one task.
                let (to, from) = (unsafe { all.part(i * full, dim) }, &y[i / stack.factor * dim..][..dim]);
                if stack.factor == 1 {
                    to.copy_from_slice(from);
                } else {
                    for c in 0..dim {
                        to[c] += (from[c] - to[c]) * stack.bypass[c];
                    }
                }
            });
        }
        let t = shrink(all, t, full, full, &self.down, small, &work.team);
        let mut out = vec![0f32; t * mode.out.n];
        mode.out.run(small, t, &mut out, &mut work.q, &work.team);
        out
    }
}
