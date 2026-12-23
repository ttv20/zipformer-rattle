//! The Zipformer2 encoder, for whole recordings and for chunks of a stream.
//!
//! A sequence is a slice of rows, [frames, channels]. In a stream each layer keeps what its
//! attention and convolutions need of the past. A recording is a stream of one chunk.

use crate::linear::{self, Linear};
use crate::fbank::BANDS;
use crate::kern::{self, F, Fuse, NR, W, gemm, pack_rows, room};
use crate::model::File;
use crate::team::{Shared, Team};
use std::sync::Arc;

const KEY: usize = 32; // of a query and a key, for each head
const POS: usize = 4; // of a position's query, for each head
const VALUE: usize = 12; // of a value, for each head
const PE: usize = 48; // of a position's encoding
const FRAMES: usize = 48; // in a block of the feed forward modules
const TABLE: usize = 1 << 24; // numbers of attention weights to keep, those of some 40 seconds

/// The buffers that every layer uses again.
#[derive(Default)]
struct Work {
    q: Vec<linear::Q>,
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    pack: Vec<f32>,
    attention: Attention,
    start: Vec<f32>,
    team: Arc<Team>,
    desks: Vec<Desk>,
}

/// The buffers that a thread's tasks use again.
#[derive(Default)]
struct Desk {
    q: Vec<linear::Q>,
    a: Vec<f32>,
    b: Vec<f32>,
}

/// How much each frame takes of each source, in each head.
#[derive(Default)]
struct Attention {
    sources: usize,
    /// Whether `table` has the weights. Those of a long recording, which grow with the square of its length,
    /// are made again wherever they are used.
    kept: bool,
    /// [frames, heads * (2 * KEY + POS)]: each frame's queries, keys and queries of positions.
    asked: Vec<f32>,
    /// For each head, the keys of all sources, in columns for `gemm`.
    keys: Vec<f32>,
    /// [heads, frames, sources]
    table: Vec<f32>,
}

impl Attention {
    /// The weights of `n` frames from frame `from` in head `h`: out of the table of `t` frames, or made in `room`.
    fn rows<'a>(&'a self, layer: &Layer, near: &[f32], h: usize, from: usize, n: usize, t: usize, to: &'a mut Vec<f32>) -> &'a [f32] {
        let s = self.sources;
        if self.kept {
            return &self.table[(h * t + from) * s..][..n * s];
        }
        let to = room(to, n * s);
        self.make(layer, near, h, from, to);
        to
    }

    /// Makes the weights of the frames from frame `from` in head `h`.
    fn make(&self, layer: &Layer, near: &[f32], h: usize, from: usize, out: &mut [f32]) {
        let (s, all, distances) = (self.sources, layer.attend.n, near.len() / (layer.heads * POS));
        let size = s.next_multiple_of(NR) * KEY;
        let asked = &self.asked[from * all..];
        // SAFETY: `asked` has a row for each of `out`, and `keys` the head's sources.
        unsafe { gemm(&asked[h * KEY..], all, out.len() / s, &self.keys[h * size..][..size], KEY, s, out.as_mut_ptr(), s) };
        let line = &near[h * POS * distances..][..POS * distances];
        for (i, row) in out.chunks_exact_mut(s).enumerate() {
            let query = &asked[i * all + 2 * layer.heads * KEY + h * POS..][..POS];
            // The newest source is as far from the end as this frame is from the start.
            nearness(row, query, line, distances, distances - from - i - s);
            kern::softmax(row);
        }
    }
}

/// The last rows of a sequence, for the next chunk.
#[derive(Default, Clone)]
struct Past(Vec<f32>);

impl Past {
    /// Appends the new rows, gives all of them to `f`, and keeps the last `keep`.
    fn with<T>(&mut self, new: &[f32], dim: usize, keep: usize, f: impl FnOnce(&[f32]) -> T) -> T {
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
    near: Vec<f32>,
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
    causal: Vec<f32>,
    chunk: Vec<f32>,
    both: Vec<f32>,
    bias_causal: Vec<f32>,
    bias_chunk: Vec<f32>,
    bias_both: Vec<f32>,
    /// What is added to the chunk's convolution's scale, 1, near either edge of a chunk.
    left: Vec<f32>,
    right: Vec<f32>,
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
    middle: Vec<f32>,
    bypass: Vec<f32>,
    norm: Vec<f32>,
    gain: f32,
}

fn feed(f: &File, name: &str) -> Feed {
    Feed { up: f.linear(&format!("{}.in_proj", name)), down: f.linear(&format!("{}.out_proj", name)) }
}

impl Conv {
    fn new(f: &File, name: &str) -> Conv {
        let Feed { up, down } = feed(f, name);
        let dim = down.k;
        let part = |p: &str| f.floats(&format!("{}.{}", name, p));
        let chunk = part("depthwise_conv.chunkwise_conv.weight");
        let mut causal = part("depthwise_conv.causal_conv.weight");
        causal.resize(chunk.len(), 0.0);
        let (bias_causal, bias_chunk) = (part("depthwise_conv.causal_conv.bias"), part("depthwise_conv.chunkwise_conv.bias"));
        let add = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(x, y)| x + y).collect() };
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
    fn run(&self, x: &mut [f32], t: usize, past: &mut Past, streams: bool, w: &mut Work) {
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
        let made = room(&mut w.a, t * dim);
        self.down.run(out, t, made, &mut w.q, team);
        kern::zip(&mut x[..t * dim], made, |a, b| a + b);
    }

    /// The convolution's rows of a chunk of `t` from row `from`.
    fn filters(&self, rows: &[f32], from: usize, t: usize, out: &mut [f32]) {
        let (dim, half) = (self.down.k, self.kernel / 2);
        let mut scale = vec![0f32; dim];
        let mut row = vec![0f32; dim];
        for (i, o) in out.chunks_exact_mut(dim).enumerate() {
            let i = from + i;
            let near = &rows[i * dim..];
            if i >= self.kernel && i + self.kernel < t {
                filter(near, &self.both, &self.bias_both, self.kernel, o);
                continue;
            }
            // The causal kernel sees the past, but the chunk's sees zeros there.
            filter(near, &self.causal, &self.bias_causal, half + 1, o);
            let hidden = half.saturating_sub(i);
            filter(&near[hidden * dim..], &self.chunk[hidden * dim..], &self.bias_chunk, self.kernel - hidden, &mut row);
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
fn filter(x: &[f32], w: &[f32], bias: &[f32], n: usize, out: &mut [f32]) {
    let dim = out.len();
    assert!(dim % (8 * W) == 0 && x.len() >= n * dim && w.len() >= n * dim && bias.len() >= dim);
    for c in (0..dim).step_by(8 * W) {
        // SAFETY: the assertion covers `n` rows of `dim` numbers, and c + 8 W <= dim.
        unsafe { kern::taps(bias.as_ptr().add(c), x.as_ptr().add(c), 0, 1, n, w.as_ptr().add(c), dim, out.as_mut_ptr().add(c)) }
    }
}

impl Layer {
    fn new(f: &File, name: &str, heads: usize) -> Layer {
        let part = |p: &str| format!("{}.{}", name, p);
        let norm = f.floats(&part("norm.bias"));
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
            middle: f.floats(&part("bypass_mid.bypass_scale")),
            bypass: f.floats(&part("bypass.bypass_scale")),
            gain: (f.floats(&part("norm.log_scale"))[0] as f64).exp() as f32,
            norm,
        }
    }

    /// Runs `t` frames through the layer, where `left` frames of the past may attend. `positions` is
    /// empty if the last chunk had as many.
    fn run(&self, x: &mut [f32], t: usize, positions: &[f32], left: usize, past: &mut LayerPast, w: &mut Work) {
        let dim = self.dim;
        room(&mut w.start, t * dim).copy_from_slice(x);
        self.weights(x, t, positions, left, past, w);
        self.feed(0, x, t, w);
        self.mix(x, t, left, past, w);
        self.attend(0, x, t, left, past, w);
        self.convs[0].run(x, t, &mut past.convs[0], left > 0, w);
        self.feed(1, x, t, w);
        skip(x, &w.start, &self.middle);
        self.attend(1, x, t, left, past, w);
        self.convs[1].run(x, t, &mut past.convs[1], left > 0, w);
        self.feed(2, x, t, w);
        for row in x.chunks_exact_mut(dim) {
            normalize(row, &self.norm, self.gain);
        }
        skip(x, &w.start, &self.bypass);
    }

    fn feed(&self, which: usize, x: &mut [f32], t: usize, w: &mut Work) {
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
            let made = room(&mut desk.b, t * dim);
            down.run(wide, t, made, &mut desk.q, team);
            kern::zip(x, made, |a, b| a + b);
        };
        // Each thread takes whole blocks, or a part of each block if they are few.
        if blocks < 4 {
            (0..blocks).for_each(|i| one(i, 0, &w.team));
        } else {
            w.team.run(blocks, &|i, me| one(i, me, &Team::new(1)));
        }
    }

    /// Prepares the attention's weights.
    fn weights(&self, x: &[f32], t: usize, positions: &[f32], left: usize, past: &mut LayerPast, w: &mut Work) {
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
            attention.kept = heads * t * s <= TABLE;
        });
        if attention.kept {
            let size = t * attention.sources;
            let mut table = std::mem::take(&mut attention.table);
            let all = Shared::new(room(&mut table, heads * size));
            team.run(heads, &|h, _| attention.make(self, near, h, 0, unsafe { all.part(h * size, size) }));
            attention.table = table;
        }
    }

    /// The gated module that shares the first head's weights.
    fn mix(&self, x: &mut [f32], t: usize, left: usize, past: &mut LayerPast, w: &mut Work) {
        let dim = self.mix_down.k;
        let Work { q, a, b, c, pack: packed, attention, team, desks, .. } = w;
        let s = attention.sources;
        self.mix_up.run(x, t, room(a, t * 3 * dim), q, team);
        let new = room(b, t * dim);
        for (to, from) in new.chunks_exact_mut(dim).zip(a.chunks_exact(3 * dim)) {
            to.copy_from_slice(&from[dim..2 * dim]);
            kern::zip(to, &from[..dim], |v, gate| v * kern::tanh(gate));
        }
        past.mixed.with(new, dim, left, |v| kern::pack_rows(v, dim, s, dim, packed));
        let mixed = room(c, t * dim);
        let (all, a, packed, attention, near) = (Shared::new(mixed), &*a, &*packed, &*attention, &past.near);
        let desks = Shared::new(desks);
        team.run(t.div_ceil(24), &|i, me| {
            let (from, n) = (i * 24, 24.min(t - i * 24));
            // SAFETY: each row has one task, and each thread its desk.
            let (mixed, desk) = unsafe { (all.part(from * dim, n * dim), &mut desks.part(me, 1)[0]) };
            let rows = attention.rows(self, near, 0, from, n, t, &mut desk.a);
            unsafe { gemm(rows, s, n, packed, s, dim, mixed.as_mut_ptr(), dim) };
            for (to, from) in mixed.chunks_exact_mut(dim).zip(a[from * 3 * dim..].chunks_exact(3 * dim)) {
                kern::zip(to, &from[2 * dim..], |v, gate| v * gate);
            }
        });
        let made = room(b, t * self.dim);
        self.mix_down.run(mixed, t, made, q, team);
        kern::zip(x, made, |a, b| a + b);
    }

    fn attend(&self, which: usize, x: &mut [f32], t: usize, left: usize, past: &mut LayerPast, w: &mut Work) {
        let Feed { up, down } = &self.values[which];
        let dim = up.n;
        let Work { q, a, b, attention, team, desks, .. } = w;
        let (s, near) = (attention.sources, &past.near);
        // A long recording's weights are made for a block of frames at a time.
        let block = if attention.kept { t } else { FRAMES };
        let new = room(a, t * dim);
        up.run(x, t, new, q, team);
        let mixed = room(b, t * dim);
        past.values[which].with(new, dim, left, |v| {
            let (mixed, desks, attention) = (Shared::new(mixed), Shared::new(desks), &*attention);
            team.run(self.heads, &|h, me| {
                // SAFETY: each thread has its desk, and each head its columns of `mixed`.
                let desk = unsafe { &mut desks.part(me, 1)[0] };
                kern::pack_rows(&v[h * VALUE..], dim, s, VALUE, &mut desk.a);
                for from in (0..t).step_by(block) {
                    let n = block.min(t - from);
                    let rows = attention.rows(self, near, h, from, n, t, &mut desk.b);
                    unsafe { gemm(rows, s, n, &desk.a, s, VALUE, mixed.at(from * dim + h * VALUE), dim) };
                }
            });
        });
        let made = room(a, t * self.dim);
        down.run(mixed, t, made, q, team);
        kern::zip(x, made, |a, b| a + b);
    }
}

/// Adds a frame's scores of the sources by their distance: a query times each distance's encoding.
#[inline(never)]
fn nearness(row: &mut [f32], query: &[f32], line: &[f32], distances: usize, from: usize) {
    let s = row.len();
    let of = |d: usize| &line[d * distances + from..][..s];
    let (l0, l1, l2, l3) = (of(0), of(1), of(2), of(3));
    let v = |d: usize| F::splat(query[d]);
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

/// x = start + (x - start) * scale
fn skip(x: &mut [f32], start: &[f32], scale: &[f32]) {
    let dim = scale.len();
    for (x, start) in x.chunks_exact_mut(dim).zip(start.chunks_exact(dim)) {
        for i in 0..dim {
            x[i] = start[i] + (x[i] - start[i]) * scale[i];
        }
    }
}

/// BiasNorm: divides by the root mean square of x - bias.
fn normalize(x: &mut [f32], bias: &[f32], gain: f32) {
    let mut all = F::splat(0.0);
    for (x, b) in x.chunks_exact(W).zip(bias.chunks_exact(W)) {
        let d = F::from_slice(x) - F::from_slice(b);
        all = d.fuse(d, all);
    }
    let mean = kern::sum(&all.to_array()) / x.len() as f32;
    let scale = F::splat(gain / mean.sqrt());
    kern::each(x, |v| v * scale);
}

/// The encodings of the distances from -(s - 1) to t - 1.
fn positions(s: usize, t: usize) -> Vec<f32> {
    let root = (PE as f64).sqrt();
    let mut out = Vec::with_capacity((s + t - 1) * PE);
    for i in 0..s + t - 1 {
        let x = i as f64 - (s as f64 - 1.0);
        let near = root * ((x.abs() + root).ln() - root.ln());
        let near = if x < 0.0 { -near } else { near };
        let angle = (near / (PE as f64 / (2.0 * std::f64::consts::PI))).atan();
        for j in 0..PE / 2 {
            let a = angle * (j + 1) as f64;
            out.push(a.cos() as f32);
            out.push(a.sin() as f32);
        }
        let last = out.len() - 1;
        out[last] = 1.0; // for bias
    }
    out
}

/// The convolutions that halve the frame rate, on [frames, frequencies, channels].
struct Embed {
    convs: [Patch; 3],
    depth: Vec<f32>,
    depth_bias: Vec<f32>,
    wide: Patch,
    narrow: Patch,
    out: Linear,
    norm: Vec<f32>,
    gain: f32,
}

const CHANNELS: usize = 128;
const PLACES: usize = 19; // that the convolutions leave of a frame's bands
const PART: usize = 16; // frames of the image at a time

/// A convolution as a matrix product, by what a patch holds.
struct Patch {
    size: usize,
    k: usize,
    n: usize,
    weights: Kernel,
}

/// The file has the small convolutions in floats.
enum Kernel {
    Float(Vec<f32>, Vec<f32>),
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
        let mut packed = Vec::new();
        pack_rows(&f.floats(&key), n, k, n, &mut packed);
        Patch { size, k, n, weights: Kernel::Float(packed, f.floats(&format!("{}.bias", name))) }
    }

    /// Maps `rows` patches to `n` numbers each.
    fn apply(&self, patches: &[f32], rows: usize, out: &mut [f32], q: &mut Vec<linear::Q>, team: &Team) {
        assert!(out.len() >= rows * self.n);
        match &self.weights {
            Kernel::Small(linear) => linear.run(patches, rows, out, q, team),
            Kernel::Float(w, bias) => {
                // SAFETY: the assertion above.
                unsafe { gemm(patches, self.k, rows, w, self.k, self.n, out.as_mut_ptr(), self.n) };
                for row in out[..rows * self.n].chunks_exact_mut(self.n) {
                    kern::zip(row, bias, |a, b| a + b);
                }
            }
        }
    }

    /// Runs over [t, f, channels] with these strides and `pad` zero frequencies on either side.
    fn run(&self, x: &[f32], t: usize, f: usize, stride: (usize, usize), pad: usize, team: &Team, desks: &mut [Desk], out: &mut Vec<f32>) -> (usize, usize) {
        let from = self.k / self.size / self.size;
        let (rows, cols) = ((t - self.size) / stride.0 + 1, (f + 2 * pad - self.size) / stride.1 + 1);
        let out = room(out, rows * cols * self.n);
        let line = self.size * from;
        let wide = (f + 2 * pad) * from;
        let padded = |r: usize| {
            let mut lines = vec![0f32; wide * self.size];
            for (i, to) in lines.chunks_exact_mut(wide).enumerate() {
                to[pad * from..][..f * from].copy_from_slice(&x[(r * stride.0 + i) * f * from..][..f * from]);
            }
            lines
        };
        if let (Kernel::Float(w, bias), 1, 3, 8) = (&self.weights, from, self.size, self.n) {
            for (r, out) in out.chunks_exact_mut(cols * 8).enumerate() {
                kern::first(&padded(r), w, bias, stride.1, out);
            }
            return (rows, cols);
        }
        // A few frames at a time, so that their patches stay in the cache.
        let (out, desks) = (Shared::new(out), Shared::new(desks));
        team.run(rows.div_ceil(4), &|block, me| {
            let n = 4.min(rows - block * 4) * cols;
            // SAFETY: each block has one task, and each thread its desk.
            let (out, desk) = unsafe { (out.part(block * 4 * cols * self.n, n * self.n), &mut desks.part(me, 1)[0]) };
            let patches = room(&mut desk.a, n * self.k);
            for (r, patches) in patches.chunks_exact_mut(cols * self.k).enumerate() {
                let padded = padded(block * 4 + r);
                for (c, to) in patches.chunks_exact_mut(self.k).enumerate() {
                    for i in 0..self.size {
                        to[i * line..][..line].copy_from_slice(&padded[i * wide + c * stride.1 * from..][..line]);
                    }
                }
            }
            self.apply(patches, n, out, &mut desk.q, &Team::new(1));
        });
        (rows, cols)
    }
}

impl Embed {
    fn new(f: &File) -> Embed {
        let part = |p: &str, size| Patch::new(f, &format!("encoder_embed.{}", p), size);
        Embed {
            convs: [part("conv.0", 3), part("conv.4", 3), part("conv.7", 3)],
            depth: f.floats("encoder_embed.convnext.depthwise_conv.weight"),
            depth_bias: f.floats("encoder_embed.convnext.depthwise_conv.bias"),
            wide: part("convnext.pointwise_conv1", 1),
            narrow: part("convnext.pointwise_conv2", 1),
            out: f.linear("encoder_embed.out"),
            norm: f.floats("encoder_embed.out_norm.bias"),
            gain: (f.floats("encoder_embed.out_norm.log_scale")[0] as f64).exp() as f32,
        }
    }

    /// Gives the number of frames that it writes to `out`. A stream keeps three frames for later.
    fn run(&self, x: &[f32], t: usize, past: &mut Past, streams: bool, w: &mut Work, out: &mut Vec<f32>) -> usize {
        let Work { q, a, b, c, pack: wide, team, desks, .. } = w;
        let (t, f) = self.convs[0].run(x, t, BANDS, (1, 1), 1, team, desks, a);
        kern::share(&mut a[..t * f * 8], team, kern::swoosh_r);
        let (t, f) = self.convs[1].run(a, t, f, (2, 2), 0, team, desks, b);
        kern::share(&mut b[..t * f * 32], team, kern::swoosh_r);
        let (t, f) = self.convs[2].run(b, t, f, (1, 2), 0, team, desks, a);
        assert!(f == PLACES);
        let row = PLACES * CHANNELS;
        kern::share(&mut a[..t * row], team, kern::swoosh_r);
        let line = (PLACES + 6) * CHANNELS;
        let made = if streams { t - 3 } else { t };
        let kept = if streams { a[(made - 3) * row..made * row].to_vec() } else { Vec::new() };
        // Some frames at a time, with three around them: the stream's past, or zeros, like the three
        // frequencies on either side. Each frame's own row in `a` changes only after its last use here.
        let image = room(b, (PART + 6) * line);
        image.fill(0.0);
        let place = |y: usize| y * line + 3 * CHANNELS;
        if past.0.len() == 3 * row {
            for y in 0..3 {
                image[place(y)..][..row].copy_from_slice(&past.0[y * row..][..row]);
            }
        }
        for y in 0..t.min(3) {
            image[place(3 + y)..][..row].copy_from_slice(&a[y * row..][..row]);
        }
        for from in (0..made).step_by(4) {
            let y = from % PART;
            if y == 0 {
                if from > 0 {
                    image.copy_within(PART * line.., 0);
                }
                for i in 0..PART {
                    let to = &mut image[place(6 + i)..][..row];
                    match a[..t * row].chunks_exact(row).nth(from + 3 + i) {
                        Some(new) => to.copy_from_slice(new),
                        None => to.fill(0.0),
                    }
                }
            }
            // So few that the wide layer's output stays in the cache.
            let n = (made - from).min(4);
            let hidden = room(c, n * row);
            let (made, image) = (Shared::new(hidden), &*image);
            team.run(n * PLACES, &|i, _| {
                // SAFETY: each place has one task.
                let o = unsafe { made.part(i * CHANNELS, CHANNELS) };
                let near = &image[(y + i / PLACES) * line + i % PLACES * CHANNELS..][..6 * line + 7 * CHANNELS];
                assert!(self.depth.len() == 49 * CHANNELS && self.depth_bias.len() == CHANNELS);
                for c in (0..CHANNELS).step_by(8 * W) {
                    // SAFETY: `near` has seven rows of seven frequencies, and the assertion covers the rest.
                    unsafe {
                        let (bias, w) = (self.depth_bias.as_ptr().add(c), self.depth.as_ptr().add(c));
                        kern::taps(bias, near.as_ptr().add(c), line, 7, 7, w, CHANNELS, o.as_mut_ptr().add(c));
                    }
                }
            });
            let wide = room(wide, n * PLACES * self.wide.n);
            self.wide.apply(hidden, n * PLACES, wide, q, team);
            kern::share(wide, team, kern::swoosh_l);
            self.narrow.apply(wide, n * PLACES, hidden, q, team);
            kern::zip(&mut a[from * row..][..n * row], hidden, |x, y| x + y);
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
    down: Vec<f32>,
    bypass: Vec<f32>,
}

pub struct Encoder {
    embed: Embed,
    stacks: Vec<Stack>,
    down: Vec<f32>,
    pub modes: Vec<Mode>,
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

/// What a stream keeps between its chunks, with the buffers.
#[derive(Default)]
pub struct State {
    embed: Past,
    /// For each stack, those of its layers.
    layers: Vec<Vec<LayerPast>>,
    work: Work,
    x: Vec<f32>,
    small: Vec<f32>,
}

/// Weighted sums of `n` frames. The last one stands for those that are missing.
fn shrink(x: &[f32], t: usize, dim: usize, weights: &[f32], out: &mut Vec<f32>) -> usize {
    let n = weights.len();
    let made = t.div_ceil(n);
    for (i, to) in room(out, made * dim).chunks_exact_mut(dim).enumerate() {
        to.fill(0.0);
        for (k, scale) in weights.iter().enumerate() {
            let from = &x[(i * n + k).min(t - 1) * dim..][..dim];
            let scale = F::splat(*scale);
            kern::zip(to, from, |a, b| b.fuse(scale, a));
        }
    }
    made
}

impl State {
    pub fn new(team: Arc<Team>) -> State {
        let desks = (0..team.threads).map(|_| Desk::default()).collect();
        State { work: Work { team, desks, ..Work::default() }, ..State::default() }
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
                (Vec::new(), Vec::new())
            } else {
                (f.floats(&format!("down.{}", s)), f.floats(&format!("encoder.encoders.{}.out_combiner.bypass_scale", s)))
            };
            stacks.push(Stack { layers, factor, down, bypass });
        }
        Encoder {
            embed: Embed::new(f),
            stacks,
            down: f.floats(&format!("down.{}", n)),
            modes: ["", "live."].iter().filter(|m| f.find(&format!("{}config", m)).is_some()).map(|m| Mode::new(f, m)).collect(),
        }
    }

    /// Encodes `t` frames of 80 features each, a chunk or a whole recording. Gives a row for each 40 ms.
    pub fn run(&self, features: &[f32], t: usize, mode: &Mode, state: &mut State) -> Vec<f32> {
        let streams = mode.chunk > 0;
        let State { embed, layers, work, x, small } = state;
        if t < 9 {
            return Vec::new();
        }
        let t = self.embed.run(features, t, embed, streams, work, x);
        if layers.is_empty() {
            *layers = self.stacks.iter().map(|s| vec![LayerPast::default(); s.layers.len()]).collect();
        }
        let mut dim = self.embed.out.n;
        // The widest stack's channels, each from the last stack that has it.
        let full = mode.out.k;
        let mut joined = vec![0f32; t * full];
        for ((i, stack), pasts) in self.stacks.iter().enumerate().zip(layers) {
            let wide = stack.layers[0].dim;
            if wide != dim {
                let mut fit = vec![0f32; t * wide];
                let same = wide.min(dim);
                for (to, from) in fit.chunks_exact_mut(wide).zip(x.chunks_exact(dim)) {
                    to[..same].copy_from_slice(&from[..same]);
                }
                *x = fit;
                dim = wide;
            }
            let left = mode.left / stack.factor;
            let shrunk = stack.factor > 1;
            let n = if shrunk { shrink(x, t, dim, &stack.down, small) } else { t };
            let y = if shrunk { &mut small[..n * dim] } else { &mut x[..n * dim] };
            let known = pasts[0].key.0.len() / (stack.layers[0].heads * KEY);
            let sources = known.min(left) + n;
            let same = pasts[0].distances == sources + n - 1;
            let table = if same { Vec::new() } else { positions(sources, n) };
            for (layer, past) in stack.layers.iter().zip(pasts) {
                layer.run(y, n, &table, left, past, work);
            }
            if shrunk {
                for (y, to) in x[..t * dim].chunks_exact_mut(dim).enumerate() {
                    let from = &small[y / stack.factor * dim..][..dim];
                    for c in 0..dim {
                        to[c] += (from[c] - to[c]) * stack.bypass[c];
                    }
                }
            }
            if self.stacks[i + 1..].iter().all(|later| later.layers[0].dim < dim) {
                for (to, from) in joined.chunks_exact_mut(full).zip(x.chunks_exact(dim)) {
                    to[..dim].copy_from_slice(from);
                }
            }
        }
        let t = shrink(&joined, t, full, &self.down, small);
        let mut out = vec![0f32; t * mode.out.n];
        mode.out.run(small, t, &mut out, &mut work.q, &work.team);
        out
    }
}
