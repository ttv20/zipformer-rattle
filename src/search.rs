//! The transducer's decoder and joiner, and the modified beam search of icefall and sherpa-onnx:
//! at most one token for each frame.

use crate::kern::{self, F, Linear, W, room};
use crate::model::File;
use crate::team::Team;
use std::collections::HashMap;
use std::simd::prelude::*;
use std::sync::Arc;

pub struct Transducer {
    embedding: Vec<f32>,
    /// [dim, 4, 2]: a convolution over two tokens, in groups of four channels
    conv: Vec<f32>,
    decoder: Linear,
    joiner: Linear,
    extra: Option<Extra>,
    pub tokens: Vec<String>,
    unknown: usize,
}

/// The adaptive models emit some frames twice. The second time a mask is added to the logits.
struct Extra {
    first: Vec<f32>,
    first_bias: Vec<f32>,
    second: Vec<f32>,
    second_bias: Vec<f32>,
    level: f32,
    mask: Vec<f32>,
}

/// A token of a hypothesis, after those that came before it.
struct Node {
    before: usize,
    token: u32,
    frame: u32,
}

#[derive(Clone)]
struct Path {
    /// Its last token, in `Search::nodes`, plus 1. 0 is the empty text.
    node: usize,
    last: [i32; 2],
    length: usize,
    hash: u64,
    score: f32,
}

pub struct Search {
    beam: usize,
    nodes: Vec<Node>,
    paths: Vec<Path>,
    /// The decoder's output for each pair of tokens so far.
    known: HashMap<(i32, i32), usize>,
    outputs: Vec<f32>,
    frame: u32,
    joined: Vec<f32>,
    logits: Vec<f32>,
    q: Vec<kern::Q>,
    team: Arc<Team>,
}

/// log(e^a + e^b)
fn log_add(a: f32, b: f32) -> f32 {
    let (top, low) = if a > b { (a, b) } else { (b, a) };
    top + ((low - top) as f64).exp().ln_1p() as f32
}

impl Transducer {
    pub fn new(f: &File) -> Transducer {
        let tokens: Vec<String> = String::from_utf8_lossy(f.bytes("tokens")).split('\n').map(|s| s.to_string()).collect();
        let extra = f.find("extra.mask").is_some().then(|| Extra {
            first: f.floats("extra.w0"),
            first_bias: f.floats("extra.b0"),
            second: f.floats("extra.w1"),
            second_bias: f.floats("extra.b1"),
            level: f.floats("extra.level")[0],
            mask: f.floats("extra.mask"),
        });
        Transducer {
            embedding: f.floats("embedding"),
            conv: f.floats("decoder_conv"),
            decoder: f.linear("decoder_proj"),
            joiner: f.linear("joiner"),
            extra,
            unknown: tokens.iter().position(|t| t == "<unk>").unwrap_or(0),
            tokens,
        }
    }

    pub fn search(&self, beam: usize, team: Arc<Team>) -> Search {
        Search {
            beam,
            nodes: Vec::new(),
            paths: vec![Path { node: 0, last: [-1, 0], length: 2, hash: 0, score: 0.0 }],
            known: HashMap::new(),
            outputs: Vec::new(),
            frame: 0,
            joined: Vec::new(),
            logits: Vec::new(),
            q: Vec::new(),
            team,
        }
    }

    /// Appends the decoder's output for two tokens, where a token below 0 stands for none.
    fn decode(&self, last: [i32; 2], out: &mut Vec<f32>, q: &mut Vec<kern::Q>) {
        let dim = self.decoder.k;
        let mut x = vec![0f32; dim];
        for (t, token) in last.iter().enumerate() {
            if *token < 0 {
                continue;
            }
            let row = &self.embedding[*token as usize * dim..][..dim];
            for c in 0..dim {
                for g in 0..4 {
                    x[c] += row[c / 4 * 4 + g] * self.conv[(c * 4 + g) * 2 + t];
                }
            }
        }
        for v in &mut x {
            *v = v.max(0.0);
        }
        let from = out.len();
        out.resize(from + self.decoder.n, 0.0);
        self.decoder.run(&x, 1, &mut out[from..], q, &Team::new(1));
    }

    /// Whether the frame is emitted twice.
    fn twice(&self, e: &Extra, x: &[f32]) -> bool {
        let hidden = e.first_bias.len();
        let mut h = e.first_bias.clone();
        for (i, v) in x.iter().enumerate() {
            let v = F::splat(v.tanh());
            kern::zip(&mut h, &e.first[i * hidden..][..hidden], |a, b| a + v * b);
        }
        let n = e.second_bias.len();
        let score = e.second_bias[0] + h.iter().enumerate().map(|(i, v)| v.max(0.0) * e.second[i * n]).sum::<f32>();
        score >= e.level
    }

    /// Moves the search over the encoder's rows.
    pub fn run(&self, rows: &[f32], s: &mut Search) {
        for row in rows.chunks_exact(self.joiner.k) {
            self.step(row, None, s);
            if let Some(e) = &self.extra {
                if self.twice(e, row) {
                    self.step(row, Some(&e.mask), s);
                }
            }
            s.frame += 1;
        }
    }

    fn step(&self, row: &[f32], mask: Option<&Vec<f32>>, s: &mut Search) {
        let (dim, vocab, n) = (self.joiner.k, self.joiner.n, s.paths.len());
        let joined = room(&mut s.joined, n * dim);
        for (path, to) in s.paths.iter().zip(joined.chunks_exact_mut(dim)) {
            let key = (path.last[0], path.last[1]);
            let at = match s.known.get(&key) {
                Some(at) => *at,
                None => {
                    let at = s.outputs.len();
                    self.decode(path.last, &mut s.outputs, &mut s.q);
                    s.known.insert(key, at);
                    at
                }
            };
            to.copy_from_slice(row);
            kern::zip(to, &s.outputs[at..at + dim], |a, b| kern::tanh(a + b));
        }
        let logits = room(&mut s.logits, n * vocab);
        self.joiner.run(joined, n, logits, &mut s.q, &s.team);
        // The best `beam` ways to go on, best last.
        let mut best: Vec<(f32, usize)> = Vec::with_capacity(s.beam + 1);
        let mut floor = f32::NEG_INFINITY;
        for (p, line) in logits.chunks_exact_mut(vocab).enumerate() {
            if let Some(mask) = mask {
                kern::zip(line, mask, |a, b| a + b);
            }
            let top = kern::max(line);
            let shift = s.paths[p].score - top - (kern::sum_exp(line, top) as f64).ln() as f32;
            for (c, chunk) in line.chunks(W).enumerate() {
                // Most lanes are far below what the beam keeps already.
                if chunk.len() == W && !F::from_slice(chunk).simd_gt(F::splat(floor - shift)).any() {
                    continue;
                }
                for (i, v) in chunk.iter().enumerate() {
                    let score = *v + shift;
                    if score > floor || best.len() < s.beam {
                        let at = best.partition_point(|b| b.0 < score);
                        best.insert(at, (score, p * vocab + c * W + i));
                        if best.len() > s.beam {
                            best.remove(0);
                        }
                        if best.len() == s.beam {
                            floor = best[0].0;
                        }
                    }
                }
            }
        }
        let mut paths: Vec<Path> = Vec::with_capacity(best.len());
        for (score, at) in best.iter().rev() {
            let mut path = s.paths[at / vocab].clone();
            path.score = *score;
            let token = at % vocab;
            if token != 0 && token != self.unknown {
                s.nodes.push(Node { before: path.node, token: token as u32, frame: s.frame });
                path.node = s.nodes.len();
                path.last = [path.last[1], token as i32];
                path.length += 1;
                path.hash = (path.hash ^ token as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
            }
            match paths.iter_mut().find(|o| o.hash == path.hash && o.length == path.length) {
                Some(same) => same.score = log_add(same.score, path.score),
                None => paths.push(path),
            }
        }
        s.paths = paths;
    }

    /// The best path's tokens, each with the frame of 40 ms that emitted it.
    pub fn best(&self, s: &Search) -> Vec<(usize, u32)> {
        let score = |p: &Path| p.score / p.length as f32;
        let mut top = &s.paths[0];
        for p in &s.paths {
            if score(p) > score(top) {
                top = p;
            }
        }
        let mut out = Vec::new();
        let mut at = top.node;
        while at > 0 {
            let node = &s.nodes[at - 1];
            out.push((node.token as usize, node.frame));
            at = node.before;
        }
        out.reverse();
        out
    }

    pub fn text(&self, tokens: &[(usize, u32)]) -> String {
        let mut out = String::new();
        for (t, _) in tokens {
            out.push_str(&self.tokens[*t].replace('\u{2581}', " "));
        }
        out.trim().to_string()
    }
}
