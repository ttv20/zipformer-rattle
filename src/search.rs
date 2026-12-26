//! The transducer's decoder and joiner, and the modified beam search of icefall and sherpa-onnx:
//! at most one token for each frame.

use crate::linear::{self, Linear};
use crate::kern::{self, F, W, room};
use crate::model::File;
use crate::phrases::{Follow, Phrases};
use crate::team::Team;
use std::collections::HashMap;
use std::simd::prelude::*;
use std::sync::Arc;

/// The pairs of tokens whose outputs are kept, some 8 MB.
const KNOWN: usize = 4096;
/// With phrases, how many times as many ways to go on are looked at, before the best of them are chosen.
const WIDE: usize = 8;

pub struct Transducer {
    embedding: Vec<f32>,
    /// [dim, 4, 2]: a convolution over two tokens, in groups of four channels
    conv: Vec<f32>,
    decoder: Linear,
    pub(crate) joiner: Linear,
    pub(crate) extra: Option<Extra>,
    pub tokens: Vec<String>,
    unknown: usize,
}

/// The adaptive models emit some frames twice. The second time a mask is added to the logits.
pub(crate) struct Extra {
    first: Vec<f32>,
    first_bias: Vec<f32>,
    second: Vec<f32>,
    second_bias: Vec<f32>,
    level: f32,
    mask: Vec<f32>,
}

/// A token of a hypothesis, after those that came before it.
pub(crate) struct Node {
    pub(crate) before: usize,
    pub(crate) token: u32,
    /// The encoder's row that emitted it, and with `Detail` also the step and how sure the model was of
    /// this token, given that it emitted one: log p(token) - log(1 - p(blank)).
    frame: u32,
    #[allow(dead_code)] // Only the library reads it, here and below.
    pub(crate) step: u32,
    #[allow(dead_code)]
    pub(crate) sure: f32,
}

#[derive(Clone)]
pub(crate) struct Path {
    /// Its last token, in `Search::nodes`, plus 1. 0 is the empty text.
    pub(crate) node: usize,
    last: [i32; 2],
    length: usize,
    hash: u64,
    /// The log probability, without what phrases add
    pub(crate) score: f32,
    follow: Follow,
    /// What the phrases add to the score, at the end of the text
    gain: f32,
}

impl Path {
    /// What tells its text from others.
    pub(crate) fn key(&self) -> (u64, usize) {
        (self.hash, self.length)
    }

    /// What the paths are ranked by at the end. The length only makes up for a sum that is below 0, as it always is
    /// without phrases.
    pub(crate) fn rank(&self) -> f32 {
        let sum = self.score + self.gain;
        sum.max(sum / self.length as f32)
    }
}

/// A path that left the beam, at which step, and the score of the best path there.
#[allow(dead_code)]
pub(crate) struct Fell {
    pub(crate) path: Path,
    pub(crate) step: u32,
    pub(crate) best: f32,
}

/// What a search keeps on request, besides the paths of its beam.
pub(crate) struct Detail {
    /// How far below its step's best path a path may be, to be noted as it leaves the beam.
    pub(crate) gap: f32,
    pub(crate) rows: Vec<f32>,
    /// The row of each step. The second step of a row has the mask.
    pub(crate) steps: Vec<u32>,
    /// The paths that left the beam. A text that left it more than once is here with its highest score.
    pub(crate) fell: HashMap<(u64, usize), Fell>,
    /// For each row of `logits`, the log of its odds of any token but blank, on the scale of the logits.
    any: Vec<f32>,
}

pub struct Search {
    beam: usize,
    /// Whether a step merges the best 2 x `beam` ways to go on, and then keeps `beam` texts. Otherwise it
    /// merges the best `beam`, as icefall does, which may leave fewer texts.
    pub(crate) distinct: bool,
    pub(crate) phrases: Option<Arc<Phrases>>,
    pub(crate) nodes: Vec<Node>,
    pub(crate) paths: Vec<Path>,
    pub(crate) detail: Option<Detail>,
    /// The decoder's output for each pair of tokens so far.
    known: HashMap<[i32; 2], usize>,
    pub(crate) outputs: Vec<f32>,
    frame: u32,
    pub(crate) joined: Vec<f32>,
    /// For each path, which row of `logits` is its own. Paths with the same last two tokens share one.
    lines: Vec<usize>,
    pub(crate) logits: Vec<f32>,
    pub(crate) q: Vec<linear::Q>,
    pub(crate) team: Arc<Team>,
}

/// What the joiner takes: tanh(row + the decoder's output).
pub(crate) fn join(row: &[f32], output: &[f32], to: &mut [f32]) {
    to.copy_from_slice(row);
    kern::zip(to, output, |a, b| kern::tanh(a + b));
}

/// log(e^a + e^b)
pub(crate) fn log_add(a: f32, b: f32) -> f32 {
    let (top, low) = if a > b { (a, b) } else { (b, a) };
    if low == f32::NEG_INFINITY { top } else { top + ((low - top) as f64).exp().ln_1p() as f32 }
}

/// log(sum of e^x)
pub(crate) fn log_sum(x: &[f32]) -> f32 {
    let top = kern::max(x);
    top + (kern::sum_exp(x, top) as f64).ln() as f32
}

fn add(paths: &mut Vec<Path>, path: Path) {
    match paths.iter_mut().find(|o| o.key() == path.key()) {
        Some(same) => same.score = log_add(same.score, path.score),
        None => paths.push(path),
    }
}

/// The best `n`, best first, and those to leave. What is in the middle of a phrase comes besides them, up to `n` more:
/// most of it will turn out to be something else, and must not cost the beam its other paths meanwhile.
fn choose<T>(p: &Phrases, all: Vec<(f32, Follow, T)>, n: usize) -> (Vec<T>, Vec<T>) {
    let mut all: Vec<(f32, f32, T)> = all.into_iter().map(|(score, f, x)| (score + p.gain(&f, true), score + p.gain(&f, false), x)).collect();
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut more = all.split_off(n.min(all.len()));
    let floor = all.last().map_or(f32::INFINITY, |last| last.0);
    more.sort_by(|a, b| b.1.total_cmp(&a.1));
    let some = more.iter().take(n).take_while(|x| x.1 > floor).count();
    let over = more.split_off(some);
    let only = |x: Vec<(f32, f32, T)>| x.into_iter().map(|x| x.2);
    (only(all).chain(only(more)).collect(), only(over).collect())
}

#[cfg(test)]
#[test]
fn chooses() {
    let p = Phrases::new([("דנה פרנק", 1.0)].into_iter());
    let after = |text: &str| { let mut f = Follow::default(); p.follow(&mut f, text); f };
    // The two best stay, and the start of a name comes besides them, if it would be among them.
    let all = |name: f32| vec![(-1.0, after("א"), 'a'), (name, after("דנה"), 'n'), (-3.0, after("ב"), 'b'), (-3.5, after("ג"), 'c')];
    assert_eq!(choose(&p, all(-4.0), 2), (vec!['a', 'b', 'n'], vec!['c']));
    assert_eq!(choose(&p, all(-9.0), 2).0, vec!['a', 'b']);
    // A whole name counts as such.
    assert_eq!(choose(&p, vec![(-1.0, after("א"), 'a'), (-5.0, after("דנה פרנק"), 'n')], 1), (vec!['n'], vec!['a']));
}

impl Search {
    /// The path that goes on from path `at` / `vocab` with token `at` % `vocab`.
    fn extend(&mut self, score: f32, at: usize, vocab: usize, t: &Transducer) -> Path {
        let mut path = self.paths[at / vocab].clone();
        path.score = score;
        let token = at % vocab;
        if let Some(p) = &self.phrases {
            path.follow = t.follow(p, &path, token);
            path.gain = p.gain(&path.follow, true);
        }
        if t.writes(token) {
            let (step, sure) = match &self.detail {
                Some(d) => {
                    let line = self.lines[at / vocab];
                    (d.steps.len() as u32 - 1, self.logits[line * vocab + token] - d.any[line])
                }
                None => (0, 0.0),
            };
            self.nodes.push(Node { before: path.node, token: token as u32, frame: self.frame, step, sure });
            path.node = self.nodes.len();
            path.last = [path.last[1], token as i32];
            path.length += 1;
            path.hash = (path.hash ^ token as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
        }
        path
    }

    /// The tokens up to `node`, in order.
    pub(crate) fn trail(&self, node: usize) -> Vec<&Node> {
        let mut out: Vec<&Node> = std::iter::successors(node.checked_sub(1), |at| self.nodes[*at].before.checked_sub(1)).map(|at| &self.nodes[at]).collect();
        out.reverse();
        out
    }

    /// Asks for `Detail`, before the first row.
    #[allow(dead_code)]
    pub fn detail(&mut self, gap: f32) {
        self.detail = Some(Detail { gap, rows: Vec::new(), steps: Vec::new(), fell: HashMap::new(), any: Vec::new() });
    }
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
            distinct: false,
            phrases: None,
            nodes: Vec::new(),
            paths: vec![Path { node: 0, last: [-1, 0], length: 2, hash: 0, score: 0.0, follow: Follow::default(), gain: 0.0 }],
            detail: None,
            known: HashMap::new(),
            outputs: Vec::new(),
            frame: 0,
            joined: Vec::new(),
            lines: Vec::new(),
            logits: Vec::new(),
            q: Vec::new(),
            team,
        }
    }

    fn writes(&self, token: usize) -> bool {
        token != 0 && token != self.unknown
    }

    /// What a path has of the phrases after one more token.
    fn follow(&self, p: &Phrases, path: &Path, token: usize) -> Follow {
        let mut follow = path.follow;
        if self.writes(token) {
            p.follow(&mut follow, &self.tokens[token]);
        }
        follow
    }

    /// Appends the decoder's output for two tokens, where a token below 0 stands for none.
    pub(crate) fn decode(&self, last: [i32; 2], out: &mut Vec<f32>, q: &mut Vec<linear::Q>) {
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

    /// Where `outputs` has the decoder's output for two tokens.
    pub(crate) fn output(&self, last: [i32; 2], s: &mut Search) -> usize {
        if let Some(at) = s.known.get(&last) {
            return *at;
        }
        let at = s.outputs.len();
        self.decode(last, &mut s.outputs, &mut s.q);
        s.known.insert(last, at);
        at
    }

    /// The logits for pairs of a row and a decoder's output, whose tanh(sum) are in `joined`.
    pub(crate) fn logits(&self, joined: &[f32], masked: bool, out: &mut [f32], q: &mut Vec<linear::Q>, team: &Team) {
        self.joiner.run(joined, joined.len() / self.joiner.k, out, q, team);
        if let (true, Some(e)) = (masked, &self.extra) {
            for line in out.chunks_exact_mut(self.joiner.n) {
                kern::zip(line, &e.mask, |a, b| a + b);
            }
        }
    }

    /// Whether the frame is emitted twice.
    pub(crate) fn twice(&self, e: &Extra, x: &[f32]) -> bool {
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
        if let Some(d) = &mut s.detail {
            d.rows.extend_from_slice(rows);
        }
        for row in rows.chunks_exact(self.joiner.k) {
            self.step(row, false, s);
            if let Some(e) = &self.extra {
                if self.twice(e, row) {
                    self.step(row, true, s);
                }
            }
            s.frame += 1;
        }
    }

    fn step(&self, row: &[f32], masked: bool, s: &mut Search) {
        let (dim, vocab) = (self.joiner.k, self.joiner.n);
        // So that a stream of hours doesn't grow.
        if s.known.len() > KNOWN {
            s.known.clear();
            s.outputs.clear();
        }
        room(&mut s.joined, s.paths.len() * dim);
        s.lines.clear();
        let mut n = 0;
        for p in 0..s.paths.len() {
            let last = s.paths[p].last;
            if let Some(same) = s.paths[..p].iter().position(|o| o.last == last) {
                s.lines.push(s.lines[same]);
                continue;
            }
            let at = self.output(last, s);
            join(row, &s.outputs[at..at + dim], &mut s.joined[n * dim..][..dim]);
            s.lines.push(n);
            n += 1;
        }
        let logits = room(&mut s.logits, n * vocab);
        self.logits(&s.joined[..n * dim], masked, logits, &mut s.q, &s.team);
        if let Some(d) = &mut s.detail {
            d.steps.push(s.frame);
            d.any.clear();
            d.any.extend(logits.chunks_exact(vocab).map(|line| log_sum(&line[1..])));
        }
        let gap = s.detail.as_ref().map(|d| d.gap);
        // The best `keep` ways to go on, best last, and those of the rest that are above `low`. Until they are chosen, their
        // scores have what whole phrases added.
        let merge = if s.distinct { 2 * s.beam } else { s.beam };
        let keep = if s.phrases.is_some() { WIDE * merge } else { merge };
        let mut best: Vec<(f32, usize)> = Vec::with_capacity(keep + 1);
        let mut rest: Vec<(f32, usize)> = Vec::new();
        let most = s.paths.iter().map(|p| p.gain).fold(0.0, f32::max);
        let (mut floor, mut low) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        let all: Vec<(f32, f32)> = logits.chunks_exact(vocab).map(|line| {
            let top = kern::max(line);
            (top, (kern::sum_exp(line, top) as f64).ln() as f32)
        }).collect();
        for (p, line) in s.lines.iter().enumerate() {
            let (line, (top, sum)) = (&logits[line * vocab..][..vocab], all[*line]);
            let shift = s.paths[p].score + s.paths[p].gain - top - sum;
            for (c, chunk) in line.chunks(W).enumerate() {
                // Most lanes are far below what the beam keeps already.
                if chunk.len() == W && !F::from_slice(chunk).simd_gt(F::splat(low - shift)).any() {
                    continue;
                }
                for (i, v) in chunk.iter().enumerate() {
                    let way = (*v + shift, p * vocab + c * W + i);
                    if way.0 > floor || best.len() < keep {
                        let at = best.partition_point(|b| b.0 < way.0);
                        best.insert(at, way);
                        let out = (best.len() > keep).then(|| best.remove(0));
                        if best.len() == keep {
                            floor = best[0].0;
                        }
                        low = gap.map_or(floor, |g| floor.min(best[best.len() - 1].0 - most - g));
                        rest.extend(out.filter(|o| o.0 > low));
                    } else if way.0 > low {
                        rest.push(way);
                    }
                }
            }
        }
        if let Some(p) = &s.phrases {
            best.iter_mut().chain(&mut rest).for_each(|way| way.0 -= s.paths[way.1 / vocab].gain);
            let ways = best.iter().map(|way| (way.0, self.follow(p, &s.paths[way.1 / vocab], way.1 % vocab), *way)).collect();
            let (chosen, over) = choose(p, ways, merge);
            best = chosen;
            best.reverse();
            rest.extend(over);
        }
        let mut paths: Vec<Path> = Vec::with_capacity(best.len());
        for (score, at) in best.iter().rev() {
            add(&mut paths, s.extend(*score, *at, vocab, self));
        }
        let mut fell: Vec<Path> = Vec::new();
        if s.distinct {
            if let Some(p) = &s.phrases {
                (paths, fell) = choose(p, paths.into_iter().map(|path| (path.score, path.follow, path)).collect(), s.beam);
            } else {
                paths.sort_by(|a, b| b.score.total_cmp(&a.score));
                fell = paths.split_off(s.beam.min(paths.len()));
            }
        }
        if let Some(gap) = gap {
            // With phrases, one that left may be the most probable.
            let top = paths.iter().chain(&fell).map(|p| p.score).chain(rest.iter().map(|r| r.0)).fold(f32::NEG_INFINITY, f32::max);
            rest.retain(|r| r.0 >= top - gap);
            rest.sort_by(|a, b| b.0.total_cmp(&a.0));
            fell.retain(|p| p.score >= top - gap);
            for (score, at) in rest {
                let path = s.extend(score, at, vocab, self);
                // Another way to a text that the beam still has isn't an alternative to it.
                if !paths.iter().any(|p| p.key() == path.key()) {
                    add(&mut fell, path);
                }
            }
            if let Some(d) = &mut s.detail {
                let step = d.steps.len() as u32 - 1;
                for path in fell {
                    if d.fell.get(&path.key()).is_none_or(|old| old.path.score < path.score) {
                        d.fell.insert(path.key(), Fell { step, best: top, path });
                    }
                }
            }
        }
        s.paths = paths;
    }

    /// The best path's tokens, each with the frame of 40 ms that emitted it.
    pub fn best(&self, s: &Search) -> Vec<(usize, u32)> {
        let mut top = &s.paths[0];
        for p in &s.paths {
            if p.rank() > top.rank() {
                top = p;
            }
        }
        s.trail(top.node).iter().map(|n| (n.token as usize, n.frame)).collect()
    }

    pub fn text(&self, tokens: &[(usize, u32)]) -> String {
        let mut out = String::new();
        for (t, _) in tokens {
            out.push_str(&self.tokens[*t].replace('\u{2581}', " "));
        }
        out.trim().to_string()
    }
}
