//! A recognizer: samples in, text out. The same calls serve both kinds of models. One that streams
//! decodes as the sound arrives, and the other in parts of up to 20 seconds, the last one at the end.

use crate::encoder::{AHEAD, Encoder, Mode, State};
use crate::fbank::{BANDS, Fbank};
use crate::model::{Bytes, File};
use crate::search::{Search, Transducer};
use crate::team::Team;
use std::sync::Arc;

/// Frames of features, 20 seconds: the most of a whole recording that the encoder takes at once. Longer parts took more
/// time and memory, and lost more sentences where the speakers changed.
const LONG: usize = 2000;
/// Frames on each side of a cut that both parts read, so that neither ends in the middle of what it hears.
const LAP: usize = 200;
/// Frames that make one row of the encoder, and those that its first convolutions need past the last row.
const ROW: usize = 4;
const EDGE: usize = 7;

pub struct Engine {
    pub(crate) encoder: Encoder,
    pub(crate) transducer: Transducer,
    pub(crate) fbank: Fbank,
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub(crate) file: Arc<Bytes>,
}

pub struct Stream {
    /// The samples that later frames still need, which start at sample `base`.
    samples: Vec<f32>,
    base: usize,
    /// The features that no chunk has moved past, and how many frames there have been in all.
    features: Vec<f32>,
    frames: usize,
    /// How many of the rows that those features give are already searched.
    known: usize,
    /// Which of the encoder's modes.
    mode: usize,
    state: State,
    pub(crate) search: Search,
    team: Arc<Team>,
}

/// Where to cut a recording that goes on after these `LONG` frames, as a row of the encoder: at the quietest 0.3 seconds
/// of the last eight before `LAP`.
fn quiet(x: &[f32]) -> usize {
    let last = (LONG - LAP - EDGE) / ROW;
    let loud = |row: usize| x[(row * ROW - 15) * BANDS..][..30 * BANDS].iter().sum::<f32>();
    (last - 200..=last).rev().min_by(|a, b| loud(*a).total_cmp(&loud(*b))).unwrap()
}

impl Engine {
    /// `threads` help to unpack a small file.
    pub fn new(model: Bytes, threads: usize) -> Result<Engine, String> {
        let f = File::new(model, threads)?;
        Ok(Engine { encoder: Encoder::new(&f), transducer: Transducer::new(&f), fbank: Fbank::new(7600.0), file: f.data.clone() })
    }

    /// The mode that streams, or the one that doesn't, or the only one that the file has.
    pub(crate) fn mode(&self, live: bool) -> usize {
        self.encoder.modes.iter().position(|m| (m.chunk > 0) == live).unwrap_or(0)
    }

    fn of(&self, s: &Stream) -> &Mode {
        &self.encoder.modes[s.mode]
    }

    /// The silence, in seconds, that the model needs after the sound.
    pub fn tail(&self, live: bool) -> f32 {
        if self.encoder.modes[self.mode(live)].chunk > 0 { 1.6 } else { 0.5 }
    }

    /// `live` gives text while the sound arrives, if the model has both ways. `threads` share the work
    /// of this stream. The text is the same for any number of them.
    pub fn stream(&self, beam: usize, threads: usize, live: bool) -> Stream {
        let team = Arc::new(Team::new(threads));
        Stream {
            samples: Vec::new(),
            base: 0,
            features: Vec::new(),
            frames: 0,
            known: 0,
            mode: self.mode(live),
            state: State::new(team.clone()),
            search: self.transducer.search(beam, team.clone()),
            team,
        }
    }

    /// Takes samples at 16 kHz, in [-1, 1].
    pub fn push(&self, s: &mut Stream, samples: &[f32]) {
        s.samples.extend_from_slice(samples);
        self.step(s, false);
    }

    /// Ends the sound. A model needs some silence before this to finish the last word.
    pub fn finish(&self, s: &mut Stream) {
        self.step(s, true);
    }

    /// Turns samples into features.
    fn listen(&self, s: &mut Stream, done: bool) {
        let to = Fbank::count(s.base + s.samples.len(), done);
        if to > s.frames {
            self.fbank.run(&s.samples, s.base, s.frames, to, &mut s.features, &s.team);
            s.frames = to;
            let keep = Fbank::start(to).saturating_sub(s.base).min(s.samples.len());
            s.samples.drain(..keep);
            s.base += keep;
        }
    }

    /// For an encoder outside of the engine: ends a whole recording, and gives the features that are left.
    #[cfg(target_arch = "wasm32")]
    pub fn features<'a>(&self, s: &'a mut Stream) -> &'a [f32] {
        self.listen(s, true);
        &s.features
    }

    /// Goes on from the rows that such an encoder made of them.
    #[cfg(target_arch = "wasm32")]
    pub fn search(&self, s: &mut Stream, rows: &[f32]) {
        let team = s.team.clone();
        team.gather(|| self.last(s, rows));
    }

    /// Searches the rows of the last part, but for those that are known.
    fn last(&self, s: &mut Stream, rows: &[f32]) {
        self.transducer.run(&rows[s.known * self.transducer.joiner.k..], &mut s.search);
        s.features.clear();
        s.known = 0;
    }

    fn step(&self, s: &mut Stream, done: bool) {
        let mode = self.of(s);
        let chunk = mode.chunk;
        let team = s.team.clone();
        if chunk == 0 {
            if !done && s.features.len() / BANDS + s.samples.len() / 160 <= LONG {
                return;
            }
            team.gather(|| {
                self.listen(s, done);
                let (mut at, width) = (0, self.transducer.joiner.k);
                while s.features.len() / BANDS - at > LONG {
                    let x = &s.features[at * BANDS..][..LONG * BANDS];
                    let cut = quiet(x);
                    let n = cut * ROW + LAP + EDGE;
                    let rows = self.encoder.run(&x[..n * BANDS], n, mode, &mut s.state);
                    self.transducer.run(&rows[s.known * width..cut * width], &mut s.search);
                    // The encoder joins up to 16 frames, and so the next part starts at a multiple of them.
                    let next = (cut * ROW - LAP) / 16 * 16;
                    s.known = cut - next / ROW;
                    at += next;
                }
                s.features.drain(..at * BANDS);
                if done {
                    let rows = self.encoder.run(&s.features, s.features.len() / BANDS, mode, &mut s.state);
                    self.last(s, &rows);
                }
            });
            return;
        }
        self.listen(s, done);
        // sherpa-onnx waits for one frame more than a chunk reads.
        let reads = chunk + AHEAD;
        while s.features.len() / BANDS > reads {
            team.gather(|| {
                let rows = self.encoder.run(&s.features[..reads * BANDS], reads, mode, &mut s.state);
                self.transducer.run(&rows, &mut s.search);
            });
            s.features.drain(..chunk * BANDS);
        }
    }

    pub fn text(&self, s: &Stream) -> String {
        self.transducer.text(&self.transducer.best(&s.search))
    }

    /// Each token of the text with the time, in seconds, at which it was emitted.
    pub fn tokens(&self, s: &Stream) -> Vec<(String, f32)> {
        self.transducer.best(&s.search).iter().map(|(t, f)| (self.transducer.tokens[*t].clone(), *f as f32 * 0.04)).collect()
    }
}

