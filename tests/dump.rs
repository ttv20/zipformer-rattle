//! dump MODEL.zfr SOUND.f32 OUT [FEATURES]: writes OUT.fbank and OUT.enc, for tests/parity.py. MODE=1 picks
//! the second of the file's modes.
#![allow(dead_code)]
#[path = "../src/coder.rs"]
mod coder;
#[path = "../src/encoder.rs"]
mod encoder;
#[path = "../src/fbank.rs"]
mod fbank;
#[path = "../src/kern.rs"]
mod kern;
#[path = "../src/linear.rs"]
mod linear;
#[path = "../src/model.rs"]
mod model;
#[path = "../src/team.rs"]
mod team;
#[path = "../src/unpack.rs"]
mod unpack;

fn save(path: String, x: &[f32]) {
    let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, &bytes).unwrap();
}

fn floats(path: &String) -> Vec<f32> {
    std::fs::read(path.as_str()).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let x = floats(&a[2]);
    let e = encoder::Encoder::new(&model::File::new(model::Bytes::open(&a[1]).unwrap(), 1).unwrap());
    let mut features = Vec::new();
    fbank::Fbank::new(7600.0).run(&x, 0, 0, fbank::Fbank::count(x.len(), true), &mut features, &team::Team::new(1));
    if let Some(path) = a.get(4) {
        features = floats(path);
    }
    let mode = &e.modes[std::env::var("MODE").map_or(0, |m| m.parse().unwrap())];
    let mut state = encoder::State::new(Default::default());
    let mut rows = Vec::new();
    if mode.chunk == 0 {
        rows = e.run(&features, features.len() / 80, mode, &mut state);
    } else {
        let reads = mode.chunk + encoder::AHEAD;
        let mut at = 0;
        while features.len() / 80 >= at + reads {
            rows.extend(e.run(&features[at * 80..(at + reads) * 80], reads, mode, &mut state));
            at += mode.chunk;
        }
    }
    save(format!("{}.fbank", a[3]), &features);
    save(format!("{}.enc", a[3]), &rows);
}
