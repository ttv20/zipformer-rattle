//! zfr MODEL.zfr [--live] [--beam N] [--threads N] [--tail SECONDS] [--repeat N] [--times] [--phrases FILE] SOUND...
//! zfr --unpack SMALL.zfp MODEL.zfr [BASE]
//!
//! Transcribes WAV files at 16 kHz, or raw little-endian f32 samples in files that end in .f32.
#![cfg_attr(target_feature = "fp16", feature(f16, stdarch_neon_f16))]

mod coder;
mod encoder;
mod engine;
mod fbank;
mod kern;
mod linear;
mod model;
mod phrases;
mod search;
mod team;
mod unpack;

use std::sync::Arc;
use std::time::Instant;

fn sound(path: &str) -> Result<Vec<f32>, String> {
    let d = std::fs::read(path).map_err(|e| format!("{}: {}", path, e))?;
    let float = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    if path.ends_with(".f32") {
        return Ok(d.chunks_exact(4).map(float).collect());
    }
    if d.len() < 12 || &d[..4] != b"RIFF" || &d[8..12] != b"WAVE" {
        return Err(format!("{}: not a WAV file", path));
    }
    let half = |at: usize| u16::from_le_bytes([d[at], d[at + 1]]) as usize;
    let word = |at: usize| half(at) + (half(at + 2) << 16);
    let (mut at, mut kind, mut channels, mut bits) = (12, 0, 1, 0);
    while at + 8 <= d.len() {
        let (id, size, body) = (&d[at..at + 4], word(at + 4), at + 8);
        if id == b"fmt " && body + 16 <= d.len() {
            (kind, channels, bits) = (half(body), half(body + 2).max(1), half(body + 14));
            if kind == 0xFFFE && size >= 26 {
                kind = half(body + 24);
            }
            if word(body + 4) != 16000 {
                return Err(format!("{}: {} Hz, but the model takes 16000 Hz", path, word(body + 4)));
            }
        }
        if id == b"data" {
            let data = &d[body..(body + size).min(d.len())];
            let all: Vec<f32> = match (kind, bits) {
                (1, 16) => data.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect(),
                (3, 32) => data.chunks_exact(4).map(float).collect(),
                _ => return Err(format!("{}: takes only 16-bit or float samples", path)),
            };
            return Ok(all.chunks_exact(channels).map(|c| c.iter().sum::<f32>() / channels as f32).collect());
        }
        at = body + size + size % 2;
    }
    Err(format!("{}: no samples", path))
}

fn number<T: std::str::FromStr>(name: &str, value: Option<String>) -> Result<T, String> {
    value.and_then(|v| v.parse::<T>().ok()).ok_or(format!("{} needs a number", name))
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if (3..=4).contains(&args.len()) && args[0] == "--unpack" {
        return model::unpacked(&args[1], args.get(3).map(|a| a.as_str()), &args[2]);
    }
    let (mut beam, mut threads, mut tail, mut repeat, mut live, mut times) = (4usize, 1usize, None, 1usize, false, false);
    let mut phrases: Option<Arc<phrases::Phrases>> = None;
    let mut files: Vec<String> = Vec::new();
    let mut rest = args.into_iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--beam" => beam = number::<usize>(&a, rest.next())?.max(1),
            "--threads" => threads = number(&a, rest.next())?,
            "--tail" => tail = Some(number::<f32>(&a, rest.next())?),
            "--repeat" => repeat = number::<usize>(&a, rest.next())?.max(1),
            "--live" => live = true,
            "--phrases" => {
                let text = std::fs::read_to_string(rest.next().unwrap_or_default()).map_err(|e| format!("--phrases: {}", e))?;
                phrases = Some(Arc::new(phrases::Phrases::new(text.lines().map(|line| (line, 1.0)))));
            }
            "--times" => times = true,
            _ => files.push(a),
        }
    }
    if files.len() < 2 {
        return Err("usage: zfr MODEL.zfr [--live] [--beam N] [--threads N] [--tail SECONDS] [--repeat N] [--times] [--phrases FILE] SOUND...".to_string());
    }
    let start = Instant::now();
    let engine = engine::Engine::new(model::Bytes::open(&files[0])?, threads)?;
    eprintln!("loaded in {:.0} ms", start.elapsed().as_secs_f64() * 1e3);
    for path in &files[1..] {
        let x = sound(path)?;
        let silence = vec![0f32; (tail.unwrap_or(engine.tail(live)) * 16000.0) as usize];
        let (mut first, mut best) = (0f64, f64::MAX);
        let open = || {
            let mut stream = engine.stream(beam, threads, live);
            stream.search.phrases = phrases.clone();
            stream
        };
        let mut stream = open();
        for n in 0..repeat {
            if n > 0 {
                stream = open();
            }
            let start = Instant::now();
            for part in x.chunks(1600) {
                engine.push(&mut stream, part);
            }
            engine.push(&mut stream, &silence);
            engine.finish(&mut stream);
            let took = start.elapsed().as_secs_f64();
            best = best.min(took);
            if n == 0 {
                first = took;
            }
        }
        let seconds = x.len() as f64 / 16000.0;
        eprintln!("{}: {:.1} s in {:.0} ms, {:.4} of real time, and {:.0} ms the first time", path, seconds, best * 1e3, best / seconds, first * 1e3);
        println!("{}", engine.text(&stream));
        if times {
            for (token, at) in engine.tokens(&stream) {
                println!("{:.2}\t{}", at, token);
            }
        }
    }
    #[cfg(feature = "calibrate")]
    for (at, sums, rows) in linear::SEEN.lock().unwrap().iter() {
        let mean: Vec<u8> = sums.iter().flat_map(|v| (*v / *rows as f32).to_le_bytes()).collect();
        let folder = std::env::var("SEEN").map_err(|e| e.to_string())?;
        std::fs::write(format!("{}/{}", folder, at), &mean).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{}", e);
        std::process::exit(1);
    }
}
