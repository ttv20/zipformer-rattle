//! Turns the small file of tools/shrink.py into the one that the engine runs from.
//!
//! b"ZFP1", u32 size of the table, u64 size of the whole file, the table of that file (which starts with
//! b"ZFR2"), and for each of its tensors u8 how it is kept, u32 where, u32 how many bytes. It is kept
//!     0  as it is
//!     1  as 16-bit floats
//!     2  as codes: f32 step, i16 lowest code, u16 codes, u16 how often each comes in 4096, u32 size of
//!        each `CHUNK`, and the chunks. A code times the step is the number. A matrix has the codes alone.
//!     3  as one f32, for all of its places
//!     4  not at all: the sums of the matrix's columns
//!     5  as codes that go by what another model, the base, has in the same place of a matrix of this name:
//!        u32 Adler-32 of the base's sums for it, i16 lowest code, u8 tables - 1, and for each table u8 which
//!        code of the base it is for, u8 its first code, u8 how many, u16 how often each comes in 4096; then
//!        the chunks as above. What pads the last one is from the first table.
//! and at the end the 12 bytes that `model::intact` reads, here for all that is before them.

use crate::linear::PANEL;
use crate::model::{Tensor, adler, table, word};
use crate::team::{Shared, Team};

/// The codes that one part of the stream holds, for the threads to share.
const CHUNK: usize = 1 << 16;
/// The states that take turns, so that the processor works on all of them at once.
const LANES: usize = 8;

fn half(d: &[u8], at: usize) -> u32 {
    u16::from_le_bytes([d[at], d[at + 1]]) as u32
}

fn float(d: &[u8], at: usize) -> f32 {
    f32::from_bits(word(d, at) as u32)
}

/// A range coder with tables (rANS). `of` tells which table a place takes. Gives `put` each code's place and number.
#[inline(always)]
fn decode(d: &[u8], codes: &[u32], n: usize, of: impl Fn(usize) -> usize, mut put: impl FnMut(usize, u32)) {
    let mut x = [0u32; LANES];
    for (i, x) in x.iter_mut().enumerate() {
        *x = word(d, 4 * i) as u32;
    }
    let mut at = 4 * LANES;
    let mut i = 0;
    while i < n {
        for (lane, x) in x.iter_mut().enumerate() {
            let table = if i + lane < n { of(i + lane) } else { 0 };
            let e = codes[table * 4096 + (*x & 4095) as usize];
            let next = ((e >> 12) & 4095).wrapping_mul(*x >> 12).wrapping_add(e & 4095);
            if i + lane < n {
                put(i + lane, e >> 24);
            }
            // A file that was cut gives wrong numbers here, and its size gave it away before.
            *x = if next < 1 << 16 && at + 2 <= d.len() {
                at += 2;
                next << 16 | half(d, at - 2)
            } else {
                next
            };
        }
        i += LANES;
    }
}

/// Appends the table of one distribution, of codes from `first`, and gives where its numbers end. They start at `at`.
fn shares(d: &[u8], at: usize, first: usize, count: usize, all: &mut Vec<u32>) -> usize {
    for code in 0..count {
        let often = half(d, at + 2 * code);
        all.extend((0..often).map(|i| ((first + code) as u32) << 24 | often << 12 | i));
    }
    at + 2 * count
}

/// `base` is the model that a file with codes of kind 5 was made from, as a .zfr file.
pub fn unpack(d: &[u8], base: Option<&[u8]>, threads: usize) -> Result<Vec<u8>, String> {
    let cut = || "the model is cut short".to_string();
    if d.len() < 1 << 16 {
        return Err(cut());
    }
    let (head, size) = (word(d, 4), word(d, 8));
    if 16 + head > d.len() || head > size {
        return Err(cut());
    }
    let mut out = vec![0u8; size];
    out[..head].copy_from_slice(&d[16..16 + head]);
    let tensors = table(&out)?;
    let mut parts: Vec<(&Tensor, u8, &[u8])> = Vec::new();
    for (i, t) in tensors.iter().enumerate() {
        let at = 16 + head + 9 * i;
        if at + 9 > d.len() || word(d, at + 1) + word(d, at + 5) > d.len() {
            return Err(cut());
        }
        parts.push((t, d[at], &d[word(d, at + 1)..][..word(d, at + 5)]));
    }
    let known = base.map_or(Ok(Vec::new()), table)?;
    // For each tensor that has codes: each code's share of 4096, by table, and the table for each code of the base,
    // with the base's codes. And the tasks: tensor, chunk, codes, bytes.
    let mut codes: Vec<(Vec<u32>, [u8; 256], &[u8])> = Vec::new();
    let mut tasks: Vec<(usize, usize, usize, &[u8])> = Vec::new();
    for (i, (t, how, from)) in parts.iter().enumerate() {
        let to = &mut out[t.at..t.at + t.size];
        match how {
            0 => to.copy_from_slice(from),
            1 => {
                for (to, i) in to.chunks_exact_mut(4).zip((0..from.len()).step_by(2)) {
                    let h = half(from, i);
                    let v = f32::from_bits((h & 0x7FFF) << 13) * f32::from_bits(0x7780_0000);
                    to.copy_from_slice(&(if h >> 15 == 1 { -v } else { v }).to_le_bytes());
                }
            }
            2 | 5 => {
                let (mut all, mut which, mut other): (Vec<u32>, [u8; 256], &[u8]) = (Vec::new(), [0; 256], &[]);
                let sizes = if *how == 2 {
                    shares(from, 8, 0, half(from, 6) as usize, &mut all)
                } else {
                    let of = |name: &str| known.iter().find(|b| b.name == name).map(|b| &base.unwrap()[b.at..b.at + b.size]);
                    let sums = t.name.strip_suffix("w").and_then(|name| of(&format!("{}sums", name)));
                    other = match (of(&t.name), sums) {
                        (Some(w), Some(sums)) if w.len() == t.size && adler(sums) as usize == word(from, 0) => w,
                        _ => return Err("this small file needs the model that it was made from".to_string()),
                    };
                    let mut at = 7;
                    for table in 0..=from[6] {
                        which[from[at] as usize] = table;
                        at = shares(from, at + 3, from[at + 1] as usize, from[at + 2] as usize, &mut all);
                    }
                    at
                };
                if all.len() != 4096 * if *how == 5 { 1 + from[6] as usize } else { 1 } {
                    return Err(cut());
                }
                let n = if t.kind == 1 { t.size } else { t.size / 4 };
                let chunks = n.div_ceil(CHUNK);
                let mut at = sizes + 4 * chunks;
                for chunk in 0..chunks {
                    let size = word(from, sizes + 4 * chunk);
                    tasks.push((i, chunk, codes.len(), &from[at..at + size]));
                    at += size;
                }
                codes.push((all, which, other));
            }
            3 => to.chunks_exact_mut(4).for_each(|v| v.copy_from_slice(from)),
            _ => {}
        }
    }
    let image = Shared::new(&mut out);
    let team = Team::new(threads);
    team.gather(|| {
        team.run(tasks.len(), &|task, _| {
            let (i, chunk, table, data) = tasks[task];
            let (t, how, from) = parts[i];
            let low = half(from, 4) as i16 as i32;
            let first = chunk * CHUNK;
            let (codes, which, other) = &codes[table];
            // SAFETY: each chunk has its own places, which are inside the tensor.
            if t.kind == 1 {
                let to = unsafe { image.part(t.at + first, CHUNK.min(t.size - first)) };
                let n = to.len();
                let put = |i: usize, code: u32| to[i] = (code as i32 + low) as u8;
                if how == 5 {
                    let other = &other[first..][..n];
                    decode(data, codes, n, |i| which[other[i] as usize] as usize, put);
                } else {
                    decode(data, codes, n, |_| 0, put);
                }
            } else {
                let to = unsafe { image.part(t.at + 4 * first, (4 * CHUNK).min(t.size - 4 * first)) };
                let step = float(from, 0);
                decode(data, codes, to.len() / 4, |_| 0, |i, code| to[4 * i..][..4].copy_from_slice(&((code as i32 + low) as f32 * step).to_le_bytes()));
            }
        });
        team.run(parts.len(), &|i, _| {
            let (t, how, _) = parts[i];
            let matrix = t.name.strip_suffix("sums").and_then(|name| tensors.iter().find(|m| m.name.strip_suffix("w") == Some(name)));
            if let (4, Some(m)) = (how, matrix) {
                // SAFETY: the matrix is whole by now, and these sums have one task.
                let (w, to) = unsafe { (&*image.part(m.at, m.size), image.part(t.at, t.size)) };
                let panels = t.size / (4 * PANEL);
                for (panel, to) in w.chunks_exact(m.size / panels).zip(to.chunks_exact_mut(4 * PANEL)) {
                    let mut sums = [0i32; PANEL];
                    for group in panel.chunks_exact(4 * PANEL) {
                        for (sum, w) in sums.iter_mut().zip(group.chunks_exact(4)) {
                            *sum += w[0] as i8 as i32 + w[1] as i8 as i32 + w[2] as i8 as i32 + w[3] as i8 as i32;
                        }
                    }
                    for (to, sum) in to.chunks_exact_mut(4).zip(sums) {
                        to.copy_from_slice(&sum.to_le_bytes());
                    }
                }
            }
        });
    });
    Ok(out)
}
