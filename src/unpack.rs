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
//! and at the end the 12 bytes that `coder::intact` reads, here for all that is before them.

use crate::coder::{CHUNK, START, adler, decode, float16, half, part, shares, word};
use crate::linear::PANEL;
use crate::model::{Tensor, table};
use crate::team::{Shared, Team};

fn float(d: &[u8], at: usize) -> f32 {
    f32::from_bits(word(d, at) as u32)
}

/// `base` is the model that a file with codes of kind 5 was made from, as a .zfr file.
pub fn unpack(d: &[u8], base: Option<&[u8]>, threads: usize) -> Result<Vec<u8>, String> {
    let cut = || "the model is cut short".to_string();
    let number = |d: &[u8], at: usize| part(d, at, 4).map(|d| word(d, 0)).ok_or_else(cut);
    let (head, size) = (number(d, 4)?, number(d, 8)?);
    let start = part(d, 16, head).ok_or_else(cut)?;
    // A damaged file could ask for any size.
    if head > size || size / 64 > d.len() {
        return Err(cut());
    }
    let mut out = vec![0u8; size];
    out[..head].copy_from_slice(start);
    let tensors = table(&out)?;
    let matrix = |sums: &Tensor| {
        let name = sums.name.strip_suffix("sums")?;
        tensors.iter().find(|m| m.kind == 1 && m.name.strip_suffix("w") == Some(name) && sums.size == 4 * m.dims[1].next_multiple_of(PANEL))
    };
    let mut parts: Vec<(&Tensor, u8, &[u8])> = Vec::new();
    for (i, t) in tensors.iter().enumerate() {
        let about = part(d, 16 + head + 9 * i, 9).ok_or_else(cut)?;
        parts.push((t, about[0], part(d, word(about, 1), word(about, 5)).ok_or_else(cut)?));
    }
    let known = base.map_or(Ok(Vec::new()), table)?;
    // For each tensor that has codes: each code's share of 4096, by table, and the table for each code of the base,
    // with the base's codes. And the tasks: tensor, chunk, codes, bytes.
    let mut codes: Vec<(Vec<u32>, [u8; 256], &[u8])> = Vec::new();
    let mut tasks: Vec<(usize, usize, usize, &[u8])> = Vec::new();
    for (i, (t, how, from)) in parts.iter().enumerate() {
        let to = &mut out[t.at..t.at + t.size];
        match how {
            0 if from.len() == t.size => to.copy_from_slice(from),
            1 if 2 * from.len() == t.size => {
                for (to, i) in to.chunks_exact_mut(4).zip((0..from.len()).step_by(2)) {
                    to.copy_from_slice(&float16(half(from, i)).to_le_bytes());
                }
            }
            2 | 5 if from.len() >= 8 => {
                let (mut all, mut which, mut other): (Vec<u32>, [u8; 256], &[u8]) = (Vec::new(), [0; 256], &[]);
                let sizes = if *how == 2 {
                    shares(from, 8, 0, half(from, 6) as usize, &mut all).ok_or_else(cut)?
                } else {
                    let of = |name: &str| known.iter().find(|b| b.name == name).map(|b| &base.unwrap()[b.at..b.at + b.size]);
                    let sums = t.name.strip_suffix("w").and_then(|name| of(&format!("{}sums", name)));
                    other = match (of(&t.name), sums) {
                        (Some(w), Some(sums)) if w.len() == t.size && adler(sums) as usize == word(from, 0) => w,
                        _ => return Err("this small file needs the model that it was made from".to_string()),
                    };
                    let mut at = 7;
                    for table in 0..=from[6] {
                        let about = part(from, at, 3).ok_or_else(cut)?;
                        which[about[0] as usize] = table;
                        at = shares(from, at + 3, about[1] as usize, about[2] as usize, &mut all).ok_or_else(cut)?;
                    }
                    at
                };
                let n = if t.kind == 1 { t.size } else { t.size / 4 };
                let chunks = n.div_ceil(CHUNK);
                let mut next = sizes + 4 * chunks;
                for chunk in 0..chunks {
                    let size = number(from, sizes + 4 * chunk)?;
                    tasks.push((i, chunk, codes.len(), part(from, next, size).filter(|d| d.len() >= START).ok_or_else(cut)?));
                    next += size;
                }
                codes.push((all, which, other));
            }
            3 if from.len() == 4 => to.chunks_exact_mut(4).for_each(|v| v.copy_from_slice(from)),
            4 if matrix(t).is_some() => {}
            _ => return Err("the model is damaged, or newer than this engine".to_string()),
        }
    }
    let image = Shared::new(&mut out);
    let team = Team::new(threads);
    team.gather(|| {
        team.run(tasks.len(), &|task, _| {
            let (i, chunk, table, data) = tasks[task];
            let (t, _, from) = parts[i];
            let low = half(from, 4) as i16 as i32;
            let first = chunk * CHUNK;
            let (codes, which, other) = &codes[table];
            // SAFETY: each chunk has its own places, which are inside the tensor.
            if t.kind == 1 {
                let to = unsafe { image.part(t.at + first, CHUNK.min(t.size - first)) };
                let n = to.len();
                let put = |i: usize, code: u32| to[i] = (code as i32 + low) as u8;
                if other.is_empty() {
                    decode(data, codes, n, |_| 0, put);
                } else {
                    let other = &other[first..][..n];
                    decode(data, codes, n, |i| which[other[i] as usize] as usize, put);
                }
            } else {
                let to = unsafe { image.part(t.at + 4 * first, (4 * CHUNK).min(t.size - 4 * first)) };
                let step = float(from, 0);
                decode(data, codes, to.len() / 4, |_| 0, |i, code| to[4 * i..][..4].copy_from_slice(&((code as i32 + low) as f32 * step).to_le_bytes()));
            }
        });
        team.run(parts.len(), &|i, _| {
            let (t, how, _) = parts[i];
            if let (4, Some(m)) = (how, matrix(t)) {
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
