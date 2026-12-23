//! What the files of both engines share: a checksum, and the range coder of small ones, whose numbers tools/shrink.py wrote.

/// The codes that one part of the stream holds, for the threads to share.
pub const CHUNK: usize = 1 << 16;
/// The states that take turns, so that the processor works on all of them at once.
const LANES: usize = 8;
/// The bytes that a chunk starts with, for those.
pub const START: usize = 4 * LANES;

pub fn word(d: &[u8], at: usize) -> usize {
    u32::from_le_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]]) as usize
}

/// `n` bytes from `at`, if they are there, whatever a file says.
pub fn part(d: &[u8], at: usize, n: usize) -> Option<&[u8]> {
    d.get(at..)?.get(..n)
}

/// Whether what decides how a file is read is as it was written, by the last 12 bytes: b"SUM1", u32 how many
/// bytes from the start that is, and u32 their Adler-32. Older files don't have them.
pub fn intact(d: &[u8]) -> bool {
    let Some(end) = d.len().checked_sub(12).filter(|end| d[*end..].starts_with(b"SUM1")) else { return true };
    word(d, end + 8) == adler(&d[..word(d, end + 4).min(end)]) as usize
}

/// The Adler-32 of some bytes.
pub fn adler(d: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    // As many as fit in 32 bits.
    for part in d.chunks(5552) {
        for v in part {
            a += *v as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    b << 16 | a
}

pub fn half(d: &[u8], at: usize) -> u32 {
    u16::from_le_bytes([d[at], d[at + 1]]) as u32
}

/// A float of 16 bits, by its bits.
pub fn float16(h: u32) -> f32 {
    // The exponent moves by a product, which is right for the smallest numbers too.
    f32::from_bits((h & 0x8000) << 16 | (h & 0x7FFF) << 13) * f32::from_bits((127 + 112) << 23)
}

/// A range coder with tables (rANS). `of` tells which table a place takes. Gives `put` each code's place and number.
#[inline(always)]
pub fn decode(d: &[u8], codes: &[u32], n: usize, of: impl Fn(usize) -> usize, mut put: impl FnMut(usize, u32)) {
    let mut x = [0u32; LANES];
    for (i, x) in x.iter_mut().enumerate() {
        *x = word(d, 4 * i) as u32;
    }
    let mut at = START;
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
/// None if they don't add up to 4096.
pub fn shares(d: &[u8], at: usize, first: usize, count: usize, all: &mut Vec<u32>) -> Option<usize> {
    d.get(at..at + 2 * count)?;
    if (0..count).map(|code| half(d, at + 2 * code)).sum::<u32>() != 4096 {
        return None;
    }
    for code in 0..count {
        let often = half(d, at + 2 * code);
        all.extend((0..often).map(|i| ((first + code) as u32) << 24 | often << 12 | i));
    }
    Some(at + 2 * count)
}
