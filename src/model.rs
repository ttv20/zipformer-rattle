//! Reads the flat file that tools/convert.py writes. The matrices stay in it, and run from there.

use crate::kern::{Number, Real};
use crate::linear::{self, Linear, PANEL};
use crate::unpack::unpack;
use std::sync::Arc;

/// A model's bytes, and what gives them back.
pub struct Bytes {
    at: *mut u8,
    size: usize,
    free: unsafe fn(*mut u8, usize),
}

// SAFETY: they change only in `File::new`, which owns them.
unsafe impl Send for Bytes {}
unsafe impl Sync for Bytes {}

impl Drop for Bytes {
    fn drop(&mut self) {
        // SAFETY: `new` asks for this.
        unsafe { (self.free)(self.at, self.size) }
    }
}

impl Bytes {
    /// # Safety
    /// `at` has `size` bytes that nobody else changes until `free` takes them.
    pub unsafe fn new(at: *mut u8, size: usize, free: unsafe fn(*mut u8, usize)) -> Bytes {
        Bytes { at, size, free }
    }

    /// The file at `path`, whose pages the system reads into memory and may drop again. Nobody may cut
    /// the file short meanwhile.
    #[cfg(all(unix, not(feature = "rattle")))]
    pub fn open(path: &str) -> Result<Bytes, String> {
        use std::{ffi::c_void, os::fd::AsRawFd};
        unsafe extern "C" {
            fn mmap(at: *mut c_void, size: usize, access: i32, flags: i32, file: i32, from: i64) -> *mut c_void;
            fn munmap(at: *mut c_void, size: usize) -> i32;
            fn posix_fadvise(file: i32, from: i64, size: i64, advice: i32) -> i32;
        }
        unsafe fn free(at: *mut u8, size: usize) {
            // SAFETY: `mmap` below gave them, and `Bytes` calls this once.
            unsafe { munmap(at.cast(), size) };
        }
        let error = |e: std::io::Error| format!("{}: {}", path, e);
        let file = std::fs::File::open(path).map_err(error)?;
        let size = file.metadata().map_err(error)?.len() as usize;
        // POSIX_FADV_WILLNEED reads all of it at once, where a page at a time would ask for small parts.
        // SAFETY: it only advises about an open file.
        unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, 3) };
        // PROT_READ, with PROT_WRITE only if `File::new` changes the pages, as each then becomes a copy.
        let access = if linear::GROUP == 4 { 1 } else { 3 };
        // MAP_PRIVATE | MAP_POPULATE, so that the first words don't wait for the disk.
        // SAFETY: a new mapping, at a place that the system picks.
        let at = unsafe { mmap(std::ptr::null_mut(), size, access, 0x8002, file.as_raw_fd(), 0) };
        if at as isize == -1 {
            return Err(error(std::io::Error::last_os_error()));
        }
        // SAFETY: the pages are this mapping's own, as long as nobody cuts the file short.
        Ok(unsafe { Bytes::new(at.cast(), size, free) })
    }

    #[cfg(any(feature = "rattle", not(unix)))]
    pub fn open(path: &str) -> Result<Bytes, String> {
        std::fs::read(path).map(Bytes::own).map_err(|e| format!("{}: {}", path, e))
    }

    fn own(mut all: Vec<u8>) -> Bytes {
        unsafe fn free(at: *mut u8, size: usize) {
            drop(unsafe { Vec::from_raw_parts(at, size, size) });
        }
        all.shrink_to_fit();
        let (at, size) = (all.as_mut_ptr(), all.len());
        core::mem::forget(all);
        // SAFETY: this vector is nobody else's now.
        unsafe { Bytes::new(at, size, free) }
    }

    /// The bytes of the file that the engine runs from, if these are the small one's. Some small files need
    /// `base`, the model that they were made from.
    pub fn whole(self, base: Option<Bytes>, threads: usize) -> Result<Bytes, String> {
        if !intact(self.all()) {
            return Err("the model is damaged".to_string());
        }
        if !self.all().starts_with(b"ZFP1") {
            return Ok(self);
        }
        let base = base.map(|b| b.whole(None, threads)).transpose()?;
        unpack(self.all(), base.as_ref().map(|b| b.all()), threads).map(Bytes::own)
    }

    pub fn all(&self) -> &[u8] {
        // SAFETY: `new` asks for this.
        unsafe { std::slice::from_raw_parts(self.at, self.size) }
    }
}

/// A matrix that lies in the file.
pub struct Weights {
    file: Arc<Bytes>,
    pub from: usize,
}

impl Weights {
    pub fn at(&self) -> *const i8 {
        self.file.at.wrapping_add(self.from).cast()
    }
}

pub struct Tensor {
    pub name: String,
    pub dims: Vec<usize>,
    /// 0 for f32, 1 for a matrix of i8, 2 for bytes, 3 for i32.
    pub kind: u8,
    pub at: usize,
    pub size: usize,
}

pub struct File {
    pub data: Arc<Bytes>,
    tensors: Vec<Tensor>,
}

pub fn word(d: &[u8], at: usize) -> usize {
    u32::from_le_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]]) as usize
}

/// Whether what decides how a file is read is as it was written, by the last 12 bytes: b"SUM1", u32 how many
/// bytes from the start that is, and u32 their Adler-32. Older files don't have them.
fn intact(d: &[u8]) -> bool {
    let end = d.len().saturating_sub(12);
    if !d[end..].starts_with(b"SUM1") {
        return true;
    }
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

/// What a file has, by the table at its start.
pub fn table(data: &[u8]) -> Result<Vec<Tensor>, String> {
    if data.len() < 8 || &data[..4] != b"ZFR2" {
        return Err("not a .zfr model of this version".to_string());
    }
    let count = word(data, 4);
    // The table alone is some 60 KB, so what is shorter than this was cut.
    if data.len() < 1 << 20 {
        return Err("the model is cut short".to_string());
    }
    let mut at = 8;
    let mut tensors = Vec::new();
    for _ in 0..count {
        let n = data[at] as usize;
        let name = String::from_utf8_lossy(&data[at + 1..at + 1 + n]).to_string();
        at += 1 + n;
        let (kind, rank) = (data[at], data[at + 1] as usize);
        let dims: Vec<usize> = (0..rank).map(|i| word(data, at + 2 + 4 * i)).collect();
        at += 2 + 4 * rank;
        let start = word(data, at);
        at += 8;
        let size = match kind {
            1 => dims[0].next_multiple_of(4) * dims[1].next_multiple_of(PANEL),
            2 => dims.iter().product::<usize>(),
            _ => dims.iter().product::<usize>() * 4,
        };
        if start + size > data.len() {
            return Err("the model is cut short".to_string());
        }
        tensors.push(Tensor { name, dims, kind, at: start, size });
    }
    Ok(tensors)
}

impl File {
    /// `threads` help if this is a small file, which has to be unpacked.
    pub fn new(bytes: Bytes, threads: usize) -> Result<File, String> {
        let bytes = bytes.whole(None, threads)?;
        let tensors = table(bytes.all())?;
        for t in tensors.iter().filter(|t| t.kind == 1) {
            // SAFETY: the matrix is inside the file, which nobody else has yet.
            linear::regroup(unsafe { std::slice::from_raw_parts_mut(bytes.at.add(t.at).cast(), t.size) });
        }
        Ok(File { data: Arc::new(bytes), tensors })
    }

    pub fn find(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|t| t.name == name)
    }

    fn get(&self, name: &str) -> &Tensor {
        self.find(name).unwrap_or_else(|| panic!("the model has no tensor {}", name))
    }

    pub fn dims(&self, name: &str) -> &[usize] {
        &self.get(name).dims
    }

    pub fn bytes(&self, name: &str) -> &[u8] {
        let t = self.get(name);
        &self.data.all()[t.at..t.at + t.size]
    }

    pub fn floats(&self, name: &str) -> Vec<f32> {
        self.bytes(name).chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }

    /// The same, in what the encoder computes in.
    pub fn reals(&self, name: &str) -> Vec<Real> {
        self.floats(name).into_iter().map(Real::of).collect()
    }

    pub fn words(&self, name: &str) -> Vec<i32> {
        self.bytes(name).chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }

    pub fn linear(&self, name: &str) -> Linear {
        let key = |end: &str| format!("{}.{}", name, end);
        let t = self.get(&key("w"));
        let (scale, bias, sums) = (self.floats(&key("s")), self.floats(&key("b")), self.words(&key("sums")));
        Linear::new(t.dims[0], t.dims[1], Weights { file: self.data.clone(), from: t.at }, sums, scale, bias)
    }
}

/// Writes the file that the engine runs from, out of a small one. An app that does this once then loads
/// in no time, and has the weights in the system's cache and not in its own memory.
#[cfg(not(target_arch = "wasm32"))]
pub fn unpacked(from: &str, base: Option<&str>, to: &str) -> Result<(), String> {
    let all = Bytes::open(from)?.whole(base.map(Bytes::open).transpose()?, 4)?;
    table(all.all())?;
    // Under another name until it is whole.
    let part = format!("{}.part", to);
    std::fs::write(part.as_str(), all.all()).and_then(|_| std::fs::rename(part.as_str(), to)).map_err(|e| format!("{}: {}", to, e))
}
