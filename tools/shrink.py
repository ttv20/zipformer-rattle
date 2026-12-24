"""Make the small file that people download, out of a .zfr file.

    python tools/shrink.py MODEL.zfr OUT.zfp [--step 0.10] CALIBRATION.wav...      (needs numpy and scipy)

It is some 40% of the size, and the engine turns it back into a whole .zfr file when it loads. The
calibration recordings (some 20 minutes of speech at 16 kHz) don't have to have texts. Three things save
bytes without costing much accuracy:

- GPTQ: each layer's inputs are rounded one after another, and the later ones make up for the errors of
  those before them, by what the calibration says about which inputs go together. The bias makes up for the
  mean of the errors.
- A layer has one step for all of its weights, and a range coder keeps the codes. Common ones, near 0,
  take a bit or two, and rare large ones take more. So nothing has to be cut to a few levels.
- Layers that the words depend on more get smaller steps (`SHARE`), and those that pick the words stay whole.

--step is how large the rounding's noise may be, as a part of each layer's output. src/unpack.rs describes
the file.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'  # the layers run in parallel instead
import argparse, re, struct, subprocess, tempfile, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np, scipy.linalg as sl
from zfr import checksum, load, matrix, pack, table

# Each kind of layer's step, by the encoder's stack. Out of the change in the words' probabilities when
# only those layers were rounded, in Zipformer2 66M.
SHARE = {
    'conv_module.in_proj': [0.52, 0.56, 0.77, 1.54, 0.59, 0.41],
    'conv_module.out_proj': [0.41, 0.48, 0.65, 1.28, 0.57, 0.41],
    'feed_forward.in_proj': [0.66, 0.75, 0.98, 1.44, 0.72, 0.51],
    'feed_forward.out_proj': [0.64, 0.78, 0.91, 1.39, 0.76, 0.59],
    'nonlin_attention.in_proj': [0.42, 0.76, 0.96, 1.78, 0.81, 0.87],
    'nonlin_attention.out_proj': [0.38, 0.57, 0.74, 1.54, 0.6, 0.53],
    'pos': [0.15, 0.15, 0.15, 0.31, 0.15, 0.15],
    'self_attn.in_proj': [0.37, 0.45, 0.5, 1.17, 0.51, 0.29],
    'self_attn.out_proj': [0.35, 0.44, 0.5, 1.16, 0.53, 0.24],
    'self_attn_weights.in_proj': [0.53, 0.61, 0.9, 1.9, 0.71, 0.39],
}
WHOLE = 'joiner', 'decoder_proj', 'encoder_proj', 'live.encoder_proj'


def share(name):
    if name.startswith('encoder_embed'):
        return 0.36
    stack, _, kind = name.split('.', 2)
    return SHARE[re.sub(r'\d(?=\.|$)', '', kind)][int(stack)]


def gptq(w, h, step, block=48):
    """The codes of `w` [inputs, outputs], where `h` is the mean of the inputs' products with each other."""
    k, n = w.shape
    order = np.argsort(-np.diag(h))
    w, h = w[order], h[np.ix_(order, order)]
    h[np.diag_indices(k)] += 0.01 * np.trace(h) / k + 1e-10
    inverse = sl.cho_solve((sl.cholesky(h, lower=True), True), np.eye(k))
    u = sl.cholesky((inverse + inverse.T) / 2)
    codes = np.zeros((k, n), 'i1')
    for a in range(0, k, block):
        b = min(a + block, k)
        errors = np.zeros((b - a, n))
        for i in range(a, b):
            q = np.clip(np.rint(w[i] / step), -127, 127)
            codes[order[i]] = q
            errors[i - a] = e = (w[i] - q * step) / u[i, i]
            w[i + 1:b] -= np.outer(u[i, i + 1:b], e)
        w[b:] -= u[a:b, b:].T @ errors
    return codes


def shrink(job):
    """One layer's codes and step, and what its bias gets to make up for the mean of the errors. `size` is what the noise may
    be, as a part of the output."""
    name, w, seen, size = job
    k = len(w)
    h, mean = np.split(np.fromfile(seen, 'f4').astype('f8'), [k * k])
    h = h.reshape(k, k)
    h = (h + h.T) / 2 - np.outer(mean, mean)
    power = (w * (h @ w)).sum() / w.shape[1]
    step = max(size * np.sqrt(12 * power / np.trace(h)), np.abs(w).max() / 127)
    codes = gptq(w.copy(), h, step)
    return name, codes, step, mean @ (w - codes * step)


LANES, CHUNK = 8, 1 << 16


def shares(count):
    """How often each code comes in 4096: at least once for each that comes at all, and never always."""
    often = np.where(count > 0, np.maximum(count * 4096 // count.sum(), 1), 0)
    if (count > 0).sum() == 1:
        often[count.argmax()], often[count.argmin()] = 4095, 1
    while (rest := 4096 - often.sum()) != 0:
        often[often.argmax()] += max(rest, -1)
    return often


def encode(codes, step, base=None):
    """A tensor's codes as src/unpack.rs reads them, by themselves or over those of `base`. All chunks go through the
    coder side by side."""
    codes = codes.ravel().astype('i4')
    low, n = int(codes.min()), len(codes)
    codes -= low
    other = np.zeros(n, 'i4') if base is None else base.ravel().astype('u1').astype('i4')
    kinds = np.argsort(-np.bincount(other), kind='stable')[:len(np.unique(other))]  # the most common first
    tables = [shares(np.bincount(codes[other == kind], minlength=2)) for kind in kinds]
    often = np.zeros((len(kinds), max(map(len, tables))), 'i8')
    for row, table in zip(often, tables):
        row[:len(table)] = table
    start = (np.cumsum(often, 1) - often).ravel()
    # A code's place in all of the tables.
    codes += np.argsort(kinds)[np.searchsorted(np.sort(kinds), other)] * often.shape[1]
    often = often.ravel()
    chunks = -(-n // CHUNK)
    codes = np.pad(codes, (0, chunks * CHUNK - n), constant_values=int(tables[0].argmax())).reshape(chunks, -1, LANES)
    steps = codes.shape[1]
    x = np.full((chunks, LANES), 1 << 16, 'u8')
    words, used = np.zeros((chunks, steps, LANES), 'u2'), np.zeros((chunks, steps, LANES), bool)
    last = -(-(n - (chunks - 1) * CHUNK) // LANES)  # rows of the last chunk
    for i in range(steps - 1, -1, -1):
        rows = chunks if i < last else chunks - 1
        f, c, y = often[codes[:rows, i]].astype('u8'), start[codes[:rows, i]].astype('u8'), x[:rows]
        full = y >= f << np.uint64(20)
        words[:rows, i], used[:rows, i] = y & np.uint64(0xFFFF), full
        y = np.where(full, y >> np.uint64(16), y)
        x[:rows] = (y // f << np.uint64(12)) + y % f + c
    data = [x[i].astype('u4').tobytes() + words[i][used[i]].tobytes() for i in range(chunks)]
    row = lambda table: struct.pack(f'<{len(table)}H', *table)
    if base is None:
        head = struct.pack('<fhH', step, low, len(tables[0])) + row(tables[0])
    else:
        head = struct.pack('<IhB', zlib.adler32(base.sum((1, 3), dtype='i4').tobytes()), low, len(kinds) - 1)
        for kind, table in zip(kinds, tables):
            first = table.nonzero()[0][0]
            head += struct.pack('BBB', kind, first, len(table) - first) + row(table[first:])
    return head + struct.pack(f'<{chunks}I', *map(len, data)) + b''.join(data)


def keep(job):
    """How a tensor is kept, and its bytes."""
    name, v, plain = job
    if name.endswith('.sums'):
        return 4, b''
    if v.dtype == np.int8:
        return 2, encode(v, 1.0)
    if v.dtype != np.float32:
        return 0, v.tobytes()
    if name.endswith('.s') and len(set(plain.tolist())) == 1:
        return 3, plain[:1].tobytes()
    if name == 'embedding':
        step = np.diff(np.unique(v)).min()
        codes = np.rint(v / step)
        if np.ptp(codes) < 256 and np.abs(codes * step - v).max() < step / 100:  # INT8 in the export, with a zero point
            return 2, encode(codes, step)
    if v.ndim == 2 and v.shape[1] >= 128 and v.size > 4096:  # depthwise convolutions
        step = np.abs(v).max() / 127 or 1.0
        return 2, encode(np.rint(v / step), step)
    return 1, v.astype('f2').tobytes()


def write(path, head, kept, size):
    """The small file of `head`, and of each tensor how it is kept and its bytes. `size` is what it had before."""
    at = len(head) + 9 * len(kept)
    out = bytearray(head)
    for how, data in kept:
        out += struct.pack('<BII', how, at, len(data))
        at += len(data)
    out += b''.join(data for _, data in kept)
    out += checksum(out)
    Path(path).write_bytes(out)
    print(path, len(out), 'bytes, from', size)


def main(tool, share, whole, step=0.10):
    """`tool` is a calibrate build, `whole` are the layers that stay as they are, and `step` is the default."""
    a = argparse.ArgumentParser()
    a.add_argument('model')
    a.add_argument('out')
    a.add_argument('sounds', nargs='+')
    a.add_argument('--step', type=float, default=step)
    a = a.parse_args()
    t = load(a.model)
    where = {name: at for name, _, _, at in table(Path(a.model).read_bytes())}
    layers = [k[:-2] for k in t if k.endswith('.w') and k[:-2] not in whole]
    layers.sort(key=lambda k: -t[k + '.w'].size)
    with tempfile.TemporaryDirectory() as folder, Pool(len(os.sched_getaffinity(0))) as pool:
        subprocess.run([tool, a.model, *a.sounds], check=True, env={**os.environ, 'SEEN': folder}, stdout=subprocess.DEVNULL)
        real = lambda k: t[k + '.w'].astype('f8') * t[k + '.s'][:t[k + '.w'].shape[1]]
        jobs = ((k, real(k), f'{folder}/{where[k + ".w"]}', a.step * share(k)) for k in layers)
        for name, codes, step, more in pool.imap_unordered(shrink, jobs):
            matrix(t, name, codes, step, t[name + '.b'][:codes.shape[1]] + more)
        head, size, parts = pack(t)
        kept = pool.map(keep, [(k, v, t.get(k)[:t[k[:-1] + 'w'].shape[1]] if k.endswith('.s') else None) for k, _, v in parts], chunksize=8)
    write(a.out, struct.pack('<4sIQ', b'ZFP1', len(head), size) + head, kept, size)


if __name__ == '__main__':
    main(Path(__file__).parent.parent / 'build/zfr-calibrate', share, WHOLE)
