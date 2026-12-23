"""The .zfr file, from which the engine runs.

b"ZFR2", u32 count, then for each tensor u8 name length, name, u8 type (0 f32, 1 i8, 2 u8, 3 i32),
u8 rank, u32 dims, u64 offset. Data is aligned to 64 bytes, offsets count from the file's start.
Type 1 is a matrix [inputs, outputs] in the order in which the engine reads it, so that it can run from the
file itself: panels of 16 outputs, in each of them groups of 4 inputs, and in those the 4 weights of each
output. Zeros pad both. NAME.w has NAME.s (what one unit of each output's weights is worth), NAME.b (bias)
and NAME.sums (of each output's weights), padded to whole panels.

A file may hold two ways to run the same weights: `config` and `encoder_proj` for whole recordings, and
`live.config` and `live.encoder_proj` for streams.

The last tensor, `sum`, lets the engine refuse a damaged file: b"SUM1", u32 how many bytes from the start it
covers, which are those of the table and of both configs, and u32 their Adler-32.

`load` and `pack` take the matrices as plain [inputs, outputs], without the sums.
"""
import struct, zlib
import numpy as np

KINDS = {'float32': 0, 'int8': 1, 'uint8': 2, 'int32': 3}


def panels(w):
    w = np.pad(w, ((0, -w.shape[0] % 4), (0, -w.shape[1] % 16)))
    return w.reshape(len(w) // 4, 4, -1, 16).transpose(2, 0, 3, 1)


def matrix(t, key, w, scale, bias=None):
    wide = lambda v: np.pad(np.broadcast_to(np.float32(v), w.shape[1]), (0, -w.shape[1] % 16))
    t[key + '.w'], t[key + '.s'], t[key + '.b'] = w, wide(scale), wide(0 if bias is None else bias)


def pack(t):
    """The file's head, its size, and (name, offset, array) for each tensor in it."""
    # The configs go first, next to the table.
    t = dict(sorted(t.items(), key=lambda kv: not kv[0].endswith('config'))) | {'sum': np.zeros(12, 'u1')}
    for k in [k for k in t if k.endswith('.w')]:
        t[k[:-1] + 'sums'] = np.pad(t[k].sum(0, dtype='i4'), (0, -t[k].shape[1] % 16))
    t['sum'] = t.pop('sum')  # the last
    at = 8 + sum(2 + len(k.encode()) + 1 + 4 * v.ndim + 8 for k, v in t.items())
    head, parts = struct.pack('<4sI', b'ZFR2', len(t)), []
    for k, v in t.items():
        n, data = k.encode(), panels(v) if v.dtype == np.int8 else v
        at = (at + 63) // 64 * 64
        head += struct.pack(f'<B{len(n)}sBB{v.ndim}IQ', len(n), n, KINDS[v.dtype.name], v.ndim, *v.shape, at)
        parts.append((k, at, np.ascontiguousarray(data)))
        at += data.nbytes
    start = bytearray(head)
    for k, place, v in parts:
        if k.endswith('config'):
            start += b'\0' * (place - len(start)) + v.tobytes()
    parts[-1][2][:] = np.frombuffer(checksum(start), 'u1')
    return head, at, parts


def checksum(start):
    return struct.pack('<4sII', b'SUM1', len(start), zlib.adler32(start))


def save(t, path):
    head, size, parts = pack(t)
    with open(path, 'wb') as f:
        f.write(head)
        for _, at, v in parts:
            f.write(b'\0' * (at - f.tell()) + v.tobytes())
    return size


def table(d):
    """(name, type, dims, offset) of each tensor, from a file's head."""
    assert d[:4] == b'ZFR2'
    at = 8
    for _ in range(struct.unpack_from('<I', d, 4)[0]):
        name = d[at + 1:at + 1 + d[at]].decode()
        at += 1 + d[at]
        kind, dims = d[at], struct.unpack_from(f'<{d[at + 1]}I', d, at + 2)
        at += 2 + 4 * len(dims)
        yield name, kind, dims, struct.unpack_from('<Q', d, at)[0]
        at += 8


def load(path):
    d, t = open(path, 'rb').read(), {}
    for name, kind, dims, start in table(d):
        if kind == 1:
            k, n = -(-dims[0] // 4), -(-dims[1] // 16)
            w = np.frombuffer(d, 'i1', k * n * 64, start).reshape(n, k, 16, 4).transpose(1, 3, 0, 2)
            t[name] = w.reshape(4 * k, 16 * n)[:dims[0], :dims[1]]
        elif name != 'sum' and not name.endswith('.sums'):
            t[name] = np.frombuffer(d, {0: 'f4', 2: 'u1', 3: 'i4'}[kind], int(np.prod(dims)), start).reshape(dims)
    return t
