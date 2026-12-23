"""Make a small file smaller, for those who have another model of the same family.

    python tools/over.py BASE.zfr SMALL.zfp OUT.zfp      (needs numpy, and build/zfr-x86)

Two models that were trained from the same weights have the same code in most places. OUT keeps each matrix's codes
by what BASE has there, and gives exactly what SMALL gives: `zfr --unpack OUT.zfp MODEL.zfr BASE.zfr`. BASE is what
the other model's small file unpacks to. Without it OUT is of no use.
"""
import struct, subprocess, sys, tempfile
from multiprocessing import Pool
from pathlib import Path
from shrink import encode
from zfr import checksum, load, panels, table


def main():
    base, small, out = sys.argv[1:]
    d, base = Path(small).read_bytes(), load(base)
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run([Path(__file__).parent.parent / 'build/zfr-x86', '--unpack', small, folder + '/m.zfr'], check=True)
        model = load(folder + '/m.zfr')
    head = d[:16 + struct.unpack_from('<I', d, 4)[0]]
    kept, jobs = [], {}
    for i, (name, kind, dims, _) in enumerate(table(head[16:])):
        how, at, size = struct.unpack_from('<BII', d, len(head) + 9 * i)
        kept.append((how, d[at:at + size]))
        if kind == 1 and name in base and base[name].shape == dims:
            jobs[i] = panels(model[name]), 1.0, panels(base[name])
    with Pool() as pool:
        for i, data in zip(jobs, pool.starmap(encode, jobs.values(), chunksize=1)):
            if len(data) < len(kept[i][1]):
                kept[i] = 5, data
    at = len(head) + 9 * len(kept)
    new = bytearray(head)
    for how, data in kept:
        new += struct.pack('<BII', how, at, len(data))
        at += len(data)
    new += b''.join(data for _, data in kept)
    new += checksum(new)
    Path(out).write_bytes(new)
    print(out, len(new), 'bytes, from', len(d))


if __name__ == '__main__':
    main()
