"""The engine in Python through its C library (src/zfr.h), on Windows and Linux. Needs numpy.

    z = Zfr('model.zfr')                       build/ has the libraries, or folder=...
    r = z.search(audio)                        the text, its tokens, and the paths that left the beam
    z.score(r, 10, 20, (-1, 0), [[5, 7], [5]]) log P(steps 10 to 19 | tokens) of each text
    r.close(); z.close()
"""
import ctypes as C
import os
from pathlib import Path

import numpy as np

_F, _U, _N, _P = C.POINTER(C.c_float), C.POINTER(C.c_uint32), C.c_size_t, C.c_void_p


class _Paths(C.Structure):
    _fields_ = [('count', _N), ('finals', _N), ('start', _U), ('score', _F), ('step', _U), ('best', _F),
                ('token', _U), ('at', _U), ('sure', _F), ('steps', _N), ('row', _U)]


_CALLS = {
    'zfr_open': (_P, C.c_char_p, _N), 'zfr_unload': (None, _P), 'zfr_tail': (C.c_float, _P, C.c_bool),
    'zfr_stream': (_P, _P, _N, _N, C.c_bool), 'zfr_push': (None, _P, _P, _F, _N), 'zfr_finish': (None, _P, _P),
    'zfr_text': (C.c_char_p, _P, _P), 'zfr_end': (None, _P),
    'zfr_phrases': (_P, C.c_char_p, _F), 'zfr_phrases_end': (None, _P), 'zfr_prefer': (None, _P, _P),
    'zfr_detail': (None, _P, C.c_float), 'zfr_distinct': (None, _P), 'zfr_paths': (C.POINTER(_Paths), _P),
    'zfr_score': (None, _P, _P, _N, _N, C.c_int32, C.c_int32, C.POINTER(C.c_int32), C.POINTER(_N), _N, _F),
    'zfr_parts': (_P, _N), 'zfr_parts_end': (None, _P), 'zfr_dims': (None, _P, C.POINTER(_N), C.POINTER(_N)),
    'zfr_encode': (_F, _P, _P, _F, _N, C.POINTER(_N)), 'zfr_twice': (C.c_bool, _P, _F),
    'zfr_decoder': (None, _P, _P, C.c_int32, C.c_int32, _F),
    'zfr_joiner': (None, _P, _P, _F, _F, _N, C.c_bool, _F), 'zfr_has_vnni': (C.c_bool,),
}


def library(folder, build=None):
    """The library of a `build`, avx2 or vnni, or of the faster one that runs on this computer."""
    lib = C.CDLL(str(Path(folder).resolve() / f'zfr-{build or "avx2"}.{"dll" if os.name == "nt" else "so"}'))
    for name, (result, *arguments) in _CALLS.items():
        f = getattr(lib, name)
        f.restype, f.argtypes = result, arguments
    return lib if build or not lib.zfr_has_vnni() else library(folder, 'vnni')


def _ptr(a, kind=C.c_float):
    return a.ctypes.data_as(C.POINTER(kind))


def _array(p, n):
    return np.ctypeslib.as_array(p, (n,)).copy() if n else np.zeros(0, p._type_)


class Result:
    """`text`, and flat arrays as in zfr.h: `score`, `step` and `best` of each path, `finals` of them at the end
    and the rest as they left the beam. `path(i)` has its tokens. Path 0 is the text."""

    def __init__(self, lib, stream, text):
        self.lib, self.stream, self.text = lib, stream, text
        p = lib.zfr_paths(stream).contents
        self.finals = p.finals
        self.start = _array(p.start, p.count + 1)
        self.score, self.step, self.best = (_array(x, p.count) for x in (p.score, p.step, p.best))
        self.token, self.at, self.sure = (_array(x, int(self.start[-1])) for x in (p.token, p.at, p.sure))
        self.row = _array(p.row, p.steps)

    def path(self, i):
        """The tokens of a path, the step that emitted each, and how sure the model was of it."""
        part = slice(self.start[i], self.start[i + 1])
        return self.token[part], self.at[part], self.sure[part]

    def close(self):
        if self.stream:
            self.lib.zfr_end(self.stream)
            self.stream = None


class Zfr:
    """One model. One caller at a time."""

    def __init__(self, path, threads=2, folder=Path(__file__).parent.parent / 'build', build=None):
        self.lib, self.threads = library(folder, build), threads
        self.engine = self.lib.zfr_open(str(path).encode(), threads)
        if not self.engine:
            raise RuntimeError(f'not a model: {path}')
        self.parts = self.lib.zfr_parts(threads)
        k, vocab = _N(), _N()
        self.lib.zfr_dims(self.engine, C.byref(k), C.byref(vocab))
        self.k, self.vocab = k.value, vocab.value

    def search(self, audio, beam=4, gap=6.0, live=False, distinct=False, phrases=None):
        """Transcribes a whole recording, 16 kHz in [-1, 1]. The caller adds the silence that the model needs after it,
        `zfr_tail`. `distinct`: `zfr_distinct`. `phrases`: {a phrase to prefer: its weight, usually 1}. Close the result, which keeps the encoder's rows for `score`."""
        audio = np.ascontiguousarray(audio, np.float32)
        lib, stream = self.lib, self.lib.zfr_stream(self.engine, beam, self.threads, live)
        lib.zfr_detail(stream, gap)
        if distinct:
            lib.zfr_distinct(stream)
        if phrases:
            lines = '\n'.join(' '.join(p.replace('\0', '').split()) for p in phrases)
            p = lib.zfr_phrases(lines.encode(), _ptr(np.array(list(phrases.values()), np.float32)))
            lib.zfr_prefer(stream, p)
            lib.zfr_phrases_end(p)
        lib.zfr_push(self.engine, stream, _ptr(audio), len(audio))
        lib.zfr_finish(self.engine, stream)
        return Result(lib, stream, lib.zfr_text(self.engine, stream).decode())

    def score(self, result, start, end, before, texts):
        """log P(sound of steps start to end - 1 | text), for texts as lists of tokens after the two tokens `before`."""
        tokens = np.array([t for text in texts for t in text], np.int32)
        counts = np.array([len(text) for text in texts], np.uintp)
        out = np.empty(len(texts), np.float32)
        self.lib.zfr_score(self.engine, result.stream, start, end, *map(int, before), _ptr(tokens, C.c_int32), _ptr(counts, _N),
                           len(texts), _ptr(out))
        return out

    # The parts, for a search of one's own.

    def encode(self, audio):
        """A whole recording, which isn't cut as in a stream -> (rows [n, k], masked [n]). A row that an adaptive model steps over twice comes twice,
        the second time masked."""
        audio = np.ascontiguousarray(audio, np.float32)
        n = _N()
        p = self.lib.zfr_encode(self.engine, self.parts, _ptr(audio), len(audio), C.byref(n))
        rows = _array(p, n.value * self.k).reshape(-1, self.k)
        steps = [(i, m) for i, row in enumerate(rows) for m in range(1 + self.lib.zfr_twice(self.engine, _ptr(row)))]
        return rows[[i for i, _ in steps]], np.array([m for _, m in steps], bool)

    def decoder(self, contexts):
        """[(a, b)], the last two tokens or -1 -> [n, k]."""
        out = np.empty((len(contexts), self.k), np.float32)
        for (a, b), row in zip(contexts, out):
            self.lib.zfr_decoder(self.engine, self.parts, int(a), int(b), _ptr(row))
        return out

    def joiner(self, rows, decoders, masked=False):
        """Row i with the decoder's output i -> logits [n, vocab]."""
        rows, decoders = (np.ascontiguousarray(x, np.float32) for x in (rows, decoders))
        out = np.empty((len(rows), self.vocab), np.float32)
        self.lib.zfr_joiner(self.engine, self.parts, _ptr(rows), _ptr(decoders), len(rows), bool(masked), _ptr(out))
        return out

    def close(self):
        if self.engine:
            self.lib.zfr_parts_end(self.parts)
            self.lib.zfr_unload(self.engine)
            self.engine = None
