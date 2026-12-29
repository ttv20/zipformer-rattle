"""python tests/detail.py [--build avx2|vnni] [--beam N] MODEL.zfr SOUND.f32...: a plain search in Python over the
engine's parts must give the same text, paths and scores as zfr_detail, and asking for those must not change the text.
Both with zfr_distinct and without. The sounds may have up to 19 seconds, as zfr_encode doesn't cut longer ones."""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / 'python'))
from zfr import Zfr, _ptr

GAP = 6.0
a = argparse.ArgumentParser()
a.add_argument('--build'), a.add_argument('--beam', type=int, default=4)
a.add_argument('model'), a.add_argument('sounds', nargs='+')
a = a.parse_args()
z = Zfr(a.model, build=a.build)


def log_softmax(x):
    x = x.astype(np.float64)
    return x - np.logaddexp.reduce(x, axis=-1, keepdims=True)


def merge(ways):
    """Ways to get to the same text become one path, with the tokens' steps of the best."""
    out = {}
    for score, text, steps, sure in ways:
        out[text] = (np.logaddexp(out[text][0], score), *out[text][1:]) if text in out else (score, steps, sure)
    return out


def search(rows, masked, unknown, beam, distinct):
    paths, fell, keep = {(): (0.0, (), ())}, {}, 2 * beam if distinct else beam
    for step, (row, mask) in enumerate(zip(rows, masked)):
        texts = list(paths)
        p = log_softmax(z.joiner(np.repeat(row[None], len(texts), 0), z.decoder([((-1, 0) + t)[-2:] for t in texts]), mask))
        total = p + np.array([paths[t][0] for t in texts])[:, None]
        ways = []
        for i in np.argsort(-total, axis=None, kind='stable')[:3000]:
            n, token = divmod(int(i), z.vocab)
            text, (_, steps, sure) = texts[n], paths[texts[n]]
            if token not in (0, unknown):
                any_token = np.logaddexp.reduce(p[n, 1:])
                text, steps, sure = text + (token,), steps + (step,), sure + (p[n, token] - any_token,)
            ways.append((total.flat[i], text, steps, sure))
            if len(ways) > keep and total.flat[i] < ways[0][0] - GAP:
                break
        ranked = sorted(merge(ways[:keep]).items(), key=lambda x: -x[1][0])
        kept, best = dict(ranked[:beam]), ranked[0][1][0]
        over = [(score, text, *v) for text, (score, *v) in ranked[beam:]]
        lost = merge([w for w in over + ways[keep:] if w[0] >= best - GAP and w[1] not in kept])
        for t, v in lost.items():
            if t not in fell or fell[t][3] < v[0]:
                fell[t] = (step, best, t, *v)
        paths = kept
    order = sorted(paths, key=lambda t: -paths[t][0] / (len(t) + 2))
    return [(len(rows) - 1, paths[order[0]][0], t, *paths[t]) for t in order], [v for t, v in fell.items() if t not in paths]


def forced(rows, masked, before, text):
    contexts = [(tuple(before) + tuple(text[:i]))[-2:] for i in range(len(text) + 1)]
    out, sums = z.decoder(contexts), np.array([0.0] + [-np.inf] * len(text))
    for row, mask in zip(rows, masked):
        p = log_softmax(z.joiner(np.repeat(row[None], len(out), 0), out, mask))
        come = np.concatenate([[-np.inf], sums[:-1] + p[np.arange(len(text)), list(text)]])
        sums = np.logaddexp(sums + p[:, 0], come)
    return sums[-1]


tail = np.zeros(int(z.lib.zfr_tail(z.engine, False) * 16000), np.float32)
# The engine's e^x is an approximation, which moves all the scores of a step alike, so gaps between them are compared.
# Forced scores are less exact: the joiner scales a batch of rows to INT8 together, and here the batches differ.
lost, shared, bad, off_search, off_forced = 0, 0, 0, 0.0, 0.0
for path, distinct in itertools.product(a.sounds, (False, True)):
    x = np.concatenate([np.fromfile(path, np.float32), tail])
    plain = z.lib.zfr_stream(z.engine, a.beam, 1, False)
    if distinct:
        z.lib.zfr_distinct(plain)
    z.lib.zfr_push(z.engine, plain, _ptr(x), len(x))
    z.lib.zfr_finish(z.engine, plain)
    r = z.search(x, a.beam, GAP, distinct=distinct)
    assert z.lib.zfr_text(z.engine, plain).decode() == r.text, path
    z.lib.zfr_end(plain)

    rows, masked = z.encode(x)
    assert len(rows) == len(r.row) and (np.diff(r.row, prepend=-1) == ~masked).all()
    finals, fell = search(rows, masked, 2, a.beam, distinct)
    # The order of the final paths is their rank, and that of others within a step is of no meaning.
    ours = [(int(r.step[i]), tuple(map(int, r.path(i)[0]))) for i in range(len(r.score))]
    theirs = [(s, t) for s, _, t, *_ in finals + fell]
    # Rounding may move a path over the edge of the gap.
    both = {t: v for t, v in zip(theirs, finals + fell)}
    # Nor is the order of final paths whose ranks are all but equal, below the first.
    ranks = [both[k][3] / (len(k[1]) + 2) for k in ours[:r.finals] if k in both]
    if set(ours[:r.finals]) != set(theirs[:len(finals)]) or ours[0] != theirs[0] or np.diff(ranks).max(initial=0) > 1e-4:
        bad += 1
        print('final paths differ:', path)
    edge = set(ours) ^ set(theirs)
    for k in edge:
        best, score = (both[k][1], both[k][3]) if k in both else (r.best[ours.index(k)], r.score[ours.index(k)])
        assert abs(best - score - GAP) < 0.01, (path, k)
    for i, k in enumerate(ours):
        if k in both:
            step, best, text, score, steps, sure = both[k]
            assert tuple(r.path(i)[1]) == steps, (path, k)
            assert abs(score - r.score[i]) < 2e-4 * len(rows), (path, k)
            off_search = max(off_search, abs(best - score - (r.best[i] - r.score[i])), np.abs(sure - r.path(i)[2]).max(initial=0))
            shared += 1
    lost += len(edge)

    # Three words' worth of tokens somewhere in the text, and changes of it.
    tokens, at, _ = r.path(0)
    tokens = [int(t) for t in tokens]
    for i in range(0, len(tokens) - 6, max(1, len(tokens) // 3)):
        start, end = int(at[i]), int(at[i + 5]) + 1
        text, before = tokens[i:i + 6], ([-1, 0] + tokens[:i])[-2:]
        texts = [text, text[:3] + text[4:], [], text[:2] + [9] + text[3:], [5] * (end - start + 1)]
        scores = z.score(r, start, end, before, texts)
        expected = np.array([forced(rows[start:end], masked[start:end], before, t) for t in texts])
        assert np.isneginf(scores[4]) and np.isneginf(expected[4])
        off_forced = max(off_forced, np.abs(scores[:4] - expected[:4]).max())
    r.close()
z.close()
print(f'{len(a.sounds)} sounds, {shared} paths the same, {lost} at the edge of the gap, {bad} with other final paths, '
      f'largest difference {off_search:.5f}, and {off_forced:.3f} of forced scores')
sys.exit(int(bad > 0 or off_search > 0.002 or off_forced > 0.2))
