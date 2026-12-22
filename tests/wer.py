"""wer.py cut SUPERVISIONS.jsonl SOUND.wav OUT N: cuts N clips to OUT/*.f32, with OUT/refs.json.
wer.py sherpa BUNDLE OUT: transcribes them with sherpa-onnx, one line for each clip.
wer.py score OUT/refs.json TEXTS...: each file's word error rate, and how much it differs from the first."""
import sys, re, json, glob, numpy as np
from pathlib import Path
kind, *a = sys.argv[1:]
def words(s): return re.sub(r"[^\w\s]", '', s.replace('־', ' ')).lower().split()
def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1): last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]
if kind == 'cut':
    import soundfile as sf
    rows = [json.loads(l) for l in open(a[0])]
    rows = [r for r in rows if 2 < r['duration'] < 20]
    rows = [rows[i * len(rows) // int(a[3])] for i in range(int(a[3]))]
    refs = {}
    for r in rows:
        x, _ = sf.read(a[1], start=round(r['start'] * 16000), frames=round(r['duration'] * 16000), dtype='float32')
        x.tofile(f"{a[2]}/{r['id']}.f32"); refs[r['id']] = r['text']
    json.dump(refs, open(a[2] + '/refs.json', 'w'), ensure_ascii=False)
    print(len(rows), 'clips', round(sum(r['duration'] for r in rows)), 's')
elif kind == 'sherpa':
    import sherpa_onnx as so
    d = Path(a[0]); live = bool(list(d.glob('encoder*chunk*')))
    p = {k: str(next(d.glob(k + '-*.onnx'))) for k in ('encoder', 'decoder', 'joiner')}
    p.update(tokens=str(d / 'tokens.txt'), num_threads=1, decoding_method='modified_beam_search', max_active_paths=4)
    rec = so.OnlineRecognizer.from_transducer(**p, model_type='zipformer2') if live else so.OfflineRecognizer.from_transducer(**p, model_type='transducer')
    for f in sorted(glob.glob(a[1] + '/*.f32')):
        x = np.concatenate([np.fromfile(f, 'f4'), np.zeros(25600 if live else 8000, 'f4')]); s = rec.create_stream()
        s.accept_waveform(16000, x)
        if live:
            s.input_finished()
            while rec.is_ready(s): rec.decode_stream(s)
            print(rec.get_result(s).strip())
        else:
            rec.decode_stream(s); print(s.result.text.strip())
else:
    refs = json.load(open(a[0])); names = sorted(refs, key=lambda n: n + '.f32')
    first = None
    for f in a[1:]:
        lines = open(f).read().split('\n')[:len(names)]; first = first or lines
        n = sum(len(words(refs[k])) for k in names)
        bad = sum(distance(words(refs[k]), words(l)) for k, l in zip(names, lines))
        off = sum(distance(words(x), words(l)) for x, l in zip(first, lines))
        print(f"{Path(f).name:22} WER {100 * bad / n:.2f}%  words unlike the first {100 * off / n:.2f}%  same lines {sum(x == l for x, l in zip(first, lines))}/{len(names)}")
