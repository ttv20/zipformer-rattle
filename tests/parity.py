"""parity.py BUNDLE SOUND.f32 DUMP: compares tests/dump.rs with torchaudio and ONNX Runtime."""
import sys, glob, numpy as np, torch, torchaudio, onnxruntime as ort
bundle, sound, dump = sys.argv[1:4]
x = torch.from_numpy(np.fromfile(sound, 'f4'))[None]
ref = torchaudio.compliance.kaldi.fbank(x, num_mel_bins=80, high_freq=-400, snip_edges=False, dither=0, energy_floor=0).numpy()
def show(name, a, b, base=None):
    d = np.abs(a - b)
    print(f'{name:9} {a.shape} max {d.max():.2e} mean {d.mean():.2e}  relative {np.linalg.norm(a-b)/np.linalg.norm(b):.2e}')
own = np.fromfile(dump + '.fbank', 'f4').reshape(-1, 80)
show('fbank', own, ref)
o = ort.SessionOptions(); o.intra_op_num_threads = 4
s = ort.InferenceSession(glob.glob(bundle + '/encoder*')[0], o, providers=['CPUExecutionProvider'])
def encode(f):
    if len(s.get_inputs()) == 2:
        return s.run(['encoder_out'], {'x': f[None], 'x_lens': np.array([len(f)], 'i8')})[0][0]
    names = [i.name for i in s.get_inputs()][1:]
    kinds = {'tensor(float)': 'f4', 'tensor(int64)': 'i8'}
    state = [np.zeros([d if isinstance(d, int) else 1 for d in i.shape], kinds[i.type]) for i in s.get_inputs()[1:]]
    meta = s.get_modelmeta().custom_metadata_map; chunk, size = int(meta['decode_chunk_len']), int(meta['T'])
    outs, at = [], 0
    while at + size <= len(f):
        r = s.run(None, {'x': f[None, at:at + size], **dict(zip(names, state))})
        outs.append(r[0][0]); state = r[1:]; at += chunk
    return np.concatenate(outs)
want = encode(own)
got = np.fromfile(dump + '.enc', 'f4').reshape(-1, 512)
show('encoder', got, want)
rng = np.random.default_rng(0)
show('ORT noise', encode(own + rng.normal(0, 1e-5, own.shape).astype('f4')), want)
