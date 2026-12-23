"""Convert icefall Zipformer2 INT8 ONNX bundles (encoder, decoder, joiner, tokens) to one .zfr file.

    python tools/convert.py BUNDLE_FOLDER... OUT.zfr      (needs onnx and numpy)

Weights keep their exact INT8 values and scales, so the engine reproduces ONNX Runtime's arithmetic.
The export leaves convolutions in floats. The large ones are rounded to INT8 here, each output by its own
scale, which costs less precision than what the export does to the other layers.
Works for offline and streaming exports, causal or not, and for those with a small added
network that repeats a frame where one isn't enough.

Of a second bundle, a streaming export of the same model, it takes only the output layer, as nothing else
differs. If the two were trained apart this says so, and the first one's weights serve both.
"""
import re, sys
from pathlib import Path
import numpy as np, onnx
from onnx import numpy_helper as nh
from zfr import matrix, save


def load(path):
    g = onnx.load(path)
    meta = {p.key: p.value for p in g.metadata_props}
    g = g.graph
    init = {i.name: nh.to_array(i) for i in g.initializer}
    users = {}
    for n in g.node:
        for i in n.input:
            users.setdefault(i, []).append(n)
    return meta, g, init, users


def linears(g, init, users):
    """Yield (weight i8 [K, N], scale, bias or None, bias name) in graph order."""
    made = {o: n for n in g.node for o in n.output}
    for n in g.node:
        if n.op_type != 'MatMulInteger':
            continue
        w = init[n.input[1]]
        assert w.dtype == np.int8 and init[n.input[3]].item() == 0, n.name
        cast, = users[n.output[0]]
        mul, = users[cast.output[0]]
        scales = made[[i for i in mul.input if i != cast.output[0]][0]]
        scale = [init[i] for i in scales.input if i in init][0].item()
        add = users[mul.output[0]][0]
        name = next((i for i in add.input if i in init), None) if add.op_type == 'Add' else None
        yield w, scale, init.get(name), name


def short(name):
    return re.sub(r'^encoder\.encoders\.(\d)\.(?:encoder\.)?layers\.(\d+)\.', r'\1.\2.', name)


def layers(t, g, init, users):
    """All that has a name, or its place in the order of the layers, which it returns as (stack, layer)."""
    pos = []
    for w, s, b, name in linears(g, init, users):
        if name is None:
            pos.append((w, s))
        else:
            if name == 'encoder_embed.out.bias':  # the export flattens [channel, frequency], and the engine [frequency, channel]
                w = w.reshape(128, 19, -1).swapaxes(0, 1).reshape(w.shape)
            matrix(t, short(name).removesuffix('.bias'), w, s, b)
    order = sorted({tuple(map(int, k.split('.')[:2])) for k in t if re.match(r'\d\.\d', k)})
    assert len(pos) == len(order)
    for (s, l), (w, scale) in zip(order, pos):
        matrix(t, f'{s}.{l}.pos', w, scale, None)
    for k, v in init.items():
        if v.dtype == np.float32 and re.match(r'encoder', k) and short(k) not in t and not k.endswith('_proj.bias'):
            # Depthwise kernels are [place, channel]. Others map the [time, frequency, channel] of a patch.
            if v.ndim > 2:
                v = v.reshape(len(v), -1).T if 'depthwise' in k else v.transpose(2, 3, 1, 0).reshape(-1, len(v))
            t[short(k)] = v
    for key in ('conv.7', 'convnext.pointwise_conv1', 'convnext.pointwise_conv2'):
        key = 'encoder_embed.' + key
        w = t.pop(key + '.weight')
        scale = np.maximum(np.abs(w).max(0), np.float32(1e-9)) / np.float32(127)
        matrix(t, key, np.rint(w / scale).astype('i1'), scale, t.pop(key + '.bias'))
    return order


def plain_kernels(t):
    """The offline export of a model that wasn't trained to stream has one kernel in each convolution, which
    the engine takes as a chunk's, with nothing causal and nothing to add near the edges."""
    for k in [k for k in t if k.endswith('depthwise_conv.weight') and 'conv_module' in k]:
        k, w, b = k.removesuffix('.weight'), t.pop(k), t.pop(k.removesuffix('weight') + 'bias')
        t.update({k + '.chunkwise_conv.weight': w, k + '.chunkwise_conv.bias': b, k + '.causal_conv.weight': w[:len(w) // 2 + 1] * 0,
                  k + '.causal_conv.bias': b * 0, k.replace('depthwise_conv', 'left'): w * 0, k.replace('depthwise_conv', 'right'): w * 0})


def plain_norms(t, init, users):
    """The offline export computed its norms' e^log_scale, which ends as the only number that multiplies them."""
    for k in [k for k in t if re.search(r'norm\.bias$', k) and k.removesuffix('bias') + 'log_scale' not in t]:
        full = next(i for i in init if i.endswith('norm.bias') and short(i) == k)
        node = users[full][0]
        while not (node.op_type == 'Mul' and (scale := [init[i] for i in node.input if i in init])):
            node = users[node.output[0]][0]
        t[k.removesuffix('bias') + 'log_scale'] = np.log(scale[0]).astype('f4')


def edges(t, init, order):
    """The edge scales of each chunkwise convolution lost their names: [left, right], in graph order.
    The offline graph reads them inside an If, so take the anonymous [channels, kernel] tensors by number."""
    found = sorted((int(re.search(r'\d+$', k)[0]), v) for k, v in init.items()
                   if re.fullmatch(r'(onnx::\w+_)?\d+', k) and v.ndim == 2 and v.dtype == np.float32 and v.shape[1] % 2 == 1)
    assert len(found) in (0, 4 * len(order)), len(found)
    for i, (s, l) in enumerate(order if found else []):
        for m in (0, 1):
            for e, side in enumerate(('left', 'right')):
                v = found[4 * i + 2 * m + e][1]
                assert v.T.shape == t[f'{s}.{l}.conv_module{m+1}.depthwise_conv.chunkwise_conv.weight'].shape
                t[f'{s}.{l}.conv_module{m+1}.{side}'] = v.T


def halvings(t, g, init, stacks):
    """The weights of the frames that each stack joins, and how many frames those are."""
    down = [init[i].ravel() for n in g.node if n.op_type == 'Mul' for i in n.input
            if i in init and init[i].ndim == 3 and init[i].shape[1:] == (1, 1)]
    if not down:  # some exports leave the softmax to the graph
        down = [init[k] for k in (*(f'encoder.encoders.{s}.downsample.bias' for s in range(1, stacks)), 'encoder.downsample_output.bias')]
        down = [np.exp(v - v.max()) / np.exp(v - v.max()).sum() for v in down]
    assert len(down) == stacks
    for s, v in enumerate(down):
        t[f'down.{s + 1}'] = v
    return [len(v) for v in down[:-1]]


def adaptive(t, g, init):
    """Any adaptive extra frame: emitted where a small network's first logit passes a threshold."""
    if 'conditional_block.0.bias' in init:
        dense = [init[i] for n in g.node if n.op_type == 'MatMul' for i in n.input if i in init]
        level = next(n for n in g.node if n.op_type == 'GreaterOrEqual' and 'conditional_' in n.output[0])
        const = {n.output[0]: nh.to_array(n.attribute[0].t) for n in g.node if n.op_type == 'Constant'}
        t.update({'extra.w0': dense[-2], 'extra.b0': init['conditional_block.0.bias'], 'extra.w1': dense[-1],
                  'extra.b1': init['conditional_block.3.bias'], 'extra.level': const[level.input[1]].reshape(1)})


def encoder(t, meta, g, init, users):
    order = layers(t, g, init, users)
    plain_kernels(t)
    plain_norms(t, init, users)
    edges(t, init, order)
    stacks = order[-1][0] + 1
    factors = halvings(t, g, init, stacks)
    adaptive(t, g, init)
    # The attention's shape, from the weights: in_proj makes heads * (2 * 32 + 4), pos makes heads * 4.
    heads = [t[f'{s}.0.pos.w'].shape[1] // 4 for s in range(stacks)]
    for s, l in order:
        sizes = [t[f'{s}.{l}.{k}.in_proj.w'].shape[1] / heads[s] for k in ('self_attn_weights', 'self_attn1', 'self_attn2')]
        assert sizes == [68, 12, 12], f'the engine takes heads of 32, 4 and 12 numbers, not {sizes}'
    stream = 'decode_chunk_len' in meta
    chunk = int(meta['decode_chunk_len']) if stream else 0
    left = int(meta['left_context_len'].split(',')[0]) if stream else 0
    t['config'] = np.array([stacks, chunk, left, *(sum(a == s for a, _ in order) for s in range(stacks)), *heads, 1, *factors], 'i4')


def decoder(t, g, init, users):
    (w, s, b, _), = linears(g, init, users)
    matrix(t, 'decoder_proj', w, s, b)
    base = next(k for k in init if 'embedding.weight' in k).removesuffix('_quantized').removesuffix('_scale').removesuffix('_zero_point')
    t['embedding'] = init[base] if base in init else ((init[base + '_quantized'].astype('f4') - init[base + '_zero_point'].item()) * init[base + '_scale'].item()).astype('f4')
    t['decoder_conv'] = init['decoder.conv.weight']


def joiner(t, g, init, users):
    (w, s, b, _), = linears(g, init, users)
    matrix(t, 'joiner', w, s, b)
    if 'extra_mask' in init:
        t['extra.mask'] = init['extra_mask'].ravel()


def convert(folder):
    folder, t = Path(folder), {}
    part = lambda k: load(min(folder.glob(k + '-*.onnx'), key=lambda p: 'int8' not in p.name))
    encoder(t, *part('encoder'))
    decoder(t, *part('decoder')[1:])
    joiner(t, *part('joiner')[1:])
    # Token texts, joined by newlines in the order of their ids.
    rows = [l.rsplit(None, 1) for l in (folder / 'tokens.txt').read_text(encoding='utf8').splitlines()]
    names = {int(r[-1]): r[0] if len(r) == 2 else ' ' for r in rows}
    t['tokens'] = np.frombuffer('\n'.join(names[i] for i in range(len(names))).encode(), 'u1')
    return t


def main(*folders, out):
    t, *more = map(convert, folders)
    for live in more:
        unlike = [k for k in t if k != 'config' and not k.startswith('encoder_proj') and not np.array_equal(t[k], live.get(k))]
        if unlike:
            print(f'{len(unlike)} of {len(t)} tensors differ between the bundles. The first one serves both.')
        t.update({'live.' + k: v for k, v in live.items() if k == 'config' or k.startswith('encoder_proj')})
    print(out, len(t), 'tensors', save(t, out), 'bytes', t['config'].tolist())


main(*sys.argv[1:-1], out=sys.argv[-1])
