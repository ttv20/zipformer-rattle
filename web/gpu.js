// The encoder on a GPU, by WebGPU, for the last 20 seconds of whole recordings. The features and the search stay in WebAssembly.
//
//   const gpu = await Gpu.load(engine)   // undefined if there is none, or if it is slower than the processor or inexact
//   const stream = engine.stream(6); stream.push(samples); await stream.finish(gpu); stream.text; stream.end()
//
// It takes the weights from the engine's memory, and 140 MB or more of the GPU's. Loading takes one to three seconds, mostly
// without holding up this thread, so that the engine can already transcribe meanwhile.

const LONGEST = 2048 // frames of 20 ms. The attention's weights grow with the square of the length.
const range = n => [...Array(n).keys()]
const cat = (n, f) => range(n).map(f).join('\n')

const ACTIVATIONS = `
fn softplus(v: vec4f) -> vec4f { return max(v, vec4f(0)) + log(1 + exp(-abs(v))); }
fn swoosh_l(x: vec4f) -> vec4f { return softplus(x - 4) - 0.08 * x - 0.035; }
fn swoosh_r(x: vec4f) -> vec4f { return softplus(x - 1) - 0.08 * x - 0.3132617; }
fn sigmoid(x: vec4f) -> vec4f { return 1 / (1 + exp(-x)); }
fn wide_tanh(x: vec4f) -> vec4f { return tanh(clamp(x, vec4f(-20), vec4f(20))); }`

/**
 * The shaders: [name, whole numbers they take, buffers and textures, workgroup, code, code outside of main]. Four channels are
 * one `H`, of 16 bits if the GPU has those. `g` counts all invocations and `l` those of the workgroup. A buffer is
 * read-only with 'r', and 'u' and 'f' are textures, whose reads the caches of phones' GPUs are made for.
 */
function shaders(H) {
  const all = []
  // INT8 matrix products. Each invocation makes 4 rows of 8 columns. They differ in what they do with the result `v`,
  // [row][4 columns], where `at` is its place. The columns are neighbors, or with `apart` one of each part of the row.
  const product = (name, columns, extra, write, { out = H, apart = false } = {}) => {
    const each = f => cat(4, r => cat(columns, c => f(r, c)))
    all.push([name, ['K', 'N', 'T'], [['x', 'r', 'u32'], ['w', 'u'], ['by', 'r', 'vec4f'], ['q', 'r', 'vec2f'], ['y', '', out], ...extra], [8, 8, 1], `
      let part = N / ${columns}; let t = g.y * 4; if (g.x >= part || t >= T) { return; }
      ${cat(columns, c => `let n${c} = ${apart ? `g.x + ${c} * part` : `g.x * ${columns} + ${c}`};`)}
      ${each((r, c) => `var o${r}${c} = vec4i();`)}
      for (var k = 0; k < K; k++) {
        ${cat(4, r => `let a${r} = x[(t + ${r}) * K + k];`)}
        ${cat(columns, c => `let w${c} = textureLoad(w, vec2i(k * 4 + n${c} % 4, n${c} / 4), 0);`)}
        ${each((r, c) => `o${r}${c} += vec4i(${range(4).map(i => `dot4I8Packed(w${c}[${i}], a${r})`)});`)}
      }
      ${each((r, c) => `let v${r}${c} = vec4f(o${r}${c} + (128 - i32(q[t + ${r}].y)) * bitcast<vec4i>(by[2 * N + n${c}])) * (q[t + ${r}].x * by[n${c}]) + by[N + n${c}];`)}
      ${cat(4, r => write(r))}`])
  }
  const both = f => r => cat(2, c => `{ let at = (t + ${r}) * N + n${c}; y[at] = ${f(`v${r}${c}`)}; }`)
  product('plain', 2, [], both(v => `${H}(${v})`))
  product('rows', 2, [], both(v => v), { out: 'vec4f' })
  product('swoosh', 2, [], both(v => `${H}(swoosh_l(${v}))`))
  product('add', 2, [], both(v => `${H}(${v} + vec4f(y[at]))`))
  product('sum', 2, [['x0', 'r', H]], both(v => `${H}(${v} + vec4f(x0[at]))`))
  product('glu', 2, [], r => `y[(t + ${r}) * part + n0] = ${H}(v${r}0 * sigmoid(v${r}1));`, { apart: true })
  product('mix', 3, [['gate', '', H]], r => `y[(t + ${r}) * part + n0] = ${H}(v${r}1 * wide_tanh(v${r}0)); gate[(t + ${r}) * part + n0] = ${H}(v${r}2);`, { apart: true })

  // A row to a workgroup's line of 16 invocations, four lines at once. `gather` combines what each has found.
  const LINE = [16, 4, 1], shared = type => `var<workgroup> m: array<${type}, 64>;`
  const gather = (mine, start, combine, all = 'var all') => `m[l.y * 16 + l.x] = ${mine}; workgroupBarrier();
      ${all} = ${start}; for (var i = 0; i < 16; i++) { let v = m[l.y * 16 + i]; all = ${combine}; } workgroupBarrier();`
  // Each row to 8 bits by its own range. `q` gets the step and the zero.
  all.push(['quantize', ['K', 'T'], [['x', 'r', H], ['y', '', 'u32'], ['q', '', 'vec2f']], LINE, `
      let t = g.y; let live = t < T; var lo = ${H}(); var hi = ${H}();
      if (live) { for (var k = l.x; k < K; k += 16) { let v = x[t * K + k]; lo = min(lo, v); hi = max(hi, v); } }
      ${gather('vec2f(f32(min(min(lo.x, lo.y), min(lo.z, lo.w))), f32(max(max(hi.x, hi.y), max(hi.z, hi.w))))', 'vec2f()', 'vec2f(min(all.x, v.x), max(all.y, v.y))')}
      if (!live) { return; }
      let step = max((all.y - all.x) / 255, 1e-9); let zero = round(-all.x / step); if (l.x == 0) { q[t] = vec2f(step, zero); }
      for (var k = l.x; k < K; k += 16) {
        let v = vec4u(clamp(vec4i(round(vec4f(x[t * K + k]) / step) + zero - 128), vec4i(-128), vec4i(127))) & vec4u(255);
        y[t * K + k] = v.x | (v.y << 8) | (v.z << 16) | (v.w << 24);
      }`, shared('vec2f')])
  // Each frame's query times each source's key, plus its query of positions times the encoding of their distance.
  all.push(['scores', ['heads', 'T', 'middle', 'distances'], [['a', 'r', H], ['near', 'r', 'vec4f'], ['y', '', 'vec4f']], [8, 8, 1], `
      let S = (T + 3) / 4; let s = g.x * 4; let t = g.y * 4; let h = g.z; if (g.x >= S || t >= T) { return; }
      let row = heads * 17; let k = s * row + (heads + h) * 8; var o: array<vec4f, 4>;
      for (var j = 0; j < 8; j++) {
        ${cat(4, i => `let k${i} = a[k + ${i} * row + j];`)}
        ${cat(4, r => `{ let q = a[(t + ${r}) * row + h * 8 + j]; o[${r}] += vec4f(${H}(dot(q, k0), dot(q, k1), dot(q, k2), dot(q, k3))); }`)}
      }
      ${cat(4, r => `{ let q = vec4f(a[(t + ${r}) * row + heads * 16 + h]); let d = h * distances + middle + s - t - ${r};
        y[(h * S * 4 + t + ${r}) * S + g.x] = o[${r}] + vec4f(dot(q, near[d]), dot(q, near[d + 1]), dot(q, near[d + 2]), dot(q, near[d + 3])); }`)}`])
  all.push(['softmax', ['T', 'rows'], [['x', 'r', 'vec4f'], ['y', '', H]], LINE, `
      let S = (T + 3) / 4; let live = g.y < rows; let row = g.y * S; let id = vec4i(0, 1, 2, 3); var a = vec4f(-1e30);
      if (live) { for (var k = l.x; k < S; k += 16) { a = max(a, select(vec4f(-1e30), x[row + k], id + 4 * k < vec4i(T))); } }
      ${gather('max(max(a.x, a.y), max(a.z, a.w))', '-1e30', 'max(all, v)')}
      let top = all; a = vec4f();
      if (live) { for (var k = l.x; k < S; k += 16) { a += select(vec4f(), exp(max(x[row + k] - top, vec4f(-80))), id + 4 * k < vec4i(T)); } }
      ${gather('a.x + a.y + a.z + a.w', '0.0', 'all + v', 'all')}
      if (live) { for (var k = l.x; k < S; k += 16) { y[row + k] = ${H}(select(vec4f(), exp(max(x[row + k] - top, vec4f(-80))) / all, id + 4 * k < vec4i(T))); } }`, shared('f32')])
  // The attention's weights times values: each head's own, or all by the first head's and then gated.
  for (const [name, head, gate] of [['attend', 'n / 3', ''], ['attend_gated', '0', ' * gate[at]']]) {
    all.push([name, ['T', 'V'], [['a', 'r', H], ['v', 'r', H], ['y', '', H], ...(gate ? [['gate', 'r', H]] : [])], [8, 8, 1], `
      let n = g.x; let t = g.y * 4; if (n >= V || t >= T) { return; } let S = (T + 3) / 4; let row = (${head} * S * 4 + t) * S;
      ${cat(4, r => `var o${r} = ${H}();`)} var i = n;
      for (var s = 0; s < S; s++) {
        ${cat(4, j => `let v${j} = v[i + ${j} * V];`)} i += 4 * V;
        ${cat(4, r => `{ let b = a[row + ${r} * S + s]; o${r} += v0 * b.x + v1 * b.y + v2 * b.z + v3 * b.w; }`)}
      }
      ${cat(4, r => `{ let at = (t + ${r}) * V + n; y[at] = o${r}${gate}; }`)}`])
  }
  // The depthwise convolution over time. `w` has the causal kernel, the chunk's and their sum, and `edges` what is
  // added to the scale of the chunk's near the start and the end.
  all.push(['convolve', ['T', 'D', 'K'], [['x', 'r', H], ['w', 'f'], ['edges', 'f'], ['bias', 'r', 'vec4f'], ['y', '', H]], [8, 8, 1], `
      let c = g.x; let t = g.y; if (c >= D || t >= T) { return; } let half = K / 2; let first = (t - half) * D + c; var v: vec4f;
      if (t >= K && t + K < T) {
        var a = ${H}(); for (var k = 0; k < K; k++) { a += x[first + k * D] * ${H}(textureLoad(w, vec2i(k, c + 2 * D), 0)); }
        v = vec4f(a) + bias[c] + bias[D + c];
      } else {
        var a = ${H}(); var b = ${H}();
        for (var k = max(0, half - t); k < min(K, T - t + half); k++) {
          a += x[first + k * D] * ${H}(textureLoad(w, vec2i(k, c), 0)); b += x[first + k * D] * ${H}(textureLoad(w, vec2i(k, c + D), 0));
        }
        var scale = vec4f(1);
        if (t < K) { scale += textureLoad(edges, vec2i(t, c), 0); } if (t + K >= T) { scale += textureLoad(edges, vec2i(t + K - T, c + D), 0); }
        v = vec4f(a) + bias[c] + (vec4f(b) + bias[D + c]) * scale;
      }
      y[t * D + c] = ${H}(swoosh_r(v));`])
  all.push(['skip', ['D', 'T'], [['start', 'r', H], ['x', '', H], ['scale', 'r', 'vec4f']], [8, 8, 1], `
      if (g.x >= D || g.y >= T) { return; } let at = g.y * D + g.x; let s = vec4f(start[at]); x[at] = ${H}(s + (vec4f(x[at]) - s) * scale[g.x]);`])
  // BiasNorm, whose bias, gain and scale are in `by`, and what skips the whole layer.
  all.push(['norm', ['D', 'T'], [['x', 'r', H], ['by', 'r', 'vec4f'], ['start', 'r', H], ['y', '', H]], LINE, `
      let row = g.y * D; let live = g.y < T; var a = 0.0;
      if (live) { for (var c = l.x; c < D; c += 16) { let d = vec4f(x[row + c]) - by[c]; a += dot(d, d); } }
      ${gather('a', '0.0', 'all + v')}
      let gain = by[2 * D].x * inverseSqrt(all / f32(D * 4));
      if (live) { for (var c = l.x; c < D; c += 16) { let s = vec4f(start[row + c]); y[row + c] = ${H}(s + (vec4f(x[row + c]) * gain - s) * by[D + c]); } }`, shared('f32')])
  // Between the stacks: fewer frames, or as many as before. The next stack may have more channels, which start as zeros.
  all.push(['shrink', ['X', 'T', 'D', 'F'], [['x', 'r', H], ['y', '', H], ['w', 'r', 'f32']], [8, 8, 1], `
      if (g.x >= D || g.y * F >= T) { return; } var a = vec4f();
      if (g.x < X) { for (var k = 0; k < F; k++) { a += vec4f(x[min(g.y * F + k, T - 1) * X + g.x]) * w[k]; } } y[g.y * D + g.x] = ${H}(a);`])
  all.push(['grow', ['X', 'T', 'D', 'F'], [['x', 'r', H], ['small', 'r', H], ['scale', 'r', 'vec4f'], ['y', '', H]], [8, 8, 1], `
      if (g.x >= D || g.y >= T) { return; } var a = vec4f(); if (g.x < X) { a = vec4f(x[g.y * X + g.x]); }
      y[g.y * D + g.x] = ${H}(a + (vec4f(small[g.y / F * D + g.x]) - a) * scale[g.x]);`])
  // The end: each channel is from the last stack that has it, and two frames become one.
  all.push(['join', ['T'], [['a', 'r', H], ['b', 'r', H], ['c', 'r', H], ['y', '', H], ['w', 'r', 'f32']], [8, 8, 1], `
      if (g.x >= 128 || g.y * 2 >= T) { return; } y[g.y * 128 + g.x] = ${H}(last(2 * g.y, g.x) * w[0] + last(min(2 * g.y + 1, T - 1), g.x) * w[1]);`,
    'fn last(t: i32, n: i32) -> vec4f { if (n < 64) { return vec4f(c[t * 64 + n]); } if (n < 96) { return vec4f(b[t * 96 + n]); } return vec4f(a[t * 128 + n]); }'])
  // The convolutions that halve the frame rate, on [frames, frequencies, channels]. The first pads the 80 bands.
  all.push(['conv_first', ['T'], [['x', 'r', 'f32'], ['w', 'f'], ['bias', 'r', 'vec4f'], ['y', '', H]], [2, 8, 4], `
      if (g.y >= 80 || g.z >= T) { return; } var o = vec4f();
      for (var i = 0; i < 3; i++) { for (var j = max(0, 1 - g.y); j < min(3, 81 - g.y); j++) { o += x[(g.z + i) * 80 + g.y + j - 1] * textureLoad(w, vec2i(i * 3 + j, g.x), 0); } }
      y[(g.z * 80 + g.y) * 2 + g.x] = ${H}(swoosh_r(o + bias[g.x]));`])
  all.push(['conv', ['F', 'C', 'step', 'D', 'P', 'T'], [['x', 'r', H], ['w', 'f'], ['bias', 'r', 'vec4f'], ['y', '', H]], [8, 4, 2], `
      if (g.x >= D || g.y >= P || g.z >= T) { return; } var o = ${H}();
      for (var i = 0; i < 3; i++) { for (var k = 0; k < 3 * C; k++) {
        let a = x[((g.z * step + i) * F + g.y * 2) * C + k]; let at = (i * 3 * C + k) * 4;
        o += ${range(4).map(j => `a[${j}] * ${H}(textureLoad(w, vec2i(at + ${j}, g.x), 0))`).join(' + ')};
      } }
      y[(g.z * P + g.y) * D + g.x] = ${H}(swoosh_r(vec4f(o) + bias[g.x]));`])
  all.push(['conv_depth', ['T'], [['x', 'r', H], ['w', 'f'], ['bias', 'r', 'vec4f'], ['y', '', H]], [8, 8, 1], `
      if (g.y >= 19 || g.z >= T) { return; } var o = ${H}();
      for (var i = max(0, 3 - g.z); i < min(7, T + 3 - g.z); i++) { for (var j = max(0, 3 - g.y); j < min(7, 22 - g.y); j++) {
        o += x[((g.z + i - 3) * 19 + g.y + j - 3) * 32 + g.x] * ${H}(textureLoad(w, vec2i(i * 7 + j, g.x), 0));
      } }
      y[(g.z * 19 + g.y) * 32 + g.x] = ${H}(vec4f(o) + bias[g.x]);`])
  return all
}

export class Gpu {
  /** `engine` is a `Zfr`. */
  static async load(engine, gpu = globalThis.navigator?.gpu) {
    let it
    try {
      const adapter = await gpu?.requestAdapter({ powerPreference: 'high-performance' })
      if (!adapter || adapter.info?.isFallbackAdapter || !gpu.wgslLanguageFeatures?.has('packed_4x8_integer_dot_product')) return
      const { maxStorageBufferBindingSize, maxBufferSize } = adapter.limits, half = adapter.features.has('shader-f16')
      it = new Gpu(await adapter.requestDevice({ requiredFeatures: half ? ['shader-f16'] : [], requiredLimits: { maxStorageBufferBindingSize, maxBufferSize } }), half)
      await it.checked(async () => { await it.compile(); it.read(engine) })
      if (await it.good(engine)) return it
    } catch (error) { console.debug('no encoder on this GPU:', error.message) }
    it?.close()
  }

  constructor(device, half) {
    Object.assign(this, { device, half, size: half ? 2 : 4, kernels: {}, frames: 0, last: Promise.resolve() })
  }

  close() { this.device.destroy() }

  /** Runs `f`, and throws if the GPU has complained about it. */
  async checked(f) {
    const kinds = ['validation', 'out-of-memory', 'internal']
    for (const kind of kinds) this.device.pushErrorScope(kind)
    let result, error
    try { result = await f() } catch (e) { error = e }
    for (const _ of kinds) error = await this.device.popErrorScope() ?? error
    if (error) {
      this.frames = 0 // its buffers may not be there
      throw error
    }
    return result
  }

  async compile() {
    const { device } = this, visibility = 4 // GPUShaderStage.COMPUTE
    await Promise.all(shaders(this.half ? 'vec4<f16>' : 'vec4f').map(async ([name, numbers, bindings, group, body, outside = '']) => {
      const texture = kind => kind == 'u' || kind == 'f'
      const code = `${this.half ? 'enable f16;' : ''}
        @group(0) @binding(0) var<uniform> numbers: array<vec4i, 2>;
        ${bindings.map(([n, kind, type], i) => `@group(0) @binding(${i + 1}) var${texture(kind) ? ` ${n}: texture_2d<${kind}32>` : `<storage, ${kind ? 'read' : 'read_write'}> ${n}: array<${type}>`};`).join('\n')}
        ${ACTIVATIONS}
        ${outside}
        @compute @workgroup_size(${group}) fn main(@builtin(global_invocation_id) global: vec3u, @builtin(local_invocation_id) local: vec3u) {
          let g = vec3i(global); let l = vec3i(local);
          ${numbers.map((n, i) => `let ${n} = numbers[${i >> 2}][${i % 4}];`).join(' ')}
          ${body}
        }`
      const layout = device.createBindGroupLayout({ entries: [
        { binding: 0, visibility, buffer: { hasDynamicOffset: true, minBindingSize: 32 } },
        ...bindings.map(([, kind], i) => ({ binding: i + 1, visibility, ...(texture(kind)
          ? { texture: { sampleType: kind == 'u' ? 'uint' : 'unfilterable-float' } } : { buffer: { type: kind ? 'read-only-storage' : 'storage' } }) })),
      ] })
      const pipeline = await device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } })
      this.kernels[name] = { pipeline, layout, group, bound: new Map() }
    }))
  }

  buffer(size, usage = 128 | 8) { // STORAGE | COPY_DST
    const buffer = this.device.createBuffer({ size: Math.ceil(size / 16) * 16, usage })
    buffer.label = `${this.made = (this.made ?? 0) + 1}`
    return buffer
  }

  /** Puts one array after another in a buffer. */
  filled(...parts) {
    const buffer = this.buffer(parts.reduce((n, p) => n + p.byteLength, 0))
    let at = 0
    for (const part of parts) { this.device.queue.writeBuffer(buffer, at, part); at += part.byteLength }
    return buffer
  }

  /** A texture of four 32-bit numbers in each place. */
  texture(format, width, height, data) {
    const texture = this.device.createTexture({ size: [width, height], format, usage: 4 | 2 }) // TEXTURE_BINDING | COPY_DST
    this.device.queue.writeTexture({ texture }, data, { bytesPerRow: width * 16 }, [width, height])
    const view = texture.createView()
    view.label = `${this.made = (this.made ?? 0) + 1}`
    return view
  }

  /** Copies the weights out of the engine's memory. tools/zfr.py describes the file. */
  read({ x, memory, engine }) {
    const from = x.zfr_file(engine), bytes = (at, n) => new Uint8Array(memory.buffer, from + at, n).slice()
    const view = new DataView(memory.buffer, from), tensors = {}
    for (let at = 8, left = view.getUint32(4, true); left--; at += 8) {
      const length = view.getUint8(at), name = new TextDecoder().decode(bytes(at + 1, length))
      at += 1 + length
      const dims = range(view.getUint8(at + 1)).map(i => view.getUint32(at + 2 + 4 * i, true))
      at += 2 + 4 * dims.length
      tensors[name] = { dims, at: view.getUint32(at, true) }
    }
    const floats = name => { const { dims, at } = tensors[name]; return new Float32Array(bytes(at, 4 * dims.reduce((a, b) => a * b, 1)).buffer) }
    const whole = name => new Int32Array(floats(name).buffer)
    /** An INT8 matrix as it is in the file: panels of 16 columns, in them groups of 4 inputs, and in those each column's. */
    const matrix = name => {
      const [k, n] = tensors[name].dims, inputs = Math.ceil(k / 4), panels = Math.ceil(n / 16), codes = bytes(tensors[name].at, inputs * panels * 64)
      if (x.zfr_group() == 2) { // plain WebAssembly has swapped pairs of them
        const now = new Uint16Array(codes.buffer), was = now.slice()
        for (let at = 0; at < was.length; at += 32) for (let i = 0; i < 16; i++) { now[at + 2 * i] = was[at + i]; now[at + 2 * i + 1] = was[at + 16 + i] }
      }
      return { inputs, panels, codes }
    }
    const linear = name => {
      const { inputs, panels, codes } = matrix(name + '.w')
      return { K: inputs, N: panels * 4, w: this.texture('rgba32uint', inputs * 4, panels, codes), by: this.filled(floats(name + '.s'), floats(name + '.b'), whole(name + '.sums')) }
    }
    /** The same, or one that the file has in floats, as [inputs, outputs] of floats. */
    const plain = name => {
      if (tensors[name + '.weight']) return [...tensors[name + '.weight'].dims, floats(name + '.weight')]
      const [k, n] = tensors[name + '.w'].dims, { inputs, codes } = matrix(name + '.w'), scale = floats(name + '.s'), signed = new Int8Array(codes.buffer)
      return [k, n, Float32Array.from({ length: k * n }, (_, at) => {
        const i = Math.floor(at / n), j = at % n
        return signed[((j >> 4) * inputs + (i >> 2)) * 64 + j % 16 * 4 + i % 4] * scale[j]
      })]
    }
    /** Matrices of `n` columns and at most `k` rows, one below the other: four columns are a texture's row. */
    const image = (k, n, ...parts) => {
      const all = new Float32Array(k * n * parts.length)
      parts.forEach((part, p) => part.forEach((v, at) => { const j = at % n; all[((p * n / 4 + (j >> 2)) * k + Math.floor(at / n)) * 4 + j % 4] = v }))
      return this.texture('rgba32float', k, n / 4 * parts.length, all)
    }
    const kernel = name => { const [k, n, w] = plain(name); return image(k, n, w) }
    const feed = name => ({ up: linear(name + '.in_proj'), down: linear(name + '.out_proj') })
    const conv = name => {
      const part = p => floats(`${name}.depthwise_conv.${p}`), [K, D] = tensors[`${name}.depthwise_conv.chunkwise_conv.weight`].dims
      const causal = new Float32Array(K * D), chunk = part('chunkwise_conv.weight')
      causal.set(part('causal_conv.weight'))
      return { ...feed(name), K, w: image(K, D, causal, chunk, chunk.map((v, i) => v + causal[i])), edges: image(K, D, floats(name + '.left'), floats(name + '.right')),
        bias: this.filled(part('causal_conv.bias'), part('chunkwise_conv.bias')) }
    }
    const norm = (name, scale) => { const bias = floats(name + '.bias'); return this.filled(bias, scale ?? bias.map(() => 1), floats(name + '.log_scale').map(Math.exp)) }

    const config = whole('config'), count = config[0]
    this.stacks = range(count).map(s => ({
      heads: config[3 + count + s], F: config[3 + 2 * count + s], D: tensors[`${s}.0.norm.bias`].dims[0] / 4,
      down: s && this.filled(floats(`down.${s}`)), scale: s && this.filled(floats(`encoder.encoders.${s}.out_combiner.bypass_scale`)),
      layers: range(config[3 + s]).map(i => {
        const q = `${s}.${i}.`
        return { ask: linear(q + 'self_attn_weights.in_proj'), positions: [plain(q + 'pos'), floats(q + 'pos.b')], mix: feed(q + 'nonlin_attention'),
          feeds: [1, 2, 3].map(j => feed(`${q}feed_forward${j}`)), values: [1, 2].map(j => feed(`${q}self_attn${j}`)), convs: [1, 2].map(j => conv(`${q}conv_module${j}`)),
          middle: this.filled(floats(q + 'bypass_mid.bypass_scale')), norm: norm(q + 'norm', floats(q + 'bypass.bypass_scale')) }
      }),
    }))
    const e = 'encoder_embed.', first = (name, bias) => ({ w: kernel(e + name), bias: this.filled(floats(`${e}${name}.${bias}`)) })
    this.embed = { convs: [first('conv.0', 'bias'), first('conv.4', 'bias'), first('conv.7', 'b')], depth: first('convnext.depthwise_conv', 'bias'),
      wide: linear(e + 'convnext.pointwise_conv1'), narrow: linear(e + 'convnext.pointwise_conv2'), out: linear(e + 'out'), norm: norm(e + 'out_norm') }
    this.down = this.filled(floats(`down.${count}`))
    this.out = linear('encoder_proj')
    this.numbers = new Int32Array(1024 * 64)
    this.uniforms = this.buffer(this.numbers.byteLength, 64 | 8) // UNIFORM | COPY_DST
  }

  /** Makes the buffers for recordings of up to `frames`. */
  room(frames) {
    if (frames <= this.frames) return
    frames = Math.max(1024, 2 ** Math.ceil(Math.log2(frames)))
    for (const buffer of Object.values(this.at ?? {}).flat()) buffer.destroy()
    for (const kernel of Object.values(this.kernels)) kernel.bound.clear()
    const T = frames + 8, image = T * 19, of = f => Math.max(...this.stacks.map(k => f(k, Math.ceil(frames / k.F) + 8)))
    const rows = of((k, t) => t * k.D * 4), square = of((k, t) => k.heads * t * t), make = n => this.buffer(n * this.size)
    this.at = {
      features: this.buffer((2 * T + 8) * 80 * 4), images: [make(2 * T * 80 * 8), make(T * 39 * 32), make(image * 128), make(image * 128)],
      // What a layer passes from one product to the next, and its rows.
      a: make(Math.max(image * 384, rows * 4)), b: make(Math.max(image * 128, rows * 4)), y: make(rows), gate: make(rows), values: make(rows), asked: make(of((k, t) => t * k.heads * 68)),
      codes: this.buffer(Math.max(image * 384, rows * 4)), ranges: this.buffer(image * 8), scores: this.buffer(square * 4), weights: make(square),
      turns: [make(rows), make(rows)], stacks: range(7).map(i => make(T * (i ? this.stacks[i - 1].D * 4 : 192))),
      out: this.buffer(T / 2 * 512 * 4, 128 | 4), result: this.buffer(T / 2 * 512 * 4, 1 | 8), // STORAGE | COPY_SRC, MAP_READ | COPY_DST
      near: [],
    }
    // The encodings of the distances from -frames, as in encoder.rs, times each layer's matrix.
    const root = Math.sqrt(48), encodings = range(2 * T).map(i => {
      const d = i - T, near = Math.sign(d) * root * Math.log(Math.abs(d) / root + 1), angle = Math.atan(near * 2 * Math.PI / 48)
      return range(48).map(j => j == 47 ? 1 : j % 2 ? Math.sin(angle * (j + 1) / 2) : Math.cos(angle * (j / 2 + 1)))
    })
    for (const k of this.stacks) {
      k.middle = Math.ceil(frames / k.F) + 4
      for (const layer of k.layers) {
        const [[, n, w], bias] = layer.positions, distances = 2 * k.middle + 4, near = new Float32Array(n * distances)
        for (let i = 0; i < distances; i++) {
          const encoding = encodings[i - k.middle + T]
          for (let j = 0; j < n; j++) {
            let sum = bias[j]
            for (let z = 0; z < 48; z++) sum += encoding[z] * w[z * n + j]
            near[((j >> 2) * distances + i) * 4 + j % 4] = sum
          }
        }
        this.at.near.push(layer.near = this.filled(near))
      }
    }
    this.frames = frames
  }

  /** Has a shader run for `size` places in each direction. */
  go(name, size, numbers, ...resources) {
    const { pipeline, layout, group, bound } = this.kernels[name], key = resources.map(r => r.label).join()
    if (!bound.has(key)) {
      bound.set(key, this.device.createBindGroup({ layout, entries: [{ buffer: this.uniforms, size: 32 }, ...resources.map(r => r.destroy ? { buffer: r } : r)]
        .map((resource, binding) => ({ binding, resource })) }))
    }
    this.numbers.set(numbers, this.steps * 64)
    this.pass.setPipeline(pipeline)
    this.pass.setBindGroup(0, bound.get(key), [this.steps++ * 256])
    this.pass.dispatchWorkgroups(...size.map((n, i) => Math.ceil(n / group[i])))
  }

  /** `T` rows of `x` times a matrix, into `y`. */
  product(name, linear, T, x, y, extra) {
    const { K, N, w, by } = linear, { codes, ranges } = this.at
    this.go('quantize', [16, T, 1], [K, T], x, codes, ranges)
    this.go(name, [N / (name == 'mix' ? 3 : 2), Math.ceil(T / 4), 1], [K, N, T], codes, w, by, ranges, y, ...(extra ? [extra] : []))
  }

  layer({ D, heads, middle }, layer, x, out, T) {
    const { a, b, y, gate, values, asked, scores, weights } = this.at, quarter = Math.ceil(T / 4)
    const feed = (i, from) => {
      this.product('swoosh', layer.feeds[i].up, T, from, a)
      if (from === y) this.product('add', layer.feeds[i].down, T, a, y)
      else this.product('sum', layer.feeds[i].down, T, a, y, from)
    }
    const attend = i => {
      const { up, down } = layer.values[i]
      this.product('plain', up, T, y, values)
      this.go('attend', [up.N, quarter, 1], [T, up.N], weights, values, b)
      this.product('add', down, T, b, y)
    }
    const convolve = i => {
      const { up, down, K, w, edges, bias } = layer.convs[i]
      this.product('glu', up, T, y, a)
      this.go('convolve', [D, T, 1], [T, D, K], a, w, edges, bias, b)
      this.product('add', down, T, b, y)
    }
    this.product('plain', layer.ask, T, x, asked)
    this.go('scores', [quarter, quarter, heads], [heads, T, middle, 2 * middle + 4], asked, layer.near, scores)
    this.go('softmax', [16, heads * quarter * 4, 1], [T, heads * quarter * 4], scores, weights)
    feed(0, x)
    this.product('mix', layer.mix.up, T, y, values, gate)
    this.go('attend_gated', [layer.mix.down.K, quarter, 1], [T, layer.mix.down.K], weights, values, b, gate)
    this.product('add', layer.mix.down, T, b, y)
    attend(0)
    convolve(0)
    feed(1, y)
    this.go('skip', [D, T, 1], [D, T], x, y, layer.middle)
    attend(1)
    convolve(1)
    feed(2, y)
    this.go('norm', [16, T, 1], [D, T], y, layer.norm, x, out)
  }

  /** Encodes `n` frames of 80 features, one recording after another. Gives rows of 512 numbers. */
  async encode(features, n) {
    if (n < 9 || n > 2 * LONGEST) throw new Error('too short or too long for the GPU')
    return this.last = this.last.catch(() => {}).then(() => this.checked(() => this.run(features, n)))
  }

  async run(features, n) {
    const { device, embed, stacks } = this, early = (n - 5 >> 1) + 1, T = early - 2
    this.room(T)
    const { at } = this, [i0, i1, i2, i3] = at.images, commands = device.createCommandEncoder()
    this.steps = 0
    this.pass = commands.beginComputePass()
    device.queue.writeBuffer(at.features, 0, features)
    const [c0, c1, c2] = embed.convs
    this.go('conv_first', [2, 80, n - 2], [n - 2], at.features, c0.w, c0.bias, i0)
    this.go('conv', [8, 39, early], [80, 2, 2, 8, 39, early], i0, c1.w, c1.bias, i1)
    this.go('conv', [32, 19, T], [39, 8, 1, 32, 19, T], i1, c2.w, c2.bias, i2)
    this.go('conv_depth', [32, 19, T], [T], i2, embed.depth.w, embed.depth.bias, i3)
    this.product('swoosh', embed.wide, T * 19, i3, at.a)
    this.product('add', embed.narrow, T * 19, at.a, i2)
    this.product('plain', embed.out, T, i2, at.b)
    this.go('norm', [16, T, 1], [48, T], at.b, embed.norm, at.b, at.stacks[0])
    stacks.forEach((k, s) => {
      const { D, F, layers } = k, t = Math.ceil(T / F), before = s ? stacks[s - 1].D : 48, [from, to] = at.stacks.slice(s, s + 2)
      let x = from
      if (s) this.go('shrink', [D, t, 1], [before, T, D, F], from, x = at.turns[0], k.down)
      for (const layer of layers) {
        const out = !s && layer === layers.at(-1) ? to : at.turns[x === at.turns[0] ? 1 : 0]
        this.layer(k, layer, x, out, t)
        x = out
      }
      if (s) this.go('grow', [D, T, 1], [before, T, D, F], from, x, k.scale, to)
    })
    const rows = Math.ceil(T / 2), size = rows * 512 * 4
    this.go('join', [128, rows, 1], [T], ...at.stacks.slice(4), at.b, this.down)
    this.product('rows', this.out, rows, at.b, at.out)
    this.pass.end()
    commands.copyBufferToBuffer(at.out, 0, at.result, 0, size)
    device.queue.writeBuffer(this.uniforms, 0, this.numbers, 0, this.steps * 64)
    device.queue.submit([commands.finish()])
    await at.result.mapAsync(1, 0, size) // READ
    const result = new Float32Array(at.result.getMappedRange(0, size).slice(0))
    at.result.unmap()
    return result
  }

  /** Whether the GPU gives what the processor does, and sooner, for ten seconds of something like a voice. */
  async good(engine) {
    const { x, memory, threads } = engine, sound = Float32Array.from({ length: 160000 }, (_, i) => {
      const t = i / 16000, tone = 110 * t + 3 * Math.sin(5 * t)
      return Math.max(0, Math.sin(9 * t)) * 0.2 * (tone % 1 - 0.5) * (1 + Math.sin(900 * t + 4 * Math.sin(7 * t))) + 1e-3 * Math.sin(i * i)
    })
    const stream = engine.stream(1)
    stream.push(sound)
    const [features, n] = stream.features()
    stream.end()
    const parts = x.zfr_parts(threads), to = x.zfr_alloc(sound.byteLength), count = x.zfr_alloc(4)
    new Float32Array(memory.buffer, to, sound.length).set(sound)
    let start = performance.now()
    const at = x.zfr_encode(engine.engine, parts, to, sound.length, count), processor = performance.now() - start
    const right = new Float32Array(memory.buffer, at, new Uint32Array(memory.buffer, count, 1)[0] * 512).slice()
    x.zfr_parts_end(parts)
    x.zfr_free(to, sound.byteLength)
    x.zfr_free(count, 4)
    let rows, took = 0
    for (let i = 0; i < 4 && took < 2 * processor; i++) { // the first compiles what is left
      start = performance.now()
      rows = await this.encode(features, n)
      if (i) took = Math.min(took || Infinity, performance.now() - start)
    }
    this.speed = { gpu: took, processor }
    let error = 0, all = 0
    for (let i = 0; i < rows.length; i++) { error += (rows[i] - right[i]) ** 2; all += right[i] ** 2 }
    this.error = Math.sqrt(error / all)
    return this.error < 0.1 && took < processor
  }
}
