// The engine for a browser's worker, or node.
//
//   const engine = await Zfr.load(await fetch('general.zfp'), wasm => fetch(wasm))
//   const stream = engine.stream(6, true); stream.push(samples); stream.text; stream.finish(); stream.end()
//
// gpu.js can run the encoder of the last 20 seconds of whole recordings on a GPU.
//
// Several threads need a page with crossOriginIsolated. Then this has to run in a worker, since the main
// thread of a page may not wait for others.

// A module with one f32x4.relaxed_madd, to ask whether the browser has it.
const RELAXED = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 19, 1, 17, 0,
  65, 0, 253, 17, 65, 0, 253, 17, 65, 0, 253, 17, 253, 133, 2, 11])

/** What a build with threads imports. Of the system it only needs threads and the time. */
export const system = (memory, spawn) => {
  const zeros = (...at) => { for (const i of at) new DataView(memory.buffer).setUint32(i, 0, true); return 0 }
  return {
    env: { memory },
    wasi: { 'thread-spawn': spawn },
    wasi_snapshot_preview1: {
      random_get: () => 0,
      environ_get: () => 0,
      environ_sizes_get: zeros,
      clock_time_get: (_id, _precision, at) => { new DataView(memory.buffer).setBigUint64(at, BigInt(Math.round(performance.now() * 1e6)), true); return 0 },
      fd_write: () => 8,
      sched_yield: () => 0,
      proc_exit: () => { throw new Error('the engine stopped') },
    },
  }
}

/** Shared memory reserves its largest size, which some phones refuse. */
const shared = () => {
  for (const maximum of [65536, 32768, 16384]) {
    try { return new WebAssembly.Memory({ initial: 64, maximum, shared: true }) } catch { /* a smaller one */ }
  }
}

/**
 * Starts the engine called `name`, and gives what `load` makes of it. `get` fetches one of its .wasm files by name.
 * If `load` fails, no thread stays behind.
 */
export async function start(name, get, threads = globalThis.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency) : 1, load) {
  let memory = threads > 1 ? shared() : undefined
  if (!memory) threads = 1
  const helpers = []
  let next = 0
  const open = async kind => {
    const source = await get(`${name}${kind}${memory ? '-threads' : ''}.wasm`)
    const module = await (source instanceof Response ? WebAssembly.compileStreaming(source) : WebAssembly.compile(source))
    // The engine never has more tasks at once than helpers, and one that still ends the last task gets to this one after it.
    const spawn = task => { helpers[next++ % helpers.length].postMessage({ id: next, task }); return next }
    const { exports } = await WebAssembly.instantiate(module, memory && system(memory, spawn))
    exports._initialize?.()
    return { module, x: exports }
  }
  let { module, x } = WebAssembly.validate(RELAXED) ? await open('-relaxed') : {}
  if (!x?.[name + '_fits']()) {
    // A memory serves one module: the first has put its data there already.
    if (x && memory && !(memory = shared())) threads = 1
    ;({ module, x } = await open(''))
  }
  // They have to run before the first task, as this thread waits for them without returning to its events.
  const ready = Promise.all(Array.from({ length: threads - 1 }, () => new Promise((resolve, reject) => {
    const helper = new Worker(new URL('./helper.js', import.meta.url), { type: 'module' })
    helper.onmessage = resolve
    helper.onerror = reject
    helper.postMessage({ module, memory })
    helpers.push(helper)
  })))
  ready.catch(() => {}) // `load` may fail before it waits for them
  memory ??= x.memory
  /** Puts a file into the engine's memory: its place and size. */
  const place = async file => {
    const whole = file instanceof ArrayBuffer || ArrayBuffer.isView(file)
    const blob = whole ? undefined : file instanceof Response ? await file.blob() : file
    const size = blob ? blob.size : file.byteLength
    const at = x[name + '_alloc'](size)
    const put = (part, to) => new Uint8Array(memory.buffer).set(part, to)
    if (whole) put(new Uint8Array(file.buffer ?? file, file.byteOffset ?? 0, size), at)
    else {
      // In parts, so that the page doesn't hold the model twice.
      const reader = blob.stream().getReader()
      for (let to = at, part; (part = (await reader.read()).value); to += part.length) put(part, to)
    }
    return [at, size]
  }
  const close = () => { for (const helper of helpers) helper.terminate() }
  try { return await load({ x, memory, threads, ready, place, close }) } catch (e) { close(); throw e }
}

export class Zfr {
  /**
   * `model` is a Response, a Blob (such as a File of the origin's private file system) or an ArrayBuffer.
   * `get` fetches one of the .wasm files by its name. `base`, in any of these forms, is the model that a small file
   * from tools/over.py needs.
   */
  static load(model, get, threads, base) {
    return start('zfr', get, threads, async ({ x, memory, threads, ready, place, close }) => {
      const files = [...(base ? await place(base) : []), ...await place(model)]
      await ready
      const engine = base ? x.zfr_load_over(...files, threads) : x.zfr_load(...files, threads)
      if (!engine) throw new Error('not a .zfr model of this version')
      // `close` ends the helpers. The rest goes when nothing holds the engine.
      return Object.assign(new Zfr(), { x, memory, engine, threads, close })
    })
  }

  /** `live` gives text while the sound arrives, if the model has both ways. */
  stream(beam = 4, live = false) { return new Stream(this, beam, live) }
}

class Stream {
  constructor({ x, memory, engine, threads }, beam, live) {
    Object.assign(this, { x, memory, engine, live, tail: x.zfr_tail(engine, live), at: x.zfr_stream(engine, beam, threads, live) })
  }

  /** Takes samples at 16 kHz, in [-1, 1]. */
  push(samples) { this.give('zfr_push', samples) }

  give(to, numbers) {
    const { x } = this, at = x.zfr_alloc(numbers.length * 4)
    new Float32Array(this.memory.buffer, at, numbers.length).set(numbers)
    x[to](this.engine, this.at, at, numbers.length)
    x.zfr_free(at, numbers.length * 4)
  }

  /**
   * Ends the sound, after the silence that the model needs for the last word. With a `Gpu` from gpu.js, it gives a promise.
   * Live streams, and what that GPU can't do, stay on the processor.
   */
  finish(gpu) {
    this.push(new Float32Array(this.tail * 16000))
    const here = () => this.x.zfr_finish(this.engine, this.at)
    return gpu && !this.live ? gpu.encode(...this.features()).then(rows => this.give('zfr_search', rows), here) : here()
  }

  /** The features that are left of a whole recording, and how many frames they are. */
  features() {
    const { x } = this, n = x.zfr_alloc(4), at = x.zfr_features(this.engine, this.at, n), frames = new Uint32Array(this.memory.buffer, n, 1)[0]
    x.zfr_free(n, 4)
    return [new Float32Array(this.memory.buffer, at, frames * 80).slice(), frames]
  }

  get text() {
    const at = this.x.zfr_text(this.engine, this.at), all = new Uint8Array(this.memory.buffer)
    return new TextDecoder().decode(all.slice(at, all.indexOf(0, at))) // a copy, as it takes no shared memory
  }

  end() { this.x.zfr_end(this.at) }
}
