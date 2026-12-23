// wasm.mjs [--plain] [--live] [--threads N] [--repeat N] [--base MODEL] [--gpu] MODEL.zfr SOUND.f32...: transcribes with the .wasm files in build/, like the zfr command.
// --gpu needs Dawn for node, which is the package `webgpu`, or a folder with it in WEBGPU.
import { openAsBlob } from 'node:fs'
import { readFile } from 'node:fs/promises'
import * as node from 'node:worker_threads'
import { Zfr } from '../web/zfr.js'
const args = process.argv.slice(2), take = (name, n) => { const i = args.indexOf(name); return i < 0 ? [] : args.splice(i, n) }
const plain = take('--plain', 1).length, live = take('--live', 1).length > 0, onGpu = take('--gpu', 1).length, repeat = +(take('--repeat', 2)[1] ?? 1), threads = +(take('--threads', 2)[1] ?? 1), base = take('--base', 2)[1], [model, ...sounds] = args
// A browser's Worker, out of node's.
globalThis.Worker = class {
  constructor(url) {
    this.worker = new node.Worker(`const { parentPort } = require('node:worker_threads')
      globalThis.self = { postMessage: m => parentPort.postMessage(m) }
      const loaded = import(${JSON.stringify(url.href)})
      parentPort.on('message', async data => { await loaded; self.onmessage({ data }) })`, { eval: true })
  }
  set onmessage(f) { this.worker.on('message', data => f({ data })) }
  set onerror(f) { this.worker.on('error', f) }
  postMessage(m) { this.worker.postMessage(m) }
  terminate() { this.worker.terminate() }
}
let used
const get = name => readFile(new URL('../build/' + (used = plain ? name.replace('-relaxed', '') : name), import.meta.url))
const loading = performance.now()
const engine = await Zfr.load(await openAsBlob(model), get, threads, base && await openAsBlob(base))
console.error(`loaded in ${(performance.now() - loading).toFixed(0)} ms`)
let gpu
if (onGpu) {
  const { create, globals } = await import(process.env.WEBGPU ?? 'webgpu'), { Gpu } = await import('../web/gpu.js'), start = performance.now()
  Object.assign(globalThis, globals, { dawn: create([]) }) // which has to outlive its GPUs
  gpu = await Gpu.load(engine, dawn)
  console.error(gpu ? `GPU ready in ${(performance.now() - start).toFixed(0)} ms, ${JSON.stringify(gpu.speed)}, error ${gpu.error.toFixed(4)}` : 'no good GPU')
}
for (const path of sounds) {
  const d = await readFile(path), x = new Float32Array(d.buffer.slice(d.byteOffset, d.byteOffset + d.length))
  let best = Infinity, first, text
  for (let i = 0; i < repeat; i++) {
    const start = performance.now(), s = engine.stream(4, live)
    for (let at = 0; at < x.length; at += 1600) s.push(x.subarray(at, at + 1600))
    await s.finish(gpu)
    const took = performance.now() - start
    first ??= took
    best = Math.min(best, took)
    text = s.text
    s.end()
  }
  console.error(`${used} ${path}: ${(x.length / 16000).toFixed(1)} s in ${best.toFixed(0)} ms, and ${first.toFixed(0)} ms the first time`)
  console.log(text)
}
engine.close()
gpu?.close()
