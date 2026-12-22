// A thread of the engine: a worker that shares its memory. zfr.js starts these.
import { system } from './zfr.js'

let start
self.onmessage = async ({ data: { module, memory, id, task } }) => {
  if (module) {
    const { exports } = await WebAssembly.instantiate(module, system(memory, () => -1))
    start = exports.wasi_thread_start
    self.postMessage('ready')
  } else start(id, task)
}
