// A browser's Worker, out of node's.
import * as node from 'node:worker_threads'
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
