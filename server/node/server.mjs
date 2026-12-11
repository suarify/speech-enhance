/** Upload/API server (Node, ESM). Targets Node 20+ with onnxruntime-node.

 *   node server/node/server.mjs          # http://127.0.0.1:8124
 *
 * POST /api/enhance with a raw WAV body returns an enhanced 48 kHz WAV.
 */
import http from 'node:http'
import { readFile } from 'node:fs/promises'
import { resolve, extname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { decodeWav, encodeWav } from '../../src/wav.mjs'
import { resampleAt } from '../../src/resample.mjs'
import { enhance, enhanceSupported } from '../../src/node.mjs'

const ROOT = resolve(fileURLToPath(new URL('../../', import.meta.url)))
const RATE = 48000
const STATIC = new Set(['client', 'src', 'samples', 'LICENSE', 'checkpoints'])
const TYPES = { '.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript',
  '.wav': 'audio/wav', '.json': 'application/json', '.txt': 'text/plain',
  '.onnx': 'application/octet-stream', '.bin': 'application/octet-stream' }

function send(res, code, body, type, extra = {}) {
  res.writeHead(code, {
    'Content-Type': type, 'Content-Length': body.length,
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type',
    ...extra,
  })
  res.end(body)
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://localhost')
  const path = url.pathname
  if (req.method === 'OPTIONS') return send(res, 204, Buffer.alloc(0), 'text/plain')

  if (path === '/api/health') {
    return send(res, 200, Buffer.from(JSON.stringify({
      ok: true, backend: 'onnxruntime-node CPU', rate: RATE,
      checkpoint: await enhanceSupported(),
    })), 'application/json')
  }

  if (req.method === 'POST' && path === '/api/enhance') {
    try {
      const chunks = []
      let size = 0
      for await (const chunk of req) {
        size += chunk.length
        if (size > 200 * 1024 * 1024) return send(res, 413, Buffer.from('too large'), 'text/plain')
        chunks.push(chunk)
      }
      const raw = Buffer.concat(chunks)
      let { audio, sampleRate } = decodeWav(raw)
      if (sampleRate !== RATE) {
        const n = Math.round(audio.length * RATE / sampleRate)
        audio = resampleAt(audio, sampleRate, RATE, 0, n)
      }
      const out = await enhance(audio)
      return send(res, 200, Buffer.from(encodeWav(out, RATE)), 'audio/wav',
        { 'X-Sample-Rate': String(RATE) })
    } catch (err) {
      return send(res, 500, Buffer.from(String(err.message ?? err)), 'text/plain')
    }
  }

  if (path === '/') {
    res.writeHead(302, { Location: '/client/index.html', 'Content-Length': '0' })
    return res.end()
  }
  const rel = path.slice(1)
  const first = rel.split('/')[0]
  if (!STATIC.has(first)) return send(res, 404, Buffer.from('not found'), 'text/plain')
  const file = resolve(ROOT, rel)
  if (!file.startsWith(ROOT)) return send(res, 403, Buffer.from('forbidden'), 'text/plain')
  try {
    const body = await readFile(file)
    return send(res, 200, body, TYPES[extname(file)] ?? 'application/octet-stream')
  } catch {
    return send(res, 404, Buffer.from('not found'), 'text/plain')
  }
})

const port = Number(process.argv[2] ?? 8124)
server.listen(port, '127.0.0.1', () => {
  console.log(`VoiceFixer Node API at http://127.0.0.1:${port}  (POST /api/enhance with raw WAV)`)
})
