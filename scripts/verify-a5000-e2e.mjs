#!/usr/bin/env node
// Automated end-to-end verification for Aristo on Windows/Linux with llama.cpp
// (qwen4-35b-a3b + bge-m3), designed for RTX A5000 (24 GB VRAM) test machines.
//
// Usage:
//   node scripts/verify-a5000-e2e.mjs           # spawns start-server.js, tests, cleans up
//   node scripts/verify-a5000-e2e.mjs --attach  # tests an already-running API on :3001
//   ARISTO_API_URL=http://127.0.0.1:3001 node scripts/verify-a5000-e2e.mjs --attach

import { spawn, execFileSync } from 'child_process'
import path from 'path'
import { fileURLToPath } from 'url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ROOT = path.resolve(__dirname, '..')
const ATTACH = process.argv.includes('--attach')
const API_URL = (process.env.ARISTO_API_URL || 'http://127.0.0.1:3001').replace(/\/$/, '')
const READY_TIMEOUT_S = parseInt(process.env.ARISTO_READY_TIMEOUT_S || '300', 10)
const SKIP_SPEEDTEST = process.argv.includes('--skip-speedtest')

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

function queryGpu() {
  try {
    const out = execFileSync('nvidia-smi', [
      '--query-gpu=name,memory.used,memory.total,utilization.gpu',
      '--format=csv,noheader',
    ], { encoding: 'utf-8', timeout: 4000 }).trim()
    return out || null
  } catch {
    return null
  }
}

async function fetchJson(pathname, init) {
  const r = await fetch(`${API_URL}${pathname}`, init)
  const text = await r.text()
  let data = null
  try { data = JSON.parse(text) } catch { data = text }
  return { status: r.status, ok: r.ok, data }
}

async function waitReady() {
  const t0 = Date.now()
  let last = null
  while ((Date.now() - t0) / 1000 < READY_TIMEOUT_S) {
    try {
      const r = await fetchJson('/ready')
      last = r.data
      if (r.ok && r.data?.ready) {
        return { elapsedS: +((Date.now() - t0) / 1000).toFixed(1), ...r.data }
      }
      if (r.data?.error) {
        throw new Error(`Model warm-up failed: ${r.data.error}`)
      }
    } catch (e) {
      if (e.message.startsWith('Model warm-up failed')) throw e
    }
    await sleep(1000)
  }
  throw new Error(`Timed out after ${READY_TIMEOUT_S}s waiting for /ready (last=${JSON.stringify(last)})`)
}

async function verifyEmbeddings() {
  const start = await fetchJson('/embeddings/build', { method: 'POST' })
  if (!start.ok) throw new Error(`POST /embeddings/build returned ${start.status}: ${JSON.stringify(start.data)}`)
  const t0 = Date.now()
  while ((Date.now() - t0) < 180_000) {
    const st = await fetchJson('/embeddings/status')
    if (st.data?.status === 'fresh') return st.data
    if (st.data?.status === 'error') throw new Error(`Embedding build failed: ${st.data.error}`)
    await sleep(500)
  }
  throw new Error('Timed out waiting for embeddings build')
}

async function verifyChat() {
  const t0 = Date.now()
  const question = 'בדוק במסמכים: מה אורך המסוק מאף עד קצה זנב?'
  const r = await fetch(`${API_URL}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      messages: [{ role: 'user', content: question, parts: [{ type: 'text', text: question }] }],
    }),
  })
  if (!r.ok) throw new Error(`POST /chat returned ${r.status}: ${await r.text()}`)

  let raw = ''
  for await (const c of r.body) raw += Buffer.from(c).toString('utf-8')

  const out = { text: '', reasoning: '', errors: [], finishMessage: null, toolCalls: [], toolResults: [] }
  for (const line of raw.split('\n')) {
    const m = line.match(/^([0-9a-z]):(.*)$/)
    if (!m) continue
    const v = JSON.parse(m[2])
    if (m[1] === '0') out.text += v
    else if (m[1] === 'g') out.reasoning += v
    else if (m[1] === '3') out.errors.push(v)
    else if (m[1] === 'd') out.finishMessage = v
    else if (m[1] === '9') out.toolCalls.push(v)
    else if (m[1] === 'a') out.toolResults.push(v)
  }
  const elapsedS = +((Date.now() - t0) / 1000).toFixed(1)
  if (out.errors.length) throw new Error(`Chat emitted error(s): ${out.errors.join(' | ')}`)
  if (!out.text.trim()) throw new Error('Chat returned empty answer text')
  if (!out.finishMessage) throw new Error('Chat stream closed without finish_message')
  return { ...out, elapsedS }
}

async function verifySpeedtest() {
  const r = await fetch(`${API_URL}/speedtest`, { method: 'POST' })
  if (!r.ok) throw new Error(`POST /speedtest returned ${r.status}: ${await r.text()}`)
  const dec = new TextDecoder()
  let buf = '', done = null
  for await (const c of r.body) {
    buf += dec.decode(c, { stream: true })
    let nl
    while ((nl = buf.indexOf('\n\n')) >= 0) {
      const frame = buf.slice(0, nl); buf = buf.slice(nl + 2)
      const data = frame.split('\n').find((l) => l.startsWith('data:'))
      if (!data) continue
      const ev = JSON.parse(data.slice(5).trim())
      if (ev.type === 'error') throw new Error(`Speedtest error: ${ev.error}`)
      if (ev.type === 'done') done = ev
    }
  }
  if (!done) throw new Error('Speedtest stream ended without done event')
  return done
}

async function verifyCompact(answerText) {
  const r = await fetchJson('/compact', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      messages: [
        { role: 'user', content: 'מה אורך המסוק?' },
        { role: 'assistant', content: answerText },
      ],
    }),
  })
  if (!r.ok) throw new Error(`POST /compact returned ${r.status}: ${JSON.stringify(r.data)}`)
  if (!r.data?.summary?.trim()) throw new Error('POST /compact returned empty summary')
  return r.data.summary
}

async function main() {
  let serverProc = null
  const results = []
  const record = (name, ok, detail) => {
    results.push({ name, ok, detail })
    console.log(`${ok ? '  PASS' : '  FAIL'}  ${name} — ${detail}`)
  }

  const gpuBefore = queryGpu()
  if (gpuBefore) console.log(`[gpu before] ${gpuBefore}`)

  if (!ATTACH) {
    console.log(`[e2e] spawning start-server.js in ${ROOT}...`)
    serverProc = spawn(process.execPath, [path.join(ROOT, 'start-server.js')], {
      cwd: ROOT,
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    serverProc.stdout.on('data', (d) => process.stdout.write(`  | ${d}`))
    serverProc.stderr.on('data', (d) => process.stderr.write(`  ! ${d}`))
  }

  try {
    const ready = await waitReady()
    record('model ready', true, `model=${ready.model}, loaded in ${ready.elapsedS}s`)

    const gpuAfter = queryGpu()
    if (gpuAfter) console.log(`[gpu loaded] ${gpuAfter}`)

    try {
      const emb = await verifyEmbeddings()
      record('bge-m3 embeddings', true, `model=${emb.model}, blocks=${emb.blocks}`)
    } catch (e) {
      record('bge-m3 embeddings', false, e.message)
    }

    let chatRes = null
    try {
      chatRes = await verifyChat()
      const tools = chatRes.toolCalls.map((t) => t.toolName).join(', ') || 'none'
      record('qwen4-35b-a3b chat + tools', true, `${chatRes.elapsedS}s, tools=[${tools}], answer="${chatRes.text.trim().slice(0, 80)}"`)
    } catch (e) {
      record('qwen4-35b-a3b chat + tools', false, e.message)
    }

    if (!SKIP_SPEEDTEST) {
      try {
        const sp = await verifySpeedtest()
        record('speedtest', true, `${sp.genTps} tok/s (runs: ${sp.genPerRun.join(', ')}) on ${sp.model} (ctx ${sp.numCtx})`)
      } catch (e) {
        record('speedtest', false, e.message)
      }
    }

    try {
      const summary = await verifyCompact(chatRes?.text || 'אורך המסוק הוא 19.76 מטר.')
      record('compact', true, `summary="${summary.slice(0, 80)}"`)
    } catch (e) {
      record('compact', false, e.message)
    }
  } finally {
    if (serverProc) {
      serverProc.kill()
      await sleep(300)
    }
  }

  const failed = results.filter((r) => !r.ok)
  console.log(`\nSummary: ${results.length - failed.length}/${results.length} checks passed.`)
  process.exit(failed.length ? 1 : 0)
}

main().catch((e) => {
  console.error(`[e2e] FATAL: ${e.message}`)
  process.exit(1)
})
