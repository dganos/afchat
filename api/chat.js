const http = require('http')
const path = require('path')
const fs = require('fs')
const os = require('os')
const crypto = require('crypto')
const { createLearning } = require('./learning')
const { pipeDataStreamToResponse, formatDataStreamPart } = require('ai')

const { availableMemory } = require('./available-memory')
const { loadPackage, ggufTotalSize } = require('./agent-package')
const {
  walkDir,
  safePath: safePathWithin,
  createDocCache,
  corpusCatalog,
  readTextRange,
  grepCorpus: grepCorpusImpl,
  isEmbeddingsDisabled,
  corpusFingerprint,
  collectBlocks,
  cachePathsFor,
  normalizeIntoFloat32,
  normalizeVector,
  writeBinaryVecCacheAtomic,
  readBinaryVecCache,
  dotTopK,
  formatBlockDisp,
} = require('./retrieval')

// The app talks ONLY to its own bundled llama-server instances, which the
// launcher (main.js / start-server.js) starts on private localhost ports:
//   - LLAMA_PORT (default 11435): chat model (qwen4-35b-a3b via qwen4-lite by default)
//   - LLAMA_EMBED_PORT (default 11436): embedding model (bge-m3)
const LLAMA_PORT = process.env.ARISTO_LLAMA_PORT || '11435'
const LLAMA_BASE = `http://127.0.0.1:${LLAMA_PORT}`
const LLAMA_EMBED_PORT = process.env.ARISTO_LLAMA_EMBED_PORT || '11436'
const LLAMA_EMBED_BASE = `http://127.0.0.1:${LLAMA_EMBED_PORT}`

const DOCS_PATH = process.env.DOCS_PATH || path.join(__dirname, '../resources/documents')

// ── Agent Package (model + system prompt + tools + runtime) ───────────────────

// The agent package is the SINGLE source of truth (prompt, tool contracts, model,
// runtime). There is intentionally NO built-in fallback: a degraded default
// silently answers with the wrong tool contracts, which is worse than a clear,
// visible failure.
//
// If the package can't load we do NOT exit and do NOT fall back: we keep AGENT null,
// log loudly, and make every request that needs it return an explicit 503.
let agentLoadError = null
const AGENT = (() => {
  const file = process.env.AGENT_PACKAGE || path.join(__dirname, '../packages/aristo-agent')
  try {
    const p = loadPackage(file)
    console.log(`[api] loaded agent package: ${p.name} (model=${p.model.id}, tools=${p.toolAllowlist.join(',')}, steps=${p.runtime.max_steps}, cap=${p.runtime.max_tool_result_chars})`)
    return p
  } catch (err) {
    agentLoadError = `Agent package failed to load from "${file}": ${err.message}`
    console.error(`[api] FATAL: ${agentLoadError}`)
    console.error('[api] The app cannot answer without an agent package. Ensure packages/** is bundled (electron-builder "files") or set AGENT_PACKAGE to a valid package.')
    return null
  }
})()

// Single chat model pinned by the agent package or dynamically selected by modelManager.
const modelManager = global.__aristoModelManager || null
let currentModel = modelManager?.activeModelId || AGENT?.model?.id || null
// Flips true once the chat server has loaded the model and primed the system prefix,
// so the UI shows a boot loader and blocks input until the first question is fast.
let modelReady = false
// Set to a human-readable reason when startup/warm-up fails so the UI surfaces it.
let modelError = null
let warmUpGen = 0
let activeChatRequests = 0

function activeEngineName() {
  return String(modelManager?.activeEngine || process.env.ARISTO_ENGINE || AGENT?.model?.engine || '').trim().toLowerCase()
}

function memoryHint() {
  try {
    const engine = activeEngineName()
    // qwen4-lite loads .q4w directly into GPU VRAM and streams .q4t rows on demand (~0 Host RAM).
    if (engine === 'qwen4-lite' || engine === 'qwen4') return null
    const modelBytes = ggufTotalSize(process.env.ARISTO_MODEL_PATH)
    const free = availableMemory()
    if (modelBytes && free && modelBytes > free) {
      return `The "${currentModel}" model needs ~${(modelBytes / 1e9).toFixed(1)} GB but only ~${(free / 1e9).toFixed(1)} GB RAM is free. Close other apps and try again.`
    }
  } catch { /* ignore — fall back to generic message */ }
  return null
}

function thinkingKwargs() {
  return AGENT?.runtime?.enable_thinking === false
    ? { chat_template_kwargs: { enable_thinking: false } }
    : {}
}

// Editable system prompt. Starts from the agent package, but the user can edit it
// in Settings and reload it live (takes effect on the next message; the chat
// history is NOT cleared). Edits persist to a writable override file so they
// survive restarts; the package's own prompt file stays untouched as the default.
const DATA_DIR = process.env.ARISTO_DATA_DIR || path.join(__dirname, '..', '.data')
const SYSTEM_PROMPT_OVERRIDE = path.join(DATA_DIR, 'system_prompt.override.md')
let currentSystemPrompt = AGENT?.system_prompt || ''
try {
  if (fs.existsSync(SYSTEM_PROMPT_OVERRIDE)) {
    const saved = fs.readFileSync(SYSTEM_PROMPT_OVERRIDE, 'utf-8')
    if (saved && saved.trim()) { currentSystemPrompt = saved.trim(); console.log('[api] loaded saved system-prompt override') }
  }
} catch (e) { console.warn('[api] could not load system-prompt override:', e.message) }

// Re-prime llama-server's KV prompt cache with the (new) system prefix in the
// background, so the first message after an edit isn't slowed by a full re-prefill.
async function reprimeSystemPrompt() {
  if (!currentModel) return
  try {
    const tools = buildTools()
    await fetch(`${LLAMA_BASE}/v1/chat/completions`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: currentModel,
        messages: [{ role: 'system', content: currentSystemPrompt }, { role: 'user', content: 'hi' }],
        tools: tools.length ? tools : undefined,
        stream: false,
        max_tokens: 1,
        temperature: 0,
        ...thinkingKwargs(),
      }),
    })
    console.log('[api] re-primed prompt cache for the edited system prompt')
  } catch (e) { console.warn('[api] re-prime failed (next message will prefill):', e.message) }
}

// ── Tools & Retrieval ────────────────────────────────────────────────────────

const docCache = createDocCache()
const safePath = (filepath) => safePathWithin(DOCS_PATH, filepath)

// ── Semantic retrieval (local embeddings, binary Float32 cache) ──────────────
const EMBED_CFG = AGENT?.embed_model || {}
const EMBED_MODEL = EMBED_CFG.id || 'bge-m3'
const EMBED_MAX_CHARS = EMBED_CFG.max_input_chars || 1600  // cap per input: bge-m3 token limit
const SEM_TOPK = EMBED_CFG.top_k || 3
const SEM_MIN_COS = 0.45
const SEM_MAX_CHARS = EMBED_CFG.max_supplement_chars || 2400
const RESULT_CAP = AGENT?.runtime?.max_tool_result_chars || 8000

// Kept for backward compatibility; streamChatResponse passes request-scoped question ctx.
let currentQuestion = ''
const qvCache = new Map() // question -> Float32Array (normalized)

async function embed(texts) {
  const capped = texts.map(t => ((t.length > EMBED_MAX_CHARS ? t.slice(0, EMBED_MAX_CHARS) : t) || ' '))
  const out = []
  for (let k = 0; k < capped.length; k += 32) {
    const r = await fetch(`${LLAMA_EMBED_BASE}/v1/embeddings`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: EMBED_MODEL, input: capped.slice(k, k + 32) }),
    })
    if (!r.ok) throw new Error(`/v1/embeddings ${r.status}`)
    const payload = await r.json()
    const items = (payload.data || []).slice().sort((a, b) => (a.index ?? 0) - (b.index ?? 0))
    out.push(...items.map(x => x.embedding))
  }
  return out
}

// In-memory: { fingerprint, blocks, dim, vecs (Float32Array) } or null.
let memIndex = null
const embedState = {
  status: isEmbeddingsDisabled() ? 'disabled' : 'unknown',
  done: 0,
  total: 0,
  error: null,
  builtAt: null,
}

// Load-only: returns the up-to-date index or null (NEVER embeds). Marks status.
async function loadIndexes(baseDir) {
  if (isEmbeddingsDisabled()) {
    embedState.status = 'disabled'
    return null
  }
  const fp = corpusFingerprint(baseDir)
  if (memIndex && memIndex.fingerprint === fp) return memIndex
  const { rawBlocks, sig } = await collectBlocks(baseDir, EMBED_MODEL, docCache)
  const paths = cachePathsFor(baseDir, EMBED_MODEL)
  const loaded = readBinaryVecCache(paths.metaFile, paths.binFile, {
    model: EMBED_MODEL,
    sig,
    expectedCount: rawBlocks.length,
  })
  if (!loaded) {
    if (embedState.status !== 'building') embedState.status = 'stale'
    return null
  }
  memIndex = { fingerprint: fp, blocks: rawBlocks, dim: loaded.dim, vecs: loaded.vecs }
  if (embedState.status !== 'building') {
    embedState.status = 'fresh'
    embedState.total = rawBlocks.length
  }
  return memIndex
}

// Single-flight embedding build with atomic binary Float32Array cache write.
let buildInFlight = null
async function buildEmbeddings(baseDir) {
  if (isEmbeddingsDisabled()) {
    embedState.status = 'disabled'
    embedState.error = null
    return
  }
  if (buildInFlight) return buildInFlight
  buildInFlight = (async () => {
    embedState.status = 'building'; embedState.error = null; embedState.done = 0
    try {
      const fp = corpusFingerprint(baseDir)
      const { rawBlocks, sig } = await collectBlocks(baseDir, EMBED_MODEL, docCache)
      embedState.total = rawBlocks.length
      const paths = cachePathsFor(baseDir, EMBED_MODEL)
      let loaded = readBinaryVecCache(paths.metaFile, paths.binFile, {
        model: EMBED_MODEL,
        sig,
        expectedCount: rawBlocks.length,
      })
      let dim, vecsFlat
      if (loaded) {
        embedState.done = rawBlocks.length
        dim = loaded.dim
        vecsFlat = loaded.vecs
      } else {
        const rawVecs = []
        for (let k = 0; k < rawBlocks.length; k += 32) {
          const batchTexts = rawBlocks.slice(k, k + 32).map(b => b.raw)
          rawVecs.push(...await embed(batchTexts))
          embedState.done = Math.min(embedState.total, k + batchTexts.length)
        }
        if (!rawVecs.length || rawVecs.length !== rawBlocks.length || !rawVecs[0]?.length) {
          throw new Error(`Unexpected embedding count/dim: got ${rawVecs.length} for ${rawBlocks.length} blocks`)
        }
        dim = rawVecs[0].length
        vecsFlat = normalizeIntoFloat32(rawVecs, rawBlocks.length, dim)
        writeBinaryVecCacheAtomic(paths.metaFile, paths.binFile, {
          model: EMBED_MODEL,
          sig,
          dim,
          count: rawBlocks.length,
          flat: vecsFlat,
        })
      }
      try { fs.rmSync(paths.staleRagFile, { force: true }) } catch { /* best-effort */ }
      try { fs.rmSync(paths.legacyJsonFile, { force: true }) } catch { /* best-effort */ }
      memIndex = { fingerprint: fp, blocks: rawBlocks, dim, vecs: vecsFlat }
      embedState.status = 'fresh'; embedState.builtAt = new Date().toISOString()
      console.log(`[api] embeddings built: ${rawBlocks.length} blocks (${dim}d Float32 binary cache)`)
    } catch (e) {
      embedState.status = 'error'; embedState.error = e.message
      console.error('[api] embeddings build failed:', e.message)
    } finally {
      buildInFlight = null
    }
  })()
  return buildInFlight
}

async function semanticSupplement(baseDir, question, scopeRels) {
  if (!question || isEmbeddingsDisabled()) return ''
  let index, qvNorm
  try {
    index = await loadIndexes(baseDir)
    if (!index) return ''
    qvNorm = qvCache.get(question)
    if (!qvNorm) {
      const rawQv = (await embed([question]))[0]
      if (!rawQv || rawQv.length !== index.dim) return ''
      qvNorm = normalizeVector(rawQv)
      if (qvCache.size >= 64) qvCache.delete(qvCache.keys().next().value)
      qvCache.set(question, qvNorm)
    }
  } catch { return '' }
  const picks = dotTopK(index.vecs, index.dim, index.blocks, qvNorm, scopeRels, SEM_TOPK, SEM_MIN_COS)
  if (!picks.length) return ''
  const header = '\n\n[Related passages by MEANING (semantic search on the question — the ' +
    'wording may differ from your search terms; verify the value before using):]\n\n'
  const bodyBudget = Math.max(400, SEM_MAX_CHARS - header.length)
  const parts = []
  let used = 0
  for (const x of picks) {
    let disp = formatBlockDisp(x.blk)
    if (!parts.length && disp.length > bodyBudget) {
      const cut = disp.lastIndexOf('\n', bodyBudget - 2)
      disp = (cut > 200 ? disp.slice(0, cut) : disp.slice(0, bodyBudget - 1)) + '…'
    } else if (used + (parts.length ? 2 : 0) + disp.length > bodyBudget) {
      break
    }
    used += (parts.length ? 2 : 0) + disp.length
    parts.push(disp)
  }
  return parts.length ? header + parts.join('\n\n') : ''
}

const TOOL_IMPLS = {
  list_directory: async ({ path: dir, filter, offset, limit } = {}) => {
    try {
      let target = DOCS_PATH
      if (dir && dir !== '.' && dir !== './') {
        try {
          const p = safePath(dir)
          if (fs.existsSync(p) && fs.statSync(p).isDirectory()) target = p
        } catch { /* outside the corpus -> corpus root */ }
      }
      return {
        text: await corpusCatalog(target, { filter, offset, limit, maxChars: RESULT_CAP - 300 }, docCache),
      }
    } catch (err) { return { error: err.message } }
  },

  read_text_file: async ({ path: filepath, head, tail, start_line, end_line } = {}) => {
    try {
      return await readTextRange(DOCS_PATH, { path: filepath, head, tail, start_line, end_line }, RESULT_CAP, docCache)
    } catch (err) { return { error: err.message } }
  },

  search_content: async (args, ctx) => {
    const q = ctx?.question || currentQuestion
    const rawPat = Array.isArray(args?.pattern) ? args.pattern : [args?.pattern]
    const isToc = rawPat.length > 0 && rawPat.every(p => /^#+\s*$/.test(String(p || '').trim()))
    let sup = ''
    if (q && !isToc && !isEmbeddingsDisabled()) {
      try {
        let scope = null
        if (args && args.path) {
          scope = new Set()
          for (const s of (Array.isArray(args.path) ? args.path : [args.path])) {
            if (!s || /[*?]/.test(String(s))) continue
            let full
            try { full = safePath(s) } catch { continue }
            if (!fs.existsSync(full)) continue
            if (fs.statSync(full).isDirectory()) {
              for (const f of walkDir(full)) scope.add(path.relative(DOCS_PATH, path.join(full, f)))
            } else {
              scope.add(path.relative(DOCS_PATH, full))
            }
          }
        }
        sup = await semanticSupplement(DOCS_PATH, q, scope)
      } catch { sup = '' }
    }

    const charBudget = sup ? Math.max(2000, RESULT_CAP - sup.length - 120) : (RESULT_CAP - 120)
    const res = await grepCorpusImpl(DOCS_PATH, args, { charBudget }, docCache)
    if (sup && res && typeof res === 'object') {
      if (typeof res.text === 'string') res.text += sup
      else if (typeof res.error === 'string') return { text: (res.error + sup) }
    }
    return res
  },
}

function capToolResult(result) {
  if (result == null || typeof result !== 'object') return result
  for (const key of ['text', 'content']) {
    if (typeof result[key] === 'string' && result[key].length > RESULT_CAP) {
      result[key] = result[key].slice(0, RESULT_CAP) +
        `\n\n[TRUNCATED to ${RESULT_CAP} chars to fit the context window — refine the search for fewer/tighter matches.]`
    }
  }
  return result
}

const missing = AGENT ? AGENT.toolAllowlist.filter(n => !TOOL_IMPLS[n]) : []
if (missing.length) console.warn(`[api] agent package tools with no implementation: ${missing.join(', ')}`)

// ── Auto Pre-Search ──────────────────────────────────────────────────────────

async function autoSearch(userMessage) {
  const stopWords = new Set(['the', 'a', 'an', 'is', 'are', 'was', 'were', 'what', 'which', 'who', 'how', 'when', 'where', 'why', 'do', 'does', 'did', 'can', 'could', 'will', 'would', 'should', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'and', 'or', 'not', 'no', 'my', 'your', 'i', 'me', 'it', 'this', 'that', 'all', 'any', 'about', 'tell', 'give', 'show', 'find', 'get', 'please', 'allowed', 'there'])
  const words = userMessage.toLowerCase().replace(/[^\w\s]/g, '').split(/\s+/).filter(w => w.length > 2 && !stopWords.has(w))

  if (words.length === 0) return null

  const results = []
  const files = walkDir(DOCS_PATH)
  for (const file of files) {
    const fullPath = path.join(DOCS_PATH, file)
    let doc
    try { doc = await docCache.getDoc(fullPath) } catch { continue }
    const lines = doc.lines
    for (const word of words) {
      lines.forEach((line, i) => {
        if (line.toLowerCase().includes(word)) {
          results.push({ file, line: i + 1, text: line.trim(), keyword: word })
        }
      })
    }
  }

  if (results.length === 0) return null

  const seen = new Set()
  const unique = results.filter(r => {
    const key = `${r.file}:${r.line}`
    if (seen.has(key)) return false
    seen.add(key)
    return true
  }).slice(0, 20)

  return unique
}

// ── HTTP Server ───────────────────────────────────────────────────────────────

// Speed check: measure Aristo's throughput (generation tok/s) through
// llama-server with the app's EXACT config (agent-package model + system prompt
// + warm-up). Reads llama-server's native timings (exact) with wall-clock fallback.
async function runSpeedTest(send, signal) {
  const base = LLAMA_BASE
  const model = currentModel
  const numCtx = AGENT?.model?.context_length || 32768
  const sys = currentSystemPrompt
  const temp = AGENT?.runtime?.temperature ?? 0
  const tps = (cnt, durMs) => (durMs ? +(cnt / (durMs / 1000)).toFixed(1) : 0)

  // Streaming llama-server OpenAI chat. `onToken` fires per streamed chunk so
  // the caller can compute a windowed, live tok/s for the gauge.
  const chat = async (messages, maxTokens, onToken) => {
    const t0 = Date.now()
    const r = await fetch(`${base}/v1/chat/completions`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model,
        stream: true,
        stream_options: { include_usage: true },
        messages,
        temperature: temp,
        max_tokens: maxTokens,
        ...thinkingKwargs(),
      }),
      signal,
    })
    if (!r.ok) throw new Error(`llama-server /v1/chat/completions returned ${r.status}`)
    const dec = new TextDecoder()
    let buf = '', timings = null, usage = null, tokenChunks = 0, firstTokAt = null
    const handleLine = (raw) => {
      const line = raw.trim()
      if (!line.startsWith('data:')) return
      const payload = line.slice(5).trim()
      if (!payload || payload === '[DONE]') return
      let d; try { d = JSON.parse(payload) } catch { return }
      const delta = d.choices?.[0]?.delta || {}
      if (delta.content || delta.reasoning_content || delta.reasoning) {
        if (!firstTokAt) firstTokAt = Date.now()
        tokenChunks++
        if (onToken) onToken()
      }
      if (d.timings) timings = d.timings
      if (d.usage) usage = d.usage
    }
    for await (const chunk of r.body) {
      buf += dec.decode(chunk, { stream: true })
      let nl
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl); buf = buf.slice(nl + 1)
        handleLine(line)
      }
    }
    handleLine(buf + dec.decode())
    const predN = timings?.predicted_n || usage?.completion_tokens || tokenChunks
    const predMs = timings?.predicted_ms || Math.max(1, Date.now() - (firstTokAt || t0))
    return { predN, predMs }
  }

  // warm-up (cache the system prefix), discarded
  send({ type: 'step', label: 'Warming up…' })
  await chat([{ role: 'system', content: sys }, { role: 'user', content: 'hi' }], 8)

  // generation throughput (prefix cached → isolates output speed). Emit a windowed
  // reading every ~300ms so the needle tracks the live generation rate.
  const GEN = 'Explain in detail, step by step and across several paragraphs, how a helicopter main rotor produces lift, and how collective pitch, cyclic pitch, and the tail rotor each control the aircraft. Be thorough.'
  let gTok = 0, gMs = 0; const gPer = []
  for (let i = 0; i < 3; i++) {
    send({ type: 'step', label: `Generation ${i + 1}/3` })
    let wTok = 0, wStart = Date.now()
    const d = await chat([{ role: 'system', content: sys }, { role: 'user', content: GEN }], 160, () => {
      wTok++
      const dt = Date.now() - wStart
      if (dt >= 300) { send({ type: 'tps', phase: 'gen', value: +(wTok / (dt / 1000)).toFixed(1) }); wTok = 0; wStart = Date.now() }
    })
    gTok += d.predN; gMs += d.predMs
    gPer.push(tps(d.predN, d.predMs))
  }

  const cpus = os.cpus() || []
  send({
    type: 'done',
    genTps: tps(gTok, gMs), genPerRun: gPer,
    model, numCtx,
    machine: {
      cpu: cpus[0]?.model || os.arch(), cores: cpus.length || 0,
      ramGB: +(os.totalmem() / 1024 ** 3).toFixed(1), platform: os.platform(), arch: os.arch(),
    },
  })
}

// ── Real-streaming chat (llama-server OpenAI SSE) ────────────────────────────
// Talks to llama-server's streaming POST /v1/chat/completions directly and writes
// AI SDK data-stream parts so the existing useChat frontend works unchanged.

// Tools in OpenAI format. Shared with warm-up so the prefilled system+tools
// prefix is byte-identical and llama-server serves the first real turn from cache.
function buildTools() {
  const names = (AGENT?.toolAllowlist?.length ? AGENT.toolAllowlist : (AGENT?.tools || []).map(t => t.name))
  return names
    .map(n => (AGENT?.tools || []).find(t => t.name === n))
    .filter(t => t && TOOL_IMPLS[t.name])
    .map(t => ({ type: 'function', function: { name: t.name, description: t.description || '', parameters: t.parameters || { type: 'object', properties: {} } } }))
}

// Transient connection failures we can safely retry before any bytes are emitted.
const TRANSIENT_NET_RE = /ECONNRESET|ECONNREFUSED|fetch failed|socket hang up|other side closed|EPIPE/i
const isTransientNetErr = (e) =>
  TRANSIENT_NET_RE.test(`${e?.message || ''} ${e?.cause?.message || e?.cause || ''}`)

// Plain http transport (not undici fetch, which has hidden 300s headers/body
// timeouts that break long prefills). Applies one explicit, configurable idle
// timeout that fails loudly and is never retried.
const LLAMA_IDLE_TIMEOUT_MS = parseInt(process.env.ARISTO_LLAMA_IDLE_TIMEOUT_MS, 10) || 20 * 60 * 1000
class LlamaStreamError extends Error {}
const STREAM_CUT_MSG = 'החיבור למודל נקטע באמצע התשובה.'

function postLlamaStream(pathname, payload, signal) {
  const failure = { err: null }
  return new Promise((resolve, reject) => {
    const req = http.request(`${LLAMA_BASE}${pathname}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, agent: false, signal,
    }, (res) => resolve({ res, failure }))
    req.on('error', (e) => reject(failure.err || e))
    req.setTimeout(LLAMA_IDLE_TIMEOUT_MS, () => {
      failure.err = new LlamaStreamError(
        `המודל לא שלח נתונים במשך ${Math.round(LLAMA_IDLE_TIMEOUT_MS / 1000)} שניות — הבקשה בוטלה. ` +
        `(llama-server idle timeout: no bytes for ${LLAMA_IDLE_TIMEOUT_MS} ms; set ARISTO_LLAMA_IDLE_TIMEOUT_MS to change)`)
      req.destroy(failure.err)
    })
    req.end(JSON.stringify(payload))
  })
}

// Stream a single assistant turn from llama-server (/v1/chat/completions SSE),
// forwarding reasoning_content → `reasoning` and content → `text` parts live,
// accumulating streamed OpenAI tool_calls, and retrying on transient connection
// resets only before anything has been emitted.
async function streamOneLlamaTurn({ messages, tools, toolChoice, temp, send, signal, modelOverride, knownTools }) {
  const transientRetries = AGENT?.runtime?.recovery?.transient_retries || 1
  const sendCachePrompt = process.env.ARISTO_ENGINE !== 'vllm' && process.env.ARISTO_CACHE_PROMPT !== '0'
  for (let attempt = 0; ; attempt++) {
    const dec = new TextDecoder()
    let buf = '', content = '', emitted = false
    let gotDone = false, gotFinish = false, doneReason = null, thinkingChars = 0
    const tcMap = new Map()
    let promptTokens = 0, completionTokens = 0
    let cacheN = null, promptMs = null, predictedMs = null

    let failure = { err: null }, bodyStarted = false
    try {
      const sent = await postLlamaStream('/v1/chat/completions', {
        model: modelOverride || currentModel,
        messages,
        tools: tools?.length ? tools : undefined,
        tool_choice: (tools?.length && toolChoice) ? toolChoice : undefined,
        stream: true,
        stream_options: { include_usage: true },
        temperature: temp,
        max_tokens: AGENT?.runtime?.num_predict || undefined,
        ...(sendCachePrompt ? { cache_prompt: true } : {}),
        ...thinkingKwargs(),
      }, signal)
      const r = sent.res
      failure = sent.failure
      bodyStarted = true
      if (r.statusCode < 200 || r.statusCode >= 300) {
        let detail = ''
        try { for await (const c of r) detail += c } catch { /* ignore */ }
        throw new Error(`llama-server /v1/chat/completions returned ${r.statusCode}. ${detail.slice(0, 300)}`)
      }

      const handleLine = (raw) => {
        const line = raw.trim()
        if (!line || line.startsWith(':')) return
        if (!line.startsWith('data:')) return
        const payload = line.slice(5).trim()
        if (!payload) return
        if (payload === '[DONE]') { gotDone = true; return }
        let d; try { d = JSON.parse(payload) } catch { return }
        if (d.error) {
          const msg = typeof d.error === 'string' ? d.error : (d.error.message || JSON.stringify(d.error))
          throw new LlamaStreamError(`llama-server error mid-stream: ${msg}`)
        }
        const choice = d.choices?.[0]
        const delta = choice?.delta || {}
        const reasoning = delta.reasoning_content || delta.reasoning
        if (reasoning) {
          send('reasoning', reasoning)
          emitted = true
          thinkingChars += reasoning.length
        }
        if (Array.isArray(delta.tool_calls)) {
          for (const tc of delta.tool_calls) {
            const idx = tc.index ?? 0
            let cur = tcMap.get(idx)
            if (!cur) { cur = { id: '', name: '', argsStr: '' }; tcMap.set(idx, cur) }
            if (tc.id) cur.id = tc.id
            if (tc.function?.name) cur.name += tc.function.name
            if (typeof tc.function?.arguments === 'string') cur.argsStr += tc.function.arguments
            else if (tc.function?.arguments && typeof tc.function.arguments === 'object') {
              cur.argsStr = JSON.stringify(tc.function.arguments)
            }
          }
        }
        if (delta.content) {
          content += delta.content
          send('text', delta.content)
          emitted = true
        }
        if (choice?.finish_reason) {
          gotFinish = true
          doneReason = choice.finish_reason
        }
        if (d.usage) {
          promptTokens = d.usage.prompt_tokens || promptTokens
          completionTokens = d.usage.completion_tokens || completionTokens
        }
        if (d.timings) {
          if (!promptTokens && d.timings.prompt_n) promptTokens = d.timings.prompt_n
          if (!completionTokens && d.timings.predicted_n) completionTokens = d.timings.predicted_n
          if (d.timings.cache_n != null) cacheN = d.timings.cache_n
          if (d.timings.prompt_ms != null) promptMs = Math.round(d.timings.prompt_ms)
          if (d.timings.predicted_ms != null) predictedMs = Math.round(d.timings.predicted_ms)
        }
      }

      for await (const chunk of r) {
        buf += dec.decode(chunk, { stream: true })
        let nl
        while ((nl = buf.indexOf('\n')) >= 0) {
          const line = buf.slice(0, nl); buf = buf.slice(nl + 1)
          handleLine(line)
        }
      }
      buf += dec.decode()
      handleLine(buf)
      if (!gotDone && !gotFinish) {
        throw new LlamaStreamError(STREAM_CUT_MSG + ' (llama-server stream ended without a done marker — the server may have crashed, e.g. low RAM/VRAM; see the llama log)')
      }
    } catch (e) {
      if (failure.err) e = failure.err
      else if (bodyStarted && !signal.aborted && !(e instanceof LlamaStreamError) &&
               (e?.code === 'ECONNRESET' || /aborted|ECONNRESET/i.test(e?.message || ''))) {
        e = new LlamaStreamError(`${STREAM_CUT_MSG} (llama-server connection dropped mid-stream: ${e.message || e.code})`)
      }
      if (!(e instanceof LlamaStreamError) && attempt < transientRetries - 1 && !emitted && !signal.aborted && isTransientNetErr(e)) {
        console.log(`[api] chat: transient llama-server connection drop, retrying (attempt ${attempt + 1}/${transientRetries})`)
        await new Promise((r) => setTimeout(r, 150 * (attempt + 1)))
        continue
      }
      throw e
    }

    const isKnown = (n) => (knownTools ? knownTools.includes(n) : !!TOOL_IMPLS[n])
    const toolCalls = []
    for (const [idx, tc] of [...tcMap.entries()].sort((a, b) => a[0] - b[0])) {
      if (!tc.name || !isKnown(tc.name)) continue
      let args = {}
      if (tc.argsStr) { try { args = JSON.parse(tc.argsStr) } catch { args = {} } }
      toolCalls.push({ id: tc.id || `call_${idx}_${tc.name}`, name: tc.name, args: args || {} })
    }

    return { content, toolCalls, promptTokens, completionTokens, cacheN, promptMs, predictedMs, doneReason: doneReason || 'stop', thinkingChars }
  }
}

// A "not found in the documents" style answer — mirrors the lab's _is_refusal.
// Markers come from the shared recovery policy; English markers are lowercase,
// Hebrew is case-insensitive, so lowercasing the text is enough.
function isRefusal(text, markers) {
  const low = (text || '').toLowerCase()
  return markers.some(m => low.includes(m))
}

const PRUNED_TOOL_STUB = '[earlier tool result pruned to fit context]'
const RAW_TOOL_CALL_RE = /<tool_call\b[\s\S]*?(?:<\/tool_call>|$)|<\|tool_call>[\s\S]*?(?:<tool_call\|>|$)/gi
const RAW_TOOL_CALL_NUDGE = 'Tool calls are no longer available. Do not output <tool_call> markup. Based only on the documents you have read, give your final plain-text answer now.'

function hasRawToolCallMarkup(text) {
  RAW_TOOL_CALL_RE.lastIndex = 0
  return RAW_TOOL_CALL_RE.test(text || '')
}

function stripRawToolCallMarkup(text) {
  return (text || '')
    .replace(RAW_TOOL_CALL_RE, '')
    .replace(/<\/?tool_call>|<\|tool_call>|<tool_call\|>/gi, '')
    .trim()
}

function estimatePromptTokens(messages, tools) {
  let chars = 0
  for (const m of messages) {
    chars += 24
    if (typeof m.content === 'string') chars += m.content.length
    if (Array.isArray(m.tool_calls)) {
      for (const tc of m.tool_calls) {
        chars += (tc.function?.name?.length || 0) + (tc.function?.arguments?.length || 0) + 32
      }
    }
  }
  const toolChars = tools?.length ? JSON.stringify(tools).length : 0
  // Conservative ratio (~1.65 chars/token) for mixed Hebrew/Markdown/code.
  return Math.ceil(chars / 1.65) + Math.ceil(toolChars / 2.5) + 64
}

function fitMessagesToContext(messages, tools, ctxLength, numPredict) {
  const ctx = ctxLength || 32768
  const out = numPredict || 2048
  const maxPromptTokens = Math.max(4096, ctx - out - 1024)
  if (estimatePromptTokens(messages, tools) <= maxPromptTokens) return 0

  let pruned = 0
  let lastAssistantToolIdx = -1
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role === 'assistant' && Array.isArray(messages[i].tool_calls)) {
      lastAssistantToolIdx = i
      break
    }
  }

  for (let i = 1; i < messages.length; i++) {
    if (estimatePromptTokens(messages, tools) <= maxPromptTokens) break
    if (lastAssistantToolIdx >= 0 && i >= lastAssistantToolIdx) break
    const m = messages[i]
    if (m.role === 'tool' && typeof m.content === 'string' && m.content !== PRUNED_TOOL_STUB) {
      m.content = PRUNED_TOOL_STUB
      pruned++
    }
  }

  let lastUserIdx = -1
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role === 'user') { lastUserIdx = i; break }
  }
  for (let i = 1; i < lastUserIdx; i++) {
    if (estimatePromptTokens(messages, tools) <= maxPromptTokens) break
    const m = messages[i]
    if ((m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string' && m.content.length > 200) {
      m.content = m.content.slice(0, 120) + '\n[earlier message trimmed to fit context]'
      pruned++
    }
  }
  for (let i = 1; i < messages.length; i++) {
    if (estimatePromptTokens(messages, tools) <= maxPromptTokens) break
    const m = messages[i]
    if (m.role === 'tool' && typeof m.content === 'string' && m.content.length > 1500) {
      m.content = m.content.slice(0, 1200) + '\n[tool result trimmed to fit context]'
      pruned++
    }
  }
  return pruned
}

// Drive the full multi-step agent loop, writing AI SDK data-stream parts.
async function streamChatResponse({ writer, systemPrompt, uiMessages, signal, annotations }) {
  const send = (type, value) => writer.write(formatDataStreamPart(type, value))
  // Per-request id prefix: the SDK copies start_step messageIds onto the assistant
  // message, so a fixed 'aristo-step-N' made every answer share one id.
  const rid = Math.random().toString(36).slice(2, 10)
  if (annotations) send('message_annotations', annotations)
  const temp = AGENT?.runtime?.temperature ?? 0
  const maxSteps = AGENT?.runtime?.max_steps || 10
  const ctxLength = AGENT?.model?.context_length || 32768
  const numPredict = AGENT?.runtime?.num_predict || 2048
  const tools = buildTools()

  // History → plain user/assistant text. Reasoning is display-only and prior tool
  // mechanics aren't needed to continue; the current turn's tool calls/results are
  // built below in OpenAI's native shape.
  const uiText = (m) => {
    if (Array.isArray(m.parts)) {
      const t = m.parts.filter(p => p.type === 'text').map(p => p.text).join('')
      if (t) return t
    }
    return typeof m.content === 'string' ? m.content : ''
  }
  const messages = [{ role: 'system', content: systemPrompt }]
  for (const m of uiMessages || []) {
    if (m.role !== 'user' && m.role !== 'assistant') continue
    const text = uiText(m)
    if (text) messages.push({ role: m.role, content: text })
  }
  // Request-scoped question for the semantic supplement in search_content.
  const userQuestion = [...messages].reverse().find(m => m.role === 'user')?.content || ''
  currentQuestion = userQuestion

  // Loop error-recovery policy — read from the shared agent package.
  const rec = AGENT?.runtime?.recovery || {}
  const recEmpty = rec.empty_turn_nudge || 'Your last reply was empty. Based only on the documents you have read, give your final answer now.'
  const recFinal = rec.max_steps_final || 'Based only on the documents you have read, give your final answer now.'
  const recPointer = rec.refusal_pointer_nudge || 'Your last search result was CUT and said more matching lines exist (see its final bracketed note, which names the file). Search that file with path=<that file> and a refined pattern, then answer from what you find.'
  const recRefusalMarks = rec.refusal_markers || ['not found', 'no information', 'not available', 'does not appear', "couldn't find"]
  const recPointerMarks = rec.pointer_markers || ['more matching lines in', "refine the pattern or narrow with 'path'"]

  let promptTokens = 0, completionTokens = 0
  let emptyRetry = false, pointerRetry = false, unfollowedPointer = false, answered = false
  let finalTurn = null
  for (let step = 0; step < maxSteps; step++) {
    const pruned = fitMessagesToContext(messages, tools, ctxLength, numPredict)
    if (pruned > 0) console.log(`[api] context guard pruned ${pruned} message(s) before step ${step} (ctx=${ctxLength})`)
    send('start_step', { messageId: `aristo-${rid}-step-${step}` })
    const turn = await streamOneLlamaTurn({ messages, tools, temp, send, signal })
    promptTokens += turn.promptTokens
    completionTokens += turn.completionTokens
    const stepUsage = { promptTokens: turn.promptTokens, completionTokens: turn.completionTokens }

    if (turn.toolCalls.length) {
      messages.push({
        role: 'assistant',
        content: turn.content || null,
        tool_calls: turn.toolCalls.map(tc => ({
          id: tc.id,
          type: 'function',
          function: { name: tc.name, arguments: JSON.stringify(tc.args || {}) },
        })),
      })
      unfollowedPointer = false
      for (const tc of turn.toolCalls) {
        send('tool_call', { toolCallId: tc.id, toolName: tc.name, args: tc.args })
        let result
        try { result = capToolResult(await TOOL_IMPLS[tc.name](tc.args, { question: userQuestion })) }
        catch (e) { result = { error: e.message } }
        send('tool_result', { toolCallId: tc.id, result })
        const resText = typeof result === 'string' ? result : JSON.stringify(result)
        messages.push({ role: 'tool', tool_call_id: tc.id, content: resText })
        if (recPointerMarks.some(m => resText.includes(m))) unfollowedPointer = true
      }
      send('finish_step', { finishReason: 'tool-calls', usage: stepUsage, isContinued: false })
      continue
    }

    // No tool calls: recover a glitchy turn once, else accept the answer.
    const content = (turn.content || '').trim()
    if (!content && !emptyRetry) {
      emptyRetry = true
      messages.push({ role: 'user', content: recEmpty })
      send('finish_step', { finishReason: 'stop', usage: stepUsage, isContinued: true })
      continue
    }
    if (content && isRefusal(content, recRefusalMarks) && unfollowedPointer && !pointerRetry) {
      pointerRetry = true
      messages.push({ role: 'user', content: recPointer })
      send('finish_step', { finishReason: 'stop', usage: stepUsage, isContinued: true })
      continue
    }

    send('finish_step', { finishReason: turn.doneReason === 'length' ? 'length' : 'stop', usage: stepUsage, isContinued: false })
    answered = true
    finalTurn = turn
    break
  }

  // Out of steps: force one final answer keeping `tools` identical + tool_choice="none"
  // so the <system+tools> KV cache prefix at token 0 stays 100% intact.
  if (!answered) {
    messages.push({ role: 'user', content: recFinal })
    const pruned = fitMessagesToContext(messages, tools, ctxLength, numPredict)
    if (pruned > 0) console.log(`[api] context guard pruned ${pruned} message(s) before final step (ctx=${ctxLength})`)
    let bufText = ''
    const bufferedSend = (type, value) => {
      if (type === 'text') bufText += value
      else send(type, value)
    }
    const runFinal = async (stepId) => {
      bufText = ''
      send('start_step', { messageId: stepId })
      try {
        return await streamOneLlamaTurn({ messages, tools, toolChoice: 'none', temp, send: bufferedSend, signal })
      } catch (e) {
        const partial = stripRawToolCallMarkup(bufText)
        if (partial) send('text', partial)
        throw e
      }
    }

    let turn = await runFinal(`aristo-${rid}-step-final`)
    promptTokens += turn.promptTokens
    completionTokens += turn.completionTokens
    if (turn.toolCalls?.length || hasRawToolCallMarkup(turn.content)) {
      console.warn('[api] chat: forced-final turn emitted tool call/XML; retrying once with plain-text nudge')
      send('finish_step', { finishReason: 'stop', usage: { promptTokens: turn.promptTokens, completionTokens: turn.completionTokens }, isContinued: true })
      messages.push({ role: 'assistant', content: turn.content || '' })
      messages.push({ role: 'user', content: RAW_TOOL_CALL_NUDGE })
      fitMessagesToContext(messages, tools, ctxLength, numPredict)
      turn = await runFinal(`aristo-${rid}-step-final-retry`)
      promptTokens += turn.promptTokens
      completionTokens += turn.completionTokens
    }

    const cleaned = hasRawToolCallMarkup(turn.content) ? stripRawToolCallMarkup(turn.content) : turn.content
    turn = { ...turn, content: cleaned }
    if (turn.content) send('text', turn.content)
    send('finish_step', { finishReason: turn.doneReason === 'length' ? 'length' : 'stop', usage: { promptTokens: turn.promptTokens, completionTokens: turn.completionTokens }, isContinued: false })
    finalTurn = turn
  }

  const problem = visibleOutcomeProblem(finalTurn)
  if (problem) {
    console.error(`[api] chat: ${problem.log}`)
    send('error', problem.ui)
    return
  }
  send('finish_message', { finishReason: 'stop', usage: { promptTokens, completionTokens } })
}

// Why the final answer turn is not a complete, visible answer (null if it is).
function visibleOutcomeProblem(turn) {
  if (!turn) return null
  const np = AGENT?.runtime?.num_predict
  const why = `done_reason=${turn.doneReason ?? 'n/a'}, thinking=${turn.thinkingChars ?? 0} chars, answer=${(turn.content || '').trim().length} chars, num_predict=${np ?? 'unset'}`
  if (!(turn.content || '').trim()) {
    return {
      log: `no answer text after recovery (${why})`,
      ui: turn.doneReason === 'length'
        ? `המודל הגיע למגבלת אורך הפלט בזמן החשיבה ולא הספיק לכתוב תשובה. נסו שוב או נסחו את השאלה בצורה ממוקדת יותר. (no answer: ${why})`
        : `המודל סיים בלי לכתוב תשובה (רק חשיבה). נסו לשאול שוב. (no answer: ${why})`,
    }
  }
  if (turn.doneReason === 'length') {
    return {
      log: `answer truncated by the output limit (${why})`,
      ui: `התשובה נקטעה: המודל הגיע למגבלת אורך הפלט לפני שסיים. (truncated: ${why})`,
    }
  }
  return null
}

const server = http.createServer(async (req, res) => {
  // CORS headers — required for Electron renderer to call this
  res.setHeader('Access-Control-Allow-Origin', '*')
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, PATCH, DELETE, OPTIONS')
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type')

  if (req.method === 'OPTIONS') {
    res.writeHead(200)
    res.end()
    return
  }

  if (req.method === 'GET' && req.url === '/health') {
    res.writeHead(200)
    res.end('ok')
    return
  }

  // Warm-up status — verifies live chat server /health once warm-up completed so
  // a crashed/restarting server never reports stale ready: true.
  if (req.method === 'GET' && req.url === '/ready') {
    const mStatus = modelManager ? modelManager.getStatus() : null
    if (mStatus?.activeModelId) currentModel = mStatus.activeModelId
    let ready = modelReady && !mStatus?.switching
    let err = mStatus?.error || modelError
    if (ready) {
      try {
        const h = await fetch(`${LLAMA_BASE}/health`, { signal: AbortSignal.timeout(2000) })
        if (!h.ok) {
          ready = false
          err = `chat server /health returned ${h.status}`
        }
      } catch (e) {
        ready = false
        err = `chat server unreachable: ${e?.message || e}`
      }
    }
    const phase = ready ? 'ready' : (err ? 'error' : (mStatus?.phase || 'starting'))
    res.writeHead(200, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify({
      ready,
      model: currentModel,
      modelLabel: mStatus?.modelLabel || currentModel,
      engine: mStatus?.engine || activeEngineName(),
      phase,
      progress: mStatus?.progress ?? (ready ? 100 : 0),
      detail: mStatus?.detail || '',
      error: err,
    }))
    return
  }

  // List auto-detected models in resources/models/ (including split halbana bundles)
  if (req.method === 'GET' && (req.url === '/models' || req.url.startsWith('/models?'))) {
    const urlObj = new URL(req.url, 'http://localhost')
    const doRescan = urlObj.searchParams.get('rescan') === '1'
    if (modelManager) {
      const st = modelManager.getStatus({ doRescan })
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ ...st, ready: modelReady && !st.switching }))
    } else {
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({
        activeModelId: currentModel,
        modelLabel: currentModel,
        engine: activeEngineName(),
        switching: false,
        ready: modelReady,
        phase: modelReady ? 'ready' : (modelError ? 'error' : 'starting'),
        progress: modelReady ? 100 : 0,
        detail: '',
        error: modelError,
        models: currentModel ? [{
          id: currentModel,
          label: currentModel,
          engine: activeEngineName(),
          sourceMode: 'assembled',
          assembled: true,
          available: true,
          reason: null,
          totalBytes: 0,
          partCount: 1,
        }] : [],
        embed: null,
      }))
    }
    return
  }

  // Switch active model live (re-assembles split halbana files if needed, then warms up)
  if (req.method === 'POST' && req.url === '/models/select') {
    if (!modelManager) {
      res.writeHead(400, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: 'החלפת מודל אינה זמינה במצב שרת חיצוני.' }))
      return
    }
    if (activeChatRequests > 0) {
      res.writeHead(409, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: 'לא ניתן להחליף מודל בזמן יצירת תשובה. עצור את השיחה ונסה שוב.' }))
      return
    }
    if (modelManager.switching) {
      res.writeHead(409, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: 'החלפת מודל כבר מתבצעת.' }))
      return
    }
    let body
    try {
      body = await new Promise((resolve, reject) => {
        let data = ''
        req.on('data', chunk => { data += chunk })
        req.on('end', () => { try { resolve(JSON.parse(data || '{}')) } catch (e) { reject(e) } })
      })
    } catch (e) {
      res.writeHead(400, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: `Bad request: ${e.message}` }))
      return
    }
    const targetId = String(body?.id || '').trim()
    if (!targetId) {
      res.writeHead(400, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: 'Missing model id' }))
      return
    }
    const status = modelManager.getStatus({ doRescan: true })
    const found = status.models.find((m) => m.id === targetId)
    if (!found) {
      res.writeHead(404, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: `המודל "${targetId}" לא נמצא בתיקיית המודלים.` }))
      return
    }
    if (!found.available) {
      res.writeHead(400, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: found.reason || `המודל "${targetId}" אינו זמין להרצה.` }))
      return
    }

    const gen = ++warmUpGen
    modelReady = false
    modelError = null
    currentModel = targetId
    ;(async () => {
      const act = await modelManager.activateModel(targetId, { persist: true })
      if (gen !== warmUpGen) return
      if (!act.ok) {
        modelError = act.error || `שגיאה בטעינת ${targetId}`
        return
      }
      currentModel = act.model.id
      await warmUpModel(gen)
    })()

    res.writeHead(200, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify({ ok: true, model: targetId, switching: true }))
    return
  }

  // Lightweight live memory stats for the htop-style meter.
  if (req.method === 'GET' && req.url === '/memory') {
    const total = os.totalmem()
    const free = availableMemory()
    // qwen4-lite keeps its weights in GPU memory, so they are not part of the RAM meter.
    const engine = activeEngineName()
    const chatBytes = (engine === 'qwen4-lite' || engine === 'qwen4') ? 0 : ggufTotalSize(process.env.ARISTO_MODEL_PATH)
    const loaded = modelReady ? chatBytes + ggufTotalSize(process.env.ARISTO_EMBED_MODEL_PATH) : 0
    res.writeHead(200, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify({ total, free, used: total - free, loaded }))
    return
  }

  // Context-window size + the fixed base cost (system prompt + tool schemas).
  // The client adds an estimate of the conversation tokens to draw the meter,
  // so it updates live (and drops the moment the history is compacted).
  if (req.method === 'GET' && req.url === '/context') {
    const baseTokens = AGENT
      ? Math.ceil((currentSystemPrompt.length + JSON.stringify(AGENT.tools || []).length) / 3.5)
      : 0
    res.writeHead(200, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify({ total: AGENT?.model?.context_length || 0, baseTokens }))
    return
  }

  // System prompt — view the current (possibly edited) prompt.
  if (req.method === 'GET' && req.url === '/system-prompt') {
    res.writeHead(200, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify({
      prompt: currentSystemPrompt,
      isDefault: currentSystemPrompt === (AGENT?.system_prompt || ''),
    }))
    return
  }

  // System prompt — edit + reload it live. Takes effect on the next message; the
  // chat history is intentionally left untouched. `{ reset: true }` reverts to the
  // package default. Persists to the override file so the change survives restarts.
  if (req.method === 'POST' && req.url === '/system-prompt') {
    try {
      const body = await new Promise((resolve, reject) => {
        let data = ''
        req.on('data', (c) => { data += c })
        req.on('end', () => { try { resolve(JSON.parse(data || '{}')) } catch (e) { reject(e) } })
      })
      if (body.reset) {
        currentSystemPrompt = AGENT?.system_prompt || ''
        try { fs.existsSync(SYSTEM_PROMPT_OVERRIDE) && fs.unlinkSync(SYSTEM_PROMPT_OVERRIDE) } catch {}
      } else {
        const prompt = typeof body.prompt === 'string' ? body.prompt.trim() : ''
        if (!prompt) {
          res.writeHead(400, { 'Content-Type': 'application/json' })
          res.end(JSON.stringify({ error: 'System prompt cannot be empty.' }))
          return
        }
        currentSystemPrompt = prompt
        try {
          fs.mkdirSync(DATA_DIR, { recursive: true })
          fs.writeFileSync(SYSTEM_PROMPT_OVERRIDE, prompt, 'utf-8')
        } catch (e) { console.warn('[api] could not persist system-prompt override:', e.message) }
      }
      learning.recordManual(currentSystemPrompt, { reset: !!body.reset })  // every prompt change is a version
      console.log(`[api] system prompt reloaded (${currentSystemPrompt.length} chars)${body.reset ? ' [reset to default]' : ''}`)
      reprimeSystemPrompt()  // fire-and-forget: warm the new prefix so the next message is fast
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ ok: true, length: currentSystemPrompt.length, isDefault: currentSystemPrompt === (AGENT?.system_prompt || '') }))
    } catch (e) {
      res.writeHead(500, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: e.message }))
    }
    return
  }

  // Compact the conversation: summarize it into one concise message so the
  // context window is freed (Claude-style /compact). The client replaces its
  // history with the returned summary.
  if (req.method === 'POST' && req.url === '/compact') {
    if (!AGENT || !currentModel) {
      res.writeHead(503, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: 'Model not ready.' }))
      return
    }
    try {
      const body = await new Promise((resolve, reject) => {
        let data = ''
        req.on('data', (c) => { data += c })
        req.on('end', () => { try { resolve(JSON.parse(data)) } catch (e) { reject(e) } })
      })
      const SUMMARY_OUT = 2048
      const ctxTokens = AGENT?.model?.context_length || 32768
      const maxInChars = Math.max(4000, Math.round((ctxTokens - SUMMARY_OUT - 256) * 2.5))
      const transcript = (body.messages || []).map((m) => {
        const text = Array.isArray(m.parts)
          ? m.parts.filter((p) => p.type === 'text').map((p) => p.text).join(' ')
          : (m.content || '')
        const calls = Array.isArray(m.parts)
          ? m.parts.filter((p) => p.type === 'tool-invocation').map((p) => `[כלי: ${p.toolInvocation?.toolName}]`).join(' ')
          : ''
        return `${m.role === 'user' ? 'משתמש' : 'אריסטו'}: ${[text, calls].filter(Boolean).join(' ')}`.trim()
      }).join('\n\n').slice(-maxInChars)
      const r = await fetch(`${LLAMA_BASE}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: currentModel,
          stream: false,
          temperature: 0,
          max_tokens: SUMMARY_OUT,
          ...thinkingKwargs(),
          messages: [{
            role: 'user',
            content: `סכם את השיחה הבאה בין משתמש לעוזר. שמור על כל העובדות, ההחלטות, שמות הקבצים והממצאים הדרושים כדי להמשיך מכאן. כתוב סיכום תמציתי אך שלם בעברית.\n\n${transcript}\n\nסיכום:`,
          }],
        }),
      })
      if (!r.ok) throw new Error(`llama-server /v1/chat/completions returned ${r.status}`)
      const data = await r.json()
      const text = data.choices?.[0]?.message?.content || ''
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ summary: text.trim() }))
    } catch (e) {
      res.writeHead(500, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: e.message }))
    }
    return
  }


  // Speed check — runs the throughput benchmark and returns gen tok/s.
  if (req.method === 'POST' && req.url === '/speedtest') {
    if (!AGENT || !currentModel) {
      res.writeHead(503, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: 'Model not ready.' }))
      return
    }
    // Stream progress as SSE so the UI can animate a live speedometer. The client
    // aborting the fetch closes the request, which aborts the in-flight llama-server call.
    res.writeHead(200, {
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-cache',
      Connection: 'keep-alive',
      'X-Accel-Buffering': 'no',
    })
    const ac = new AbortController()
    res.on('close', () => { if (!res.writableEnded) ac.abort() })
    const send = (obj) => { try { res.write(`data: ${JSON.stringify(obj)}\n\n`) } catch {} }
    try {
      await runSpeedTest(send, ac.signal)
    } catch (e) {
      if (!ac.signal.aborted) send({ type: 'error', error: e.message })
    }
    res.end()
    return
  }

  console.log(`[api] ${req.method} ${req.url}`)

  if (req.method === 'POST' && req.url === '/chat') {
    if (!AGENT || !currentModel) {
      res.writeHead(503, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: agentLoadError || 'Agent package not loaded; the app cannot answer.' }))
      return
    }
    let body
    try {
      body = await new Promise((resolve, reject) => {
        let data = ''
        req.on('data', chunk => { data += chunk })
        req.on('end', () => {
          try { resolve(JSON.parse(data)) }
          catch (e) { reject(e) }
        })
      })
    } catch (e) {
      res.writeHead(400, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: `Bad chat request: ${e.message}` }))
      return
    }

    const msgCount = body.messages?.length || 0
    const lastMsg = body.messages?.[msgCount - 1]
    console.log(`[api] chat request: ${msgCount} messages, last from ${lastMsg?.role}`)

    // Auto pre-search: inject document context if enabled. The base prompt is the
    // current (possibly user-edited) system prompt.
    let systemPrompt = currentSystemPrompt
    const promptVersion = learning.activeVersion()  // snapshot: stamped on the answer for feedback
    if (body.autoSearch && lastMsg?.role === 'user') {
      const searchResults = await autoSearch(lastMsg.content)
      if (searchResults) {
        const context = searchResults.map(r => `[${r.file}:${r.line}] ${r.text}`).join('\n')
        systemPrompt += `\n\nRELEVANT DOCUMENT EXCERPTS (pre-searched for you — use these to answer, and call read_text_file for full context if needed):\n${context}`
        console.log(`[api] auto-search injected ${searchResults.length} results`)
      }
    }

    // Real token streaming straight from llama-server (see streamChatResponse).
    const ac = new AbortController()
    res.on('close', () => {
      if (!res.writableEnded) {
        console.log('[api] client disconnected mid-response — aborting llama-server call')
        ac.abort()
      }
    })
    pipeDataStreamToResponse(res, {
      onError: (error) => {
        const msg = (error && error.message) ? error.message : String(error)
        if (/internal server error|statuscode 500|\b500\b|memory|failed to load/i.test(msg)) {
          return `The model could not generate a response — most likely not enough free RAM/VRAM to load it. Close other apps and try again. (${msg})`
        }
        return msg
      },
      execute: async (writer) => {
        activeChatRequests++
        try {
          await streamChatResponse({ writer, systemPrompt, uiMessages: body.messages, signal: ac.signal, annotations: [{ prompt_version: promptVersion, model: currentModel }] })
        } catch (e) {
          if (ac.signal.aborted) return  // client stopped — end the stream quietly
          console.error('[api] chat stream error:', e?.message, '| cause:', e?.cause?.message || e?.cause || '(none)')
          throw e                        // real failure → onError emits it to the UI
        } finally {
          activeChatRequests = Math.max(0, activeChatRequests - 1)
        }
      },
    })
    res.on('finish', () => console.log(`[api] response stream complete (${res.statusCode})`))
    return
  }

  // ── Document Management ──────────────────────────────────────────────────

  // Read document content
  if (req.method === 'GET' && req.url.startsWith('/documents/') && req.url.endsWith('/content')) {
    const filename = decodeURIComponent(req.url.slice('/documents/'.length, -'/content'.length))
    try {
      const fullPath = safePath(filename)
      if (!fs.existsSync(fullPath)) {
        res.writeHead(404, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'File not found' }))
        return
      }
      const doc = await docCache.getDoc(fullPath)
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ filename, content: doc.text }))
    } catch (err) {
      res.writeHead(500, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: err.message }))
    }
    return
  }

  // Embedding-index status: disabled | fresh | stale | building | error | unknown (+progress).
  // Cheap by design (fingerprint vs in-memory index; no vector loads) — the UI polls it.
  if (req.method === 'GET' && req.url === '/embeddings/status') {
    let status = isEmbeddingsDisabled() ? 'disabled' : embedState.status
    try {
      if (status !== 'building' && status !== 'disabled') {
        const fp = corpusFingerprint(DOCS_PATH)
        status = (memIndex && memIndex.fingerprint === fp) ? 'fresh'
          : (status === 'error' ? 'error' : 'stale')
      }
    } catch { status = 'error' }
    res.writeHead(200, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify({
      status, done: embedState.done, total: embedState.total,
      error: embedState.error, builtAt: embedState.builtAt,
      blocks: memIndex ? memIndex.blocks.length : null,
      model: EMBED_MODEL,
    }))
    return
  }

  // Kick the embedding build (async; poll /embeddings/status for progress).
  if (req.method === 'POST' && req.url === '/embeddings/build') {
    if (isEmbeddingsDisabled()) {
      res.writeHead(202, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ started: false, alreadyBuilding: false, disabled: true }))
      return
    }
    const already = embedState.status === 'building'
    if (!already) buildEmbeddings(DOCS_PATH)  // fire and poll — errors land in embedState
    res.writeHead(202, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify({ started: !already, alreadyBuilding: already }))
    return
  }

  if (req.method === 'GET' && req.url === '/documents') {
    try {
      const files = walkDir(DOCS_PATH).map(f => {
        const stat = fs.statSync(path.join(DOCS_PATH, f))
        return { name: f, size: stat.size, modified: stat.mtime }
      })
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ files }))
    } catch (err) {
      res.writeHead(500, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: err.message }))
    }
    return
  }

  // Upload a document (multipart/form-data is complex — use raw body with filename header)
  if (req.method === 'POST' && req.url === '/documents') {
    const rawFilename = req.headers['x-filename']
    if (!rawFilename) {
      res.writeHead(400, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: 'Missing X-Filename header' }))
      return
    }
    let filename
    try {
      filename = decodeURIComponent(rawFilename)
    } catch {
      filename = rawFilename
    }
    if (filename.toLowerCase().endsWith('.doc')) {
      res.writeHead(415, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: 'קובצי ‎.doc ישנים אינם נתמכים — שמרו את הקובץ כ‑docx או PDF והעלו שוב.' }))
      return
    }

    try {
      const dest = safePath(filename)
      const dir = path.dirname(dest)
      if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true })

      const chunks = []
      req.on('data', chunk => chunks.push(chunk))
      req.on('end', () => {
        fs.writeFileSync(dest, Buffer.concat(chunks))
        docCache.clear()
        memIndex = null  // corpus changed → semantic index stale until rebuilt
        console.log(`[api] document uploaded: ${filename} (embedding index now stale)`)
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ success: true, filename, embeddingsStale: true }))
      })
    } catch (err) {
      res.writeHead(400, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: err.message }))
    }
    return
  }

  // Delete a document
  if (req.method === 'DELETE' && req.url.startsWith('/documents/')) {
    const filename = decodeURIComponent(req.url.slice('/documents/'.length))
    try {
      const fullPath = safePath(filename)
      if (!fs.existsSync(fullPath)) {
        res.writeHead(404, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'File not found' }))
        return
      }
      fs.unlinkSync(fullPath)
      docCache.clear()
      memIndex = null  // corpus changed → semantic index stale until rebuilt
      console.log(`[api] document deleted: ${filename} (embedding index now stale)`)
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ success: true, filename, embeddingsStale: true }))
    } catch (err) {
      res.writeHead(400, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: err.message }))
    }
    return
  }

  // Continuous Learning: feedback, prompt versions, compile sessions (api/learning.js)
  if (await learning.handle(req, res)) return

  res.writeHead(404)
  res.end()
})

// Created after the loop code so loop-conformance.test.js (which slices chat.js up
// to `const server`) needn't mock it; only referenced at request time.
const learning = createLearning({
  dataDir: DATA_DIR,
  packagePrompt: () => AGENT?.system_prompt || '',
  currentPrompt: () => currentSystemPrompt,
  applyPrompt: (text) => {
    currentSystemPrompt = text
    try {
      fs.mkdirSync(DATA_DIR, { recursive: true })
      fs.writeFileSync(SYSTEM_PROMPT_OVERRIDE, text, 'utf-8')
    } catch (e) { console.warn('[api] could not persist system-prompt override:', e.message) }
    reprimeSystemPrompt()
  },
  currentModel: () => currentModel,
  numCtx: AGENT?.model?.context_length || 32768,
  streamOneLlamaTurn,
  listDirectory: (args) => TOOL_IMPLS.list_directory(args),
  listDocs: () => { try { return walkDir(DOCS_PATH) } catch { return [] } },
  pipeDataStreamToResponse,
  formatDataStreamPart,
})

// ARISTO_API_PORT: test-only override (the app and UI always use 3001).
server.listen(Number(process.env.ARISTO_API_PORT ?? 3001), () => {
  console.log(`[api] listening on http://localhost:${server.address().port}`)
  warmUpModel()
})

// Warm-up: wait for the local chat server (auto-selected by modelManager) to finish loading (/health -> 200),
// then prime the system+tools prompt prefix so the user's FIRST question is fast.
async function warmUpModel(gen = ++warmUpGen) {
  const sleep = (ms) => new Promise(res => setTimeout(res, ms))
  try {
    if (!AGENT) {
      if (gen === warmUpGen) modelError = agentLoadError || 'Agent package not loaded.'
      console.warn('[api] warm-up skipped: no agent package')
      return
    }
    if (modelManager) {
      await modelManager.waitUntilSpawned()
      if (gen !== warmUpGen) return
      const st = modelManager.getStatus()
      if (st.activeModelId) currentModel = st.activeModelId
      if (st.error) {
        modelError = st.error
        return
      }
    }
    if (!currentModel) {
      if (gen === warmUpGen) modelError = 'לא נמצאו מודלים בתיקיית המודלים.'
      return
    }
    const t0 = Date.now()
    // 1) Wait (up to ~5 min) for the chat server's /health to return 200.
    //    Both qwen4-lite and llama-server return 503 while loading weights into RAM/VRAM.
    let up = false
    for (let i = 0; i < 300 && !up; i++) {
      if (gen !== warmUpGen) return
      const crashed = modelManager?.getStatus().error
      if (crashed) {
        modelError = crashed
        console.warn(`[api] warm-up: ${modelError}`)
        return
      }
      try {
        const h = await fetch(`${LLAMA_BASE}/health`)
        if (h.ok) { up = true; break }
      } catch { /* not listening yet */ }
      await sleep(1000)
    }
    if (gen !== warmUpGen) return
    if (!up) {
      const engine = activeEngineName()
      if (engine === 'qwen4-lite' || engine === 'qwen4') {
        modelError = `qwen4-lite did not become ready. Ensure tiles-v1-lite-20g.q4w, tiles-v1.q4t, tokenizer files and q4gpu.dll (Windows) / libq4gpu.so (Linux) are in resources/models/qwen4, and check the NVIDIA driver and the log.`
      } else {
        modelError = memoryHint() || `llama-server did not become ready. Ensure ${AGENT.model?.file || 'chat model'} is in resources/models and check the llama log.`
      }
      console.warn(`[api] warm-up: ${modelError}`)
      return
    }

    // 2) One warm-up generation through the SAME path as a real chat (system
    // prompt + tool schemas) so the server prefills and caches that fixed prefix.
    const tools = buildTools()
    const r = await fetch(`${LLAMA_BASE}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: currentModel,
        messages: [{ role: 'system', content: currentSystemPrompt }, { role: 'user', content: 'hi' }],
        tools: tools.length ? tools : undefined,
        stream: false,
        max_tokens: 1,
        temperature: 0,
        ...thinkingKwargs(),
      }),
    })
    if (gen !== warmUpGen) return
    if (r.ok) {
      modelReady = true
      modelError = null
      console.log(`[api] warmed up model ${currentModel} (weights + prompt prefix) in ${((Date.now() - t0) / 1000).toFixed(1)}s`)
    } else {
      const detail = (await r.text().catch(() => '')).slice(0, 300)
      modelError = memoryHint() || `The model failed to warm up (HTTP ${r.status}).${detail ? ' ' + detail : ''}`
      console.warn(`[api] warm-up returned HTTP ${r.status}: ${modelError}`)
    }
  } catch (e) {
    modelError = memoryHint() || `Warm-up failed: ${e.message}`
    console.warn(`[api] ${modelError}`)
  }
}

module.exports = { server }
