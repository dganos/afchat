const http = require('http')
const path = require('path')
const fs = require('fs')
const os = require('os')
const crypto = require('crypto')
const { createLearning } = require('./learning')
const { pipeDataStreamToResponse, formatDataStreamPart } = require('ai')
const mammoth = require('mammoth')
const { PDFParse } = require('pdf-parse')

const { availableMemory } = require('./available-memory')
const { loadPackage, ggufTotalSize } = require('./agent-package')

// The app talks ONLY to its own bundled llama-server instances, which the
// launcher (main.js / start-server.js) starts on private localhost ports:
//   - LLAMA_PORT (default 11435): chat model (qwen3.8-27b)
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

// Single chat model pinned by the agent package (qwen3.8-27b via llama-server).
const currentModel = AGENT?.model?.id || null
// Flips true once llama-server has loaded the model and primed the system prefix,
// so the UI shows a boot loader and blocks input until the first question is fast.
let modelReady = false
// Set to a human-readable reason when startup/warm-up fails so the UI surfaces it.
let modelError = null

function memoryHint() {
  try {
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

// ── Tools ────────────────────────────────────────────────────────────────────

// Helper: recursive directory walk, returns relative file paths
function walkDir(dir, base = '') {
  const entries = fs.readdirSync(dir, { withFileTypes: true })
  return entries.flatMap(e => {
    const rel = base ? `${base}/${e.name}` : e.name
    return e.isDirectory()
      ? walkDir(path.join(dir, e.name), rel)
      : [rel]
  })
}

// Helper: validate path stays within DOCS_PATH (security)
function safePath(filepath) {
  const resolved = path.resolve(DOCS_PATH, filepath)
  if (!resolved.startsWith(path.resolve(DOCS_PATH))) {
    throw new Error('Access denied: path outside documents directory')
  }
  return resolved
}

// Helper: extract plain text from any supported file type. Reading PDFs/DOCX
// as utf-8 produces binary garbage, which then leaks into the model context.
async function extractText(fullPath) {
  const ext = path.extname(fullPath).toLowerCase()
  if (ext === '.pdf') {
    const buf = fs.readFileSync(fullPath)
    const parser = new PDFParse({ data: buf })
    const data = await parser.getText()
    return data.text
  }
  if (ext === '.docx') {
    const result = await mammoth.extractRawText({ path: fullPath })
    return result.value
  }
  if (ext === '.doc') {
    // Legacy binary Word — mammoth handles only .docx; reading .doc as utf-8
    // injects binary garbage into the blocks/catalog/grep. Skip it loudly.
    throw new Error(`legacy .doc is not supported — save "${path.basename(fullPath)}" as .docx or PDF`)
  }
  return fs.readFileSync(fullPath, 'utf-8')
}

// Tool IMPLEMENTATIONS only — the model-facing CONTRACTS (descriptions + JSON
// schemas) live in the agent package and are bound to these by name below. Param
// names match the package's canonical schema (path / head / tail / pattern /
// context), so the lab (MCP) and Aristo present the model identical tools.

// search_content: a content/grep search mirroring afchat_lab's _grep_corpus —
// case-insensitive substring; "A OR B" matches a line containing either; context=N
// returns the N lines AFTER each match; sandboxed to DOCS_PATH.
// When context is OMITTED each match is expanded to its whole enclosing
// STRUCTURE — the entire markdown table or paragraph plus the nearest section
// heading — because facts often sit in table rows that don't repeat the matched
// header/label keyword; overlapping matches collapse into one block. An explicit
// context=0 is honored (compact listing, e.g. a "## " heading catalog).
// Strip bidi/zero-width marks (LRM/RLM, embeddings, isolates, ZWSP/ZWNJ/ZWJ, BOM) so a
// Hebrew↔Latin boundary can't silently break a literal substring match.
const stripMarks = s => s.replace(/[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]/g, '')


// The line indices of the structural block enclosing match line i — MUST mirror
// afchat_lab's _block_indices exactly (SAME AGENT rule). Table line → the whole
// contiguous table; otherwise the enclosing paragraph (contiguous non-blank
// lines). The nearest preceding heading (≤60 lines back) is prepended as a
// breadcrumb. Blocks longer than cap are windowed around the match; a table
// always keeps its 2 header lines.
const HEADING_RE = /^#{1,6}\s/
const rangeIdx = (s, e) => Array.from({ length: e - s + 1 }, (_, k) => s + k)
function blockIndices(lines, i, cap = 40) {
  let idx
  if (lines[i].trimStart().startsWith('|')) {
    let s = i
    while (s > 0 && lines[s - 1].trimStart().startsWith('|')) s--
    let e = i
    while (e + 1 < lines.length && lines[e + 1].trimStart().startsWith('|')) e++
    idx = rangeIdx(s, e)
    if (idx.length > cap) {
      const ws = Math.max(s + 2, i - 3)
      idx = [s, s + 1, ...rangeIdx(ws, Math.min(e, ws + cap - 3))]
    }
  } else {
    let s = i
    while (s > 0 && lines[s - 1].trim()) s--
    let e = i
    while (e + 1 < lines.length && lines[e + 1].trim()) e++
    if (e - s + 1 > cap) {
      s = Math.max(s, i - (cap >> 1))
      e = Math.min(e, s + cap - 1)
    }
    idx = rangeIdx(s, e)
  }
  for (let j = idx[0] - 1; j >= Math.max(0, idx[0] - 60); j--) {
    if (HEADING_RE.test(lines[j].trimStart())) { idx.unshift(j); break }
  }
  return idx
}

// One catalog line per document: filename — title: first section headings.
// This is what list_directory returns to the model: a bare file listing forces
// blind document selection by NAME alone; the catalog shows each document's `# `
// title and its first 6 `## ` headings so selection becomes reading, not
// guessing. Capped per line (long/garbled headings exist) so a large corpus
// stays under the tool-result char cap. MUST mirror afchat_lab's
// _corpus_catalog exactly (SAME AGENT rule).
async function corpusCatalog(baseDir) {
  const lines = []
  for (const rel of walkDir(baseDir).sort()) {
    let doc
    try { doc = (await extractText(path.join(baseDir, rel))).split('\n') } catch { lines.push(rel); continue }
    let title = ''
    const secs = []
    for (const l of doc) {
      const ls = l.trimStart()
      if (!title && ls.startsWith('# ')) title = ls.slice(2).trim().split(/\s+/).join(' ')
      else if (ls.startsWith('## ')) secs.push(ls.slice(3).trim().split(/\s+/).join(' '))
    }
    let line = rel + (title ? ' — ' + title.slice(0, 80) : '')
    if (secs.length) {
      let shown = secs.slice(0, 6).join('; ')
      if (shown.length > 180) shown = shown.slice(0, 180) + '…'
      line += ': ' + shown
      if (secs.length > 6) line += ` (+${secs.length - 6} more)`
    }
    lines.push(line)
  }
  return lines.join('\n')
}

// Reorder matched blocks by BM25 relevance to the query terms — MUST mirror
// afchat_lab's _rank_blocks exactly (SAME AGENT rule). The old order was
// match-count-per-FILE then line order within a file, so a chatty file's
// incidental hits outranked the dense answer block, and a scoped single-file
// search emitted blocks in line order (often past the result budget). BM25
// scores each BLOCK: it wins by holding more of the query's DISTINCT and RARER
// terms (idf), with only mild length normalization (b=0.25) so answer-rich
// tables aren't penalized for length. Determinism: tf is the non-overlapping
// substring count on the block's mark-stripped, lowercased CONTENT (never the
// "file:line:" prefixes); the score loop iterates `terms` in order so float
// accumulation matches Python; the score is rounded with floor(x*1e6+0.5)/1e6
// (identical in both languages, coarse enough to erase libm last-ULP diffs),
// then ties break by distinct-term coverage, then original position.
function rankBlocks(blocks, terms, k1 = 1.2, b = 0.25) {
  const n = blocks.length
  const lens = [], tfs = []
  for (const blk of blocks) {
    const r = stripMarks(blk.raw.toLowerCase())
    const t = r.trim()
    lens.push(Math.max(1, t ? t.split(/\s+/).length : 0))
    const tf = {}
    for (const term of terms) {
      const c = r.split(term).length - 1
      if (c) tf[term] = c
    }
    tfs.push(tf)
  }
  const avg = lens.reduce((a, x) => a + x, 0) / n
  const df = {}
  for (const term of terms) df[term] = tfs.reduce((a, tf) => a + (tf[term] ? 1 : 0), 0)
  const scores = []
  for (let i = 0; i < n; i++) {
    let s = 0
    for (const term of terms) {
      const c = tfs[i][term] || 0
      if (!c) continue
      const idf = Math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
      s += idf * (c * (k1 + 1)) / (c + k1 * (1 - b + b * lens[i] / avg))
    }
    scores.push(s)
  }
  const r6 = x => Math.floor(x * 1e6 + 0.5) / 1e6
  const idxs = blocks.map((_, i) => i)
  idxs.sort((a, bb) => {
    const d = r6(scores[bb]) - r6(scores[a])
    if (d) return d
    const cov = Object.keys(tfs[bb]).length - Object.keys(tfs[a]).length
    if (cov) return cov
    return a - bb
  })
  return idxs.map(i => blocks[i])
}

// ── Semantic retrieval (local embeddings) ─────────────────────────────────────
// Lexical substring search can't bridge a cross-language wording gap: the answer
// may be written in Latin ("...ACCUMULATOR...2800 PSI") while the question asks in
// Hebrew ("מצבר"), so grep returns the wrong-but-matching block and the fact is
// never seen. A local embedding model (bge-m3 via the bundled llama-server — open,
// on-device) maps meaning to vectors so the answer block ranks near the QUESTION
// regardless of language, with NO hand-built vocabulary. Complements grep: grep
// stays primary (exact for numbers/codes), embeddings rescue term-mismatch cases
// as a labelled supplement.
// The model id + knobs come from the agent package's `embed_model` block.
const EMBED_CFG = AGENT?.embed_model || {}
const EMBED_MODEL = EMBED_CFG.id || 'bge-m3'
const EMBED_MAX_CHARS = EMBED_CFG.max_input_chars || 1600  // cap per input: bge-m3 token limit; a huge table 400s
const SEM_TOPK = EMBED_CFG.top_k || 3
const SEM_MIN_COS = 0.45
// Ambient question for the CURRENT turn (set by streamChatResponse). The model
// calls search_content with a short pattern; the supplement ranks against this
// full question (short patterns embed too noisily to rank reliably).
let currentQuestion = ''
const qvCache = new Map()           // question -> embedding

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

// Segment a document into structural blocks: {line (1-based start), raw}. Same
// structure notion as blockIndices but applied EXHAUSTIVELY (non-overlapping),
// with the nearest preceding heading (<=60 lines) prepended as a breadcrumb.
// MUST mirror afchat_lab's _chunk_doc.
function chunkDoc(lines) {
  const blocks = []
  let i = 0, n = lines.length
  while (i < n) {
    if (!lines[i].trim()) { i++; continue }
    const s = i
    if (lines[i].trimStart().startsWith('|')) {
      while (i + 1 < n && lines[i + 1].trimStart().startsWith('|')) i++
    } else {
      while (i + 1 < n && lines[i + 1].trim()) i++
    }
    const e = i
    let head = null
    for (let j = s - 1; j >= Math.max(0, s - 60); j--) {
      if (HEADING_RE.test(lines[j].trimStart())) { head = lines[j]; break }
    }
    const raw = (head !== null ? [head] : []).concat(lines.slice(s, e + 1)).join('\n')
    blocks.push({ line: s + 1, raw })
    i = e + 1
  }
  return blocks
}

// ── Managed embedding index ───────────────────────────────────────────────────
// ONE vector set: raw block text → the agentic semantic supplement (mirrors the
// lab's _build_block_index). The classic-RAG mode and its enriched index were
// removed from the app (the lab keeps its own RAG benchmark).
// Lifecycle (fixes the old stale-until-restart + silent-blocking-rebuild behavior):
//   - a cheap FINGERPRINT (name/size/mtime of every doc) detects corpus changes;
//     the in-memory index invalidates the moment it mismatches.
//   - reads (the supplement) only LOAD a valid disk cache — they NEVER embed;
//     if the cache is stale the caller degrades and the UI shows "build needed".
//   - POST /embeddings/build runs the one embedding job, with progress, and is
//     the ONLY place vectors are computed.
function corpusFingerprint(baseDir) {
  const parts = walkDir(baseDir).sort().map(rel => {
    try { const st = fs.statSync(path.join(baseDir, rel)); return `${rel}\x01${st.size}\x01${st.mtimeMs}` }
    catch { return rel }
  })
  return crypto.createHash('sha1').update(parts.join('\x00'), 'utf-8').digest('hex')
}

async function collectBlocks(baseDir) {
  // Chunk the whole corpus (no embedding). Returns blocks + content signature.
  const rawBlocks = []
  for (const rel of walkDir(baseDir).sort()) {
    let lines
    try { lines = (await extractText(path.join(baseDir, rel))).split('\n') } catch { continue }
    for (const { line, raw } of chunkDoc(lines)) {
      const disp = raw.split('\n').map((t, off) => `${rel}:${line + off}: ${t}`).join('\n')
      rawBlocks.push({ file: rel, line, disp, raw })
    }
  }
  const sig = crypto.createHash('sha1')
    .update(EMBED_MODEL + '\x00' + rawBlocks.map(b => b.raw).join('\x00'), 'utf-8').digest('hex')
  return { rawBlocks, sig }
}

const cacheFileFor = (baseDir) => path.join(
  baseDir, '..', `.embed_cache_${path.basename(baseDir)}_${EMBED_MODEL.replace(/:/g, '_')}.json`)
// The removed RAG mode left behind its enriched-vector cache — drop it on sight
// so it doesn't linger on devices that built it.
const staleRagCacheFor = (baseDir) => path.join(
  baseDir, '..', `.embed_cache_rag_${path.basename(baseDir)}_${EMBED_MODEL.replace(/:/g, '_')}.json`)

// In-memory: { fingerprint, blocks (with .vec attached) } or null.
let memIndex = null
// Build-job state, surfaced via GET /embeddings/status.
const embedState = { status: 'unknown', done: 0, total: 0, error: null, builtAt: null }

function readVecCache(file, sig) {
  try {
    const c = JSON.parse(fs.readFileSync(file, 'utf-8'))
    if (c.sig === sig) return c.vecs
  } catch { /* absent/corrupt */ }
  return null
}

// Load-only: returns the up-to-date index or null (NEVER embeds). Marks status.
async function loadIndexes(baseDir) {
  const fp = corpusFingerprint(baseDir)
  if (memIndex && memIndex.fingerprint === fp) return memIndex.blocks
  const { rawBlocks, sig } = await collectBlocks(baseDir)
  const vecs = readVecCache(cacheFileFor(baseDir), sig)
  if (!vecs) {
    if (embedState.status !== 'building') embedState.status = 'stale'
    return null
  }
  rawBlocks.forEach((b, k) => { b.vec = vecs[k] })
  memIndex = { fingerprint: fp, blocks: rawBlocks }
  if (embedState.status !== 'building') { embedState.status = 'fresh'; embedState.total = rawBlocks.length }
  return rawBlocks
}

// The one place embeddings are computed. Single-flight; progress in embedState.
let buildInFlight = null
async function buildEmbeddings(baseDir) {
  if (buildInFlight) return buildInFlight
  buildInFlight = (async () => {
    embedState.status = 'building'; embedState.error = null; embedState.done = 0
    try {
      const fp = corpusFingerprint(baseDir)
      const { rawBlocks, sig } = await collectBlocks(baseDir)
      embedState.total = rawBlocks.length
      const embedWithProgress = async (texts) => {
        const out = []
        for (let k = 0; k < texts.length; k += 32) {
          out.push(...await embed(texts.slice(k, k + 32)))
          embedState.done = Math.min(embedState.total, embedState.done + Math.min(32, texts.length - k))
        }
        return out
      }
      let vecs = readVecCache(cacheFileFor(baseDir), sig)
      if (vecs) embedState.done += rawBlocks.length
      else {
        vecs = await embedWithProgress(rawBlocks.map(b => b.raw))
        fs.writeFileSync(cacheFileFor(baseDir), JSON.stringify({ sig, vecs }))
      }
      try { fs.rmSync(staleRagCacheFor(baseDir), { force: true }) } catch { /* best-effort */ }
      rawBlocks.forEach((b, k) => { b.vec = vecs[k] })
      memIndex = { fingerprint: fp, blocks: rawBlocks }
      embedState.status = 'fresh'; embedState.builtAt = new Date().toISOString()
      console.log(`[api] embeddings built: ${rawBlocks.length} blocks`)
    } catch (e) {
      embedState.status = 'error'; embedState.error = e.message
      console.error('[api] embeddings build failed:', e.message)
    } finally {
      buildInFlight = null
    }
  })()
  return buildInFlight
}

function cosine(a, b) {
  let dot = 0, na = 0, nb = 0
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i] }
  return (na && nb) ? dot / (Math.sqrt(na) * Math.sqrt(nb)) : 0
}

// Top semantic passages for the question, as a labelled supplement (or ''). Ranks
// the pre-embedded corpus blocks by cosine to the QUESTION, restricted to scopeRels
// when the search was path-scoped. MUST mirror afchat_lab's _semantic_supplement.
async function semanticSupplement(baseDir, question, scopeRels) {
  if (!question) return ''
  let index, qv
  try {
    index = await loadIndexes(baseDir)   // load-only: stale/absent → null, never embeds here
    if (!index) return ''                // degrade to lexical; UI surfaces "build embeddings"
    qv = qvCache.get(question)
    if (!qv) { qv = (await embed([question]))[0]; qvCache.set(question, qv) }
  } catch { return '' }  // embeddings unavailable → lexical only
  const r6 = x => Math.floor(x * 1e6 + 0.5) / 1e6
  const cand = index.filter(b => !scopeRels || scopeRels.has(b.file))
  const scored = cand.map((b, i) => ({ s: r6(cosine(qv, b.vec)), i, b }))
    .sort((x, y) => (y.s - x.s) || (x.i - y.i))
  const picks = scored.slice(0, SEM_TOPK).filter(x => x.s >= SEM_MIN_COS)
  if (!picks.length) return ''
  const body = picks.map(x => x.b.disp).join('\n\n')
  return '\n\n[Related passages by MEANING (semantic search on the question — the ' +
    'wording may differ from your search terms; verify the value before using):]\n\n' + body
}

async function grepCorpus({ pattern, path: scope, context }) {
  const smart = context == null
  let ctx = smart ? 0 : Math.max(0, Math.min(parseInt(context, 10) || 0, 60))
  // `pattern` may be a single term, a LIST of terms, or (fallback) a string "A OR B".
  // A line matches if it contains ANY term.
  const raw = Array.isArray(pattern) ? pattern : String(pattern ?? '').split(/\s+OR\s+/)
  const terms = raw.map(t => stripMarks(String(t).trim().toLowerCase())).filter(Boolean)
  if (!terms.length) return { error: "search_content needs a non-empty 'pattern'." }
  const LINE_CAP = 300, MAX_MATCHES = 40
  const BAD_PATH_HINT = "Omit 'path' to search ALL documents, or pass exact filename(s) shown by list_directory."

  let files
  if (!scope) {
    files = walkDir(DOCS_PATH)
  } else {
    files = []
    for (const s of (Array.isArray(scope) ? scope : [scope])) {
      if (!s) continue
      // A glob or unknown path must FAIL LOUDLY: a silent empty scan reads
      // exactly like "the fact is not in the documents" (mirrors _scan_roots).
      if (/[*?]/.test(String(s))) return { error: `path '${s}' is a glob, not a filename. ${BAD_PATH_HINT}` }
      let full
      try { full = safePath(s) } catch { return { error: `path not within the corpus: ${s}` } }
      if (!fs.existsSync(full)) return { error: `path '${s}' does not match any document. ${BAD_PATH_HINT}` }
      if (fs.statSync(full).isDirectory()) {
        files.push(...walkDir(full).map(f => path.relative(DOCS_PATH, path.join(full, f))))
      } else {
        files.push(path.relative(DOCS_PATH, full))
      }
    }
    files = [...new Set(files)]
  }

  // Breadth × depth budget (mirrors _grep_corpus): a WIDE search (>3 files) is a
  // locator — at most 3 blocks per file, files ordered by match count instead of
  // alphabetically, explicit context clamped. Deep reading requires a narrow path.
  const wide = files.length > 3
  // The "## " table-of-contents idiom is exempt from wide budgeting: heading
  // lines are one-liners, and a capped catalog defeats its whole purpose.
  const toc = terms.every(t => /^#+$/.test(t))
  const perFileCap = (wide && !toc) ? 3 : MAX_MATCHES
  // A wide result must FIT the tool-result cap as whole blocks: 12 blocks of the
  // best-matching files beat 40 blocks chopped mid-block at the char cap.
  const maxBlocks = (wide && !toc) ? 12 : MAX_MATCHES
  if (wide && !toc) ctx = Math.min(ctx, 10)

  const clip = s => { s = s.trim(); return s.length <= LINE_CAP ? s : s.slice(0, LINE_CAP) + '…' }
  const sep = (smart || ctx) ? '\n\n' : '\n'

  const scan = async (active) => {
    const perFile = []  // [matchCount, blocks[]] per file
    for (const file of files) {
      let content
      try { content = await extractText(path.join(DOCS_PATH, file)) } catch { continue }
      const lines = content.split('\n')
      const fblocks = []
      let extra = 0     // matching lines beyond this file's block budget
      let lastEnd = -1  // last line already emitted for this file (smart mode dedupe)
      for (let i = 0; i < lines.length; i++) {
        const low = stripMarks(lines[i].toLowerCase())
        if (!active.some(t => low.includes(t))) continue
        if (smart && i <= lastEnd) continue             // already inside the previous block
        if (fblocks.length >= perFileCap) { extra++; continue }
        let idx
        if (smart) {
          idx = blockIndices(lines, i)
          lastEnd = idx[idx.length - 1]
        } else {
          idx = rangeIdx(i, Math.min(lines.length - 1, i + ctx))
        }
        fblocks.push({
          disp: idx.map(j => `${file}:${j + 1}: ${clip(lines[j])}`).join('\n'),
          raw: idx.map(j => lines[j]).join('\n'),
        })
      }
      if (!fblocks.length) continue
      if (extra) fblocks[fblocks.length - 1].disp += `\n[+${extra} more matching lines in ${file} — search with path="${file}" to see them]`
      perFile.push([fblocks.length + extra, fblocks])
    }
    return perFile
  }

  let note = ''
  let active = terms
  let perFile = await scan(terms)
  if (!perFile.length && terms.some(t => t.includes(' '))) {
    // A multi-word phrase almost never matches as a literal substring (models
    // search whole sentences); relax to individual words rather than return a
    // false "not in the documents".
    const words = [...new Set(terms.flatMap(t => t.split(/\s+/)).filter(w => w.length >= 2))]
    if (words.length) {
      perFile = await scan(words)
      active = words
      note = '[no lines matched the exact phrase; showing lines matching its individual words instead]\n\n'
    }
  }
  if (!perFile.length) return { text: `No lines containing ${terms.map(t => `"${t}"`).join(' / ')} were found in the documents.` }
  // Order blocks by BM25 relevance to the query terms, but ONLY for a WIDE
  // (locator) search — there it replaces the crude match-count-per-file order
  // (a chatty file's incidental hits outranking the one dense answer block).
  // A SCOPED search means the model already narrowed to a file: its natural line
  // order preserves structural context (a table read top-to-bottom, thresholds
  // in sequence) that reranking would scramble — so scoped searches keep the old
  // order. The "## " table-of-contents idiom always keeps document order.
  let blocks
  if (wide && !toc && perFile.reduce((a, [, fb]) => a + fb.length, 0) > 1) {
    blocks = rankBlocks(perFile.flatMap(([, fb]) => fb), active)
  } else {
    perFile.sort((a, b) => b[0] - a[0])  // most-matching files first, never alphabetical
    blocks = perFile.flatMap(([, fb]) => fb)
  }
  // Emit whole blocks up to a LINE budget (fits the tool-result char cap), so a
  // too-broad search ends with an explicit "+N more" instead of a mid-block chop
  // that silently hides every later match.
  const out = []
  let used = 0
  for (const b of blocks) {
    const nLines = b.disp.split('\n').length
    if (out.length && (used + nLines > 110 || out.length >= maxBlocks)) break
    out.push(b.disp)
    used += nLines
  }
  let text = note + out.join(sep)
  if (out.length < blocks.length) {
    text += `\n\n[showing ${out.length} of ${blocks.length} matches; refine the pattern or narrow with 'path' to see the rest]`
  }
  return { text }
}

const TOOL_IMPLS = {
  list_directory: async ({ path: dir }) => {
    try {
      // Models pass ".", "./docs", or other guesses; a listing error makes them
      // conclude "there are no documents". Any path that doesn't resolve to a real
      // directory under the corpus falls back to the corpus root (mirrors the lab).
      let target = DOCS_PATH
      if (dir && dir !== '.' && dir !== './') {
        try {
          const p = safePath(dir)
          if (fs.existsSync(p) && fs.statSync(p).isDirectory()) target = p
        } catch { /* outside the corpus → corpus root */ }
      }
      // The corpus CATALOG (title + main headings per file) — mirrors the lab.
      return { text: await corpusCatalog(target) }
    } catch (err) { return { error: err.message } }
  },

  read_text_file: async ({ path: filepath, head, tail }) => {
    try {
      const fullPath = safePath(filepath)
      if (!fs.existsSync(fullPath)) return { error: `File not found: ${filepath}` }
      let content = await extractText(fullPath)
      const totalLength = content.length
      if (head) content = content.split('\n').slice(0, head).join('\n')
      else if (tail) content = content.split('\n').slice(-tail).join('\n')
      const cap = AGENT?.runtime?.max_tool_result_chars || 8000
      if (content.length > cap) {
        return {
          filepath,
          content: content.slice(0, cap) +
            `\n\n[TRUNCATED: showed the first ${cap} of ${totalLength} characters; the rest was NOT shown. Use search_content with a keyword to locate the passage.]`,
          truncated: true, totalLength,
        }
      }
      return { filepath, content, truncated: false, totalLength }
    } catch (err) { return { error: err.message } }
  },

  // Lexical grep, then append semantic passages for the ambient QUESTION — rescues
  // cross-language wording gaps grep can't bridge (mirrors the lab's _dispatch_tool).
  // Scoped to the same path if the search was path-scoped. Best-effort: any failure
  // leaves the lexical result untouched.
  search_content: async (args) => {
    const res = await grepCorpus(args)
    if (!currentQuestion) return res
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
      const sup = await semanticSupplement(DOCS_PATH, currentQuestion, scope)
      if (sup && res && typeof res === 'object') {
        if (typeof res.text === 'string') res.text += sup
        else if (typeof res.error === 'string') return { text: (res.error + sup) }
      }
    } catch { /* leave lexical result as-is */ }
    return res
  },
}

// Build the AI SDK tool set from the PACKAGE's contracts (description + JSON schema),
// binding each to its implementation by name. The descriptions/schemas come from the
// package — this file holds none of them.
// Hard cap on ANY tool result's text payload. read_text_file caps itself, but
// search_content (grepCorpus) could return up to ~40 matches × ~60 context lines
// and blow the entire context window in a single step (observed: one result
// pushed the prompt to ~32k tokens, truncating the model's answer to nothing).
// This is the single choke point so no tool can starve the model of room.
const RESULT_CAP = AGENT?.runtime?.max_tool_result_chars || 8000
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

// Extract keywords from a user message and search documents automatically
async function autoSearch(userMessage) {
  // Remove common stop words, keep meaningful terms
  const stopWords = new Set(['the', 'a', 'an', 'is', 'are', 'was', 'were', 'what', 'which', 'who', 'how', 'when', 'where', 'why', 'do', 'does', 'did', 'can', 'could', 'will', 'would', 'should', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'and', 'or', 'not', 'no', 'my', 'your', 'i', 'me', 'it', 'this', 'that', 'all', 'any', 'about', 'tell', 'give', 'show', 'find', 'get', 'please', 'allowed', 'there'])
  const words = userMessage.toLowerCase().replace(/[^\w\s]/g, '').split(/\s+/).filter(w => w.length > 2 && !stopWords.has(w))

  if (words.length === 0) return null

  const results = []
  const files = walkDir(DOCS_PATH)
  for (const file of files) {
    const fullPath = path.join(DOCS_PATH, file)
    const content = await extractText(fullPath)
    const lines = content.split('\n')
    for (const word of words) {
      lines.forEach((line, i) => {
        if (line.toLowerCase().includes(word)) {
          results.push({ file, line: i + 1, text: line.trim(), keyword: word })
        }
      })
    }
  }

  if (results.length === 0) return null

  // Deduplicate and limit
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
async function streamOneLlamaTurn({ messages, tools, temp, send, signal, modelOverride, knownTools }) {
  const transientRetries = AGENT?.runtime?.recovery?.transient_retries || 1
  for (let attempt = 0; ; attempt++) {
    const dec = new TextDecoder()
    let buf = '', content = '', emitted = false
    let gotDone = false, gotFinish = false, doneReason = null, thinkingChars = 0
    const tcMap = new Map()
    let promptTokens = 0, completionTokens = 0

    let failure = { err: null }, bodyStarted = false
    try {
      const sent = await postLlamaStream('/v1/chat/completions', {
        model: modelOverride || currentModel,
        messages,
        tools: tools?.length ? tools : undefined,
        stream: true,
        stream_options: { include_usage: true },
        temperature: temp,
        max_tokens: AGENT?.runtime?.num_predict || undefined,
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

    return { content, toolCalls, promptTokens, completionTokens, doneReason: doneReason || 'stop', thinkingChars }
  }
}

// A "not found in the documents" style answer — mirrors the lab's _is_refusal.
// Markers come from the shared recovery policy; English markers are lowercase,
// Hebrew is case-insensitive, so lowercasing the text is enough.
function isRefusal(text, markers) {
  const low = (text || '').toLowerCase()
  return markers.some(m => low.includes(m))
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
  // Ambient question for the semantic supplement in search_content: the latest user
  // turn (the model only passes short patterns; the question ranks embeddings well).
  currentQuestion = [...messages].reverse().find(m => m.role === 'user')?.content || ''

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
      for (const tc of turn.toolCalls) {
        send('tool_call', { toolCallId: tc.id, toolName: tc.name, args: tc.args })
        let result
        try { result = capToolResult(await TOOL_IMPLS[tc.name](tc.args)) }
        catch (e) { result = { error: e.message } }
        send('tool_result', { toolCallId: tc.id, result })
        const resText = typeof result === 'string' ? result : JSON.stringify(result)
        messages.push({ role: 'tool', tool_call_id: tc.id, content: resText })
        unfollowedPointer = recPointerMarks.some(m => resText.includes(m))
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

  // Out of steps: force one final answer with tools DISABLED.
  if (!answered) {
    messages.push({ role: 'user', content: recFinal })
    send('start_step', { messageId: `aristo-${rid}-step-final` })
    const turn = await streamOneLlamaTurn({ messages, tools: [], temp, send, signal })
    promptTokens += turn.promptTokens
    completionTokens += turn.completionTokens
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

  // Warm-up status — the UI polls this and blocks input with a loader until
  // llama-server finishes loading qwen3.8-27b and priming the prompt prefix.
  if (req.method === 'GET' && req.url === '/ready') {
    res.writeHead(200, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify({ ready: modelReady, model: currentModel, error: modelError }))
    return
  }

  // Lightweight live memory stats for the htop-style meter.
  if (req.method === 'GET' && req.url === '/memory') {
    const total = os.totalmem()
    const free = availableMemory()
    const loaded = modelReady
      ? ggufTotalSize(process.env.ARISTO_MODEL_PATH) + ggufTotalSize(process.env.ARISTO_EMBED_MODEL_PATH)
      : 0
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
        try {
          await streamChatResponse({ writer, systemPrompt, uiMessages: body.messages, signal: ac.signal, annotations: [{ prompt_version: promptVersion, model: currentModel }] })
        } catch (e) {
          if (ac.signal.aborted) return  // client stopped — end the stream quietly
          console.error('[api] chat stream error:', e?.message, '| cause:', e?.cause?.message || e?.cause || '(none)')
          throw e                        // real failure → onError emits it to the UI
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

      const ext = path.extname(filename).toLowerCase()
      let content = ''

      if (ext === '.pdf') {
        const buf = fs.readFileSync(fullPath)
        const parser = new PDFParse({ data: buf })
        const data = await parser.getText()
        content = data.text
      } else if (ext === '.docx') {
        const result = await mammoth.extractRawText({ path: fullPath })
        content = result.value
      } else {
        content = fs.readFileSync(fullPath, 'utf-8')
      }

      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ filename, content }))
    } catch (err) {
      res.writeHead(500, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: err.message }))
    }
    return
  }

  // List all documents
  // Embedding-index status: fresh | stale | building | error | unknown (+progress).
  // Cheap by design (fingerprint vs in-memory index; no vector loads) — the UI polls it.
  if (req.method === 'GET' && req.url === '/embeddings/status') {
    let status = embedState.status
    try {
      if (status !== 'building') {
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

// Warm-up: wait for llama-server to finish loading qwen3.8-27b (/health -> 200),
// then prime the system+tools prompt prefix so the user's FIRST question is fast.
async function warmUpModel() {
  const sleep = (ms) => new Promise(res => setTimeout(res, ms))
  try {
    if (!AGENT || !currentModel) {
      modelError = agentLoadError || 'Agent package not loaded.'
      console.warn('[api] warm-up skipped: no agent package')
      return
    }
    const t0 = Date.now()
    // 1) Wait (up to ~5 min) for llama-server's /health to return 200.
    //    llama-server returns 503 while loading weights into RAM/VRAM.
    let up = false
    for (let i = 0; i < 300 && !up; i++) {
      try {
        const h = await fetch(`${LLAMA_BASE}/health`)
        if (h.ok) { up = true; break }
      } catch { /* not listening yet */ }
      await sleep(1000)
    }
    if (!up) {
      modelError = memoryHint() || `llama-server did not become ready. Ensure ${AGENT.model?.file || 'qwen3.8 GGUF'} is in resources/models and check the llama log.`
      console.warn(`[api] warm-up: ${modelError}`)
      return
    }

    // 2) One warm-up generation through the SAME path as a real chat (system
    // prompt + tool schemas) so llama-server prefills and caches that fixed prefix.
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
