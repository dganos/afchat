const fs = require('fs')
const path = require('path')
const crypto = require('crypto')
const mammoth = require('mammoth')
const { PDFParse } = require('pdf-parse')

const HEADING_RE = /^#{1,6}\s/
const rangeIdx = (s, e) => Array.from({ length: e - s + 1 }, (_, k) => s + k)

// Strip bidi/zero-width marks (LRM/RLM, embeddings, isolates, ZWSP/ZWNJ/ZWJ, BOM)
// so a Hebrew<->Latin boundary can't silently break a literal substring match.
const stripMarks = s => String(s || '').replace(/[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]/g, '')

function walkDir(dir, base = '') {
  const entries = fs.readdirSync(dir, { withFileTypes: true })
  return entries.flatMap(e => {
    if (e.name.startsWith('.')) return []
    const rel = base ? `${base}/${e.name}` : e.name
    return e.isDirectory()
      ? walkDir(path.join(dir, e.name), rel)
      : [rel]
  })
}

function safePath(baseDir, filepath) {
  const resolvedBase = path.resolve(baseDir)
  const resolved = path.resolve(resolvedBase, filepath)
  if (resolved !== resolvedBase && !resolved.startsWith(resolvedBase + path.sep)) {
    throw new Error('Access denied: path outside documents directory')
  }
  return resolved
}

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
    throw new Error(`legacy .doc is not supported — save "${path.basename(fullPath)}" as .docx or PDF`)
  }
  return fs.readFileSync(fullPath, 'utf-8')
}

// ── In-memory document cache (invalidated by size + mtimeMs) ─────────────────

function createDocCache() {
  const cache = new Map() // fullPath -> { size, mtimeMs, text, lines, lowerLines, title, headings }

  async function getDoc(fullPath) {
    const st = fs.statSync(fullPath)
    const cached = cache.get(fullPath)
    if (cached && cached.size === st.size && cached.mtimeMs === st.mtimeMs) {
      return cached
    }
    const text = await extractText(fullPath)
    const lines = text.split('\n')
    const lowerLines = new Array(lines.length)
    let title = ''
    const headings = []
    for (let i = 0; i < lines.length; i++) {
      const raw = lines[i]
      lowerLines[i] = stripMarks(raw.toLowerCase())
      const ls = raw.trimStart()
      if (!title && ls.startsWith('# ')) {
        title = ls.slice(2).trim().split(/\s+/).join(' ')
      } else if (ls.startsWith('## ')) {
        headings.push(ls.slice(3).trim().split(/\s+/).join(' '))
      }
    }
    const entry = {
      size: st.size,
      mtimeMs: st.mtimeMs,
      text,
      lines,
      lowerLines,
      title,
      headings,
    }
    cache.set(fullPath, entry)
    return entry
  }

  function pruneDeleted(validFullPathsSet) {
    for (const key of cache.keys()) {
      if (!validFullPathsSet.has(key)) cache.delete(key)
    }
  }

  function clear() {
    cache.clear()
  }

  return { getDoc, pruneDeleted, clear, size: () => cache.size }
}

// ── Scalable corpus catalog (list_directory) ─────────────────────────────────

async function corpusCatalog(baseDir, opts = {}, docCache = null) {
  const cache = docCache || createDocCache()
  const filter = opts.filter ? stripMarks(String(opts.filter).trim().toLowerCase()) : ''
  const offset = Math.max(0, parseInt(opts.offset, 10) || 0)
  const limit = opts.limit != null ? Math.max(1, parseInt(opts.limit, 10) || 50) : null
  const maxChars = Math.max(1500, opts.maxChars || 7500)

  const allFiles = walkDir(baseDir).sort()
  const validSet = new Set(allFiles.map(rel => path.join(baseDir, rel)))
  cache.pruneDeleted(validSet)

  const entries = []
  for (const rel of allFiles) {
    const full = path.join(baseDir, rel)
    try {
      const doc = await cache.getDoc(full)
      if (filter) {
        const hay = stripMarks((rel + ' ' + doc.title + ' ' + doc.headings.join(' ')).toLowerCase())
        if (!hay.includes(filter)) continue
      }
      entries.push({ rel, title: doc.title, headings: doc.headings })
    } catch {
      if (!filter || rel.toLowerCase().includes(filter)) {
        entries.push({ rel, title: '', headings: [] })
      }
    }
  }

  if (!entries.length) {
    return filter
      ? `No documents matched filter "${opts.filter}" (total corpus files: ${allFiles.length}).`
      : 'No documents found in directory.'
  }

  const totalMatching = entries.length
  const sliced = entries.slice(offset, limit != null ? offset + limit : undefined)
  if (!sliced.length) {
    return `Offset ${offset} is beyond the ${totalMatching} matching documents.`
  }

  const formatFullLine = (e) => {
    let line = e.rel + (e.title ? ' — ' + e.title.slice(0, 80) : '')
    if (e.headings.length) {
      let shown = e.headings.slice(0, 6).join('; ')
      if (shown.length > 180) shown = shown.slice(0, 180) + '…'
      line += ': ' + shown
      if (e.headings.length > 6) line += ` (+${e.headings.length - 6} more)`
    }
    return line
  }

  const fullLines = sliced.map(formatFullLine)
  const fullText = fullLines.join('\n')
  const footerNote = (offset > 0 || (limit != null && offset + sliced.length < totalMatching))
    ? `\n\n[Showing docs ${offset + 1}–${offset + sliced.length} of ${totalMatching}; pass offset=${offset + sliced.length} to see more.]`
    : ''

  if (fullText.length + footerNote.length <= maxChars) {
    return fullText + footerNote
  }

  // Adaptive compact mode: keep every document visible in one call (filename — title).
  const header = `[Compact catalog: ${sliced.length} of ${totalMatching} documents (titles only to fit context). Pass filter="<keyword>" or offset/limit to view section headings.]\n`
  const budgetForLines = maxChars - header.length - 160
  const filenameLenSum = sliced.reduce((a, e) => a + e.rel.length + 4, 0)
  let titleCap = 72
  if (filenameLenSum + sliced.length * 40 > budgetForLines && sliced.length > 0) {
    titleCap = Math.max(20, Math.floor((budgetForLines - filenameLenSum) / sliced.length))
  }

  const compactLines = []
  let usedChars = header.length
  for (let i = 0; i < sliced.length; i++) {
    const e = sliced[i]
    const t = e.title ? (e.title.length > titleCap ? e.title.slice(0, titleCap - 1) + '…' : e.title) : ''
    const line = e.rel + (t ? ' — ' + t : '')
    if (compactLines.length && usedChars + line.length + 1 > maxChars - 140) break
    compactLines.push(line)
    usedChars += line.length + 1
  }

  let out = header + compactLines.join('\n')
  if (offset > 0 || compactLines.length < sliced.length || offset + compactLines.length < totalMatching) {
    const shownEnd = offset + compactLines.length
    out += `\n\n[Showing docs ${offset + 1}–${shownEnd} of ${totalMatching}; pass offset=${shownEnd} or filter="<keyword>" to inspect headings.]`
  }
  return out
}

// ── Line-range file reader (read_text_file) ──────────────────────────────────

async function readTextRange(baseDir, { path: filepath, head, tail, start_line, end_line }, maxChars = 8000, docCache = null) {
  const cache = docCache || createDocCache()
  const fullPath = safePath(baseDir, filepath)
  if (!fs.existsSync(fullPath)) return { error: `File not found: ${filepath}` }
  const doc = await cache.getDoc(fullPath)
  const lines = doc.lines
  const totalLines = lines.length
  const totalLength = doc.text.length

  const hasStart = start_line != null && !Number.isNaN(parseInt(start_line, 10))
  const hasEnd = end_line != null && !Number.isNaN(parseInt(end_line, 10))

  let s = 1
  let e = totalLines
  let isTailMode = false

  if (hasStart || hasEnd) {
    s = hasStart ? Math.max(1, parseInt(start_line, 10)) : 1
    if (s > totalLines) {
      return {
        filepath,
        content: `[Requested start_line=${s} exceeds total lines (${totalLines}) in ${filepath}.]`,
        truncated: false,
        totalLength,
        totalLines,
      }
    }
    e = hasEnd ? Math.min(totalLines, Math.max(s, parseInt(end_line, 10))) : Math.min(totalLines, s + 199)
  } else if (head != null && parseInt(head, 10) > 0) {
    e = Math.min(totalLines, parseInt(head, 10))
  } else if (tail != null && parseInt(tail, 10) > 0) {
    s = Math.max(1, totalLines - parseInt(tail, 10) + 1)
    isTailMode = true
  }

  const headerReserve = 120
  const footerReserve = 200
  const budget = Math.max(500, maxChars - headerReserve - footerReserve)

  const picked = []
  let charCount = 0
  let shownStart = s
  let shownEnd = s - 1
  let truncated = false

  if (isTailMode) {
    for (let ln = e; ln >= s; ln--) {
      const formatted = `${ln}: ${lines[ln - 1]}`
      if (picked.length && charCount + formatted.length + 1 > budget) {
        truncated = true
        break
      }
      picked.push(formatted)
      charCount += formatted.length + 1
      shownStart = ln
    }
    picked.reverse()
    shownEnd = e
  } else {
    for (let ln = s; ln <= e; ln++) {
      const formatted = `${ln}: ${lines[ln - 1]}`
      if (picked.length && charCount + formatted.length + 1 > budget) {
        truncated = true
        break
      }
      picked.push(formatted.length > budget ? formatted.slice(0, budget) + '…' : formatted)
      charCount += picked[picked.length - 1].length + 1
      shownEnd = ln
    }
  }

  // Also flag truncated if the caller read without range and stopped before EOF, or range cut short
  const moreBelow = shownEnd < totalLines
  const header = `[Lines ${shownStart}–${shownEnd} of ${totalLines} (${totalLength} chars) in ${filepath}]\n`
  let body = header + picked.join('\n')

  if (truncated || (!hasStart && !hasEnd && !head && !tail && moreBelow)) {
    const nextStart = isTailMode ? Math.max(1, shownStart - 120) : Math.min(totalLines, shownEnd + 1)
    const nextEnd = isTailMode ? Math.max(1, shownStart - 1) : Math.min(totalLines, nextStart + 119)
    body += `\n\n[TRUNCATED: showed lines ${shownStart}–${shownEnd} of ${totalLines} (${charCount} of ${totalLength} chars). ` +
      (isTailMode
        ? `Pass start_line=${nextStart}, end_line=${nextEnd} to read earlier lines, or use search_content.]`
        : `Pass start_line=${nextStart}, end_line=${nextEnd} to read further, or use search_content.]`)
    truncated = true
  }

  return {
    filepath,
    content: body,
    truncated,
    totalLength,
    totalLines,
    startLine: shownStart,
    endLine: shownEnd,
  }
}

// ── Structural block segmentation & BM25 ranking ─────────────────────────────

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

function rankBlocks(blocks, terms, { wide = true, k1 = 1.2, b = 0.25 } = {}) {
  const n = blocks.length
  if (n <= 1) return blocks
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
    const cov = Object.keys(tfs[i]).length
    if (terms.length > 1 && cov > 1) {
      // Multi-term distinct coverage bonus so matching multiple query terms
      // consistently outranks noisy repetition of a single common term.
      s *= (1 + 0.45 * (cov - 1))
    }
    if (wide && blocks[i].fileTitleLow) {
      let titleHits = 0
      for (const term of terms) {
        if (term.length >= 2 && blocks[i].fileTitleLow.includes(term)) titleHits++
      }
      if (titleHits > 0) s += 0.5 * titleHits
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

// ── Lexical search (grepCorpus) ──────────────────────────────────────────────

function cleanSearchTerm(t) {
  let s = stripMarks(String(t ?? '').trim())
  s = s.replace(/^["'״“”‘’]+|["'״“”‘’]+$/g, '').trim()
  return s.toLowerCase()
}

async function grepCorpus(baseDir, { pattern, path: scope, context } = {}, opts = {}, docCache = null) {
  const cache = docCache || createDocCache()
  const smart = context == null
  let ctx = smart ? 0 : Math.max(0, Math.min(parseInt(context, 10) || 0, 60))
  const raw = Array.isArray(pattern) ? pattern : String(pattern ?? '').split(/\s+OR\s+/)
  const terms = [...new Set(raw.map(cleanSearchTerm).filter(Boolean))]
  if (!terms.length) return { error: "search_content needs a non-empty 'pattern'." }

  const LINE_CAP = 300
  const MAX_MATCHES = 60
  const BAD_PATH_HINT = "Omit 'path' to search ALL documents, or pass exact filename(s) shown by list_directory."

  let files
  if (!scope) {
    files = walkDir(baseDir).sort()
  } else {
    files = []
    for (const s of (Array.isArray(scope) ? scope : [scope])) {
      if (!s) continue
      if (/[*?]/.test(String(s))) return { error: `path '${s}' is a glob, not a filename. ${BAD_PATH_HINT}` }
      let full
      try { full = safePath(baseDir, s) } catch { return { error: `path not within the corpus: ${s}` } }
      if (!fs.existsSync(full)) return { error: `path '${s}' does not match any document. ${BAD_PATH_HINT}` }
      if (fs.statSync(full).isDirectory()) {
        files.push(...walkDir(full).map(f => path.relative(baseDir, path.join(full, f))))
      } else {
        files.push(path.relative(baseDir, full))
      }
    }
    files = [...new Set(files)]
  }

  const wide = files.length > 3
  const toc = terms.every(t => /^#+$/.test(t))
  // Collect enough candidate blocks per file BEFORE BM25 ranking so hits in
  // later chapters/appendices aren't discarded in document order; wide emit
  // still enforces a per-file diversity cap of 3 after ranking.
  const collectPerFile = toc ? (wide ? 4 : 200) : (wide ? 25 : MAX_MATCHES)
  const emitPerFileCap = (wide && !toc) ? 3 : collectPerFile
  const maxBlocks = toc ? (wide ? 40 : 200) : (wide ? 12 : MAX_MATCHES)
  const lineBudget = toc && !wide ? 220 : 110
  const charBudget = Math.max(1500, opts.charBudget || 7800)
  if (wide && !toc) ctx = Math.min(ctx, 10)

  const clip = s => { s = s.trim(); return s.length <= LINE_CAP ? s : s.slice(0, LINE_CAP) + '…' }
  const sep = (smart || ctx) ? '\n\n' : '\n'

  const scan = async (active) => {
    const perFile = [] // { file, totalHits, blocks }
    for (const file of files) {
      let doc
      try { doc = await cache.getDoc(path.join(baseDir, file)) } catch { continue }
      const { lines, lowerLines, title } = doc
      const fileTitleLow = stripMarks((file + ' ' + title).toLowerCase())
      const fblocks = []
      let extra = 0
      let lastEnd = -1
      for (let i = 0; i < lowerLines.length; i++) {
        const low = lowerLines[i]
        if (!active.some(t => low.includes(t))) continue
        if (smart && i <= lastEnd) continue
        if (fblocks.length >= collectPerFile) { extra++; continue }
        let idx
        if (smart) {
          idx = blockIndices(lines, i)
          lastEnd = idx[idx.length - 1]
        } else {
          idx = rangeIdx(i, Math.min(lines.length - 1, i + ctx))
        }
        fblocks.push({
          file,
          fileTitleLow,
          disp: idx.map(j => `${file}:${j + 1}: ${clip(lines[j])}`).join('\n'),
          raw: idx.map(j => lines[j]).join('\n'),
        })
      }
      if (!fblocks.length) continue
      perFile.push({ file, totalHits: fblocks.length + extra, extra, blocks: fblocks })
    }
    return perFile
  }

  let note = ''
  let active = terms
  let perFile = await scan(terms)
  if (!perFile.length && terms.some(t => t.includes(' '))) {
    const words = [...new Set(
      terms.flatMap(t => t.split(/\s+/))
        .map(w => w.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, ''))
        .filter(w => w.length >= 2)
    )]
    if (words.length) {
      perFile = await scan(words)
      active = words
      note = '[no lines matched the exact phrase; showing lines matching its individual words instead]\n\n'
    }
  }
  if (!perFile.length) return { text: `No lines containing ${terms.map(t => `"${t}"`).join(' / ')} were found in the documents.` }

  const totalCollected = perFile.reduce((a, f) => a + f.blocks.length, 0)
  const fileExtraMap = new Map(perFile.map(f => [f.file, f.extra]))

  let orderedBlocks
  if (!toc && totalCollected > 1 && (wide || active.length > 1 || smart)) {
    const ranked = rankBlocks(perFile.flatMap(f => f.blocks), active, { wide })
    if (wide) {
      // Apply per-file diversity cap AFTER ranking so the best blocks per file win.
      const kept = []
      const perFileUsed = new Map()
      const perFileDropped = new Map()
      for (const b of ranked) {
        const cnt = perFileUsed.get(b.file) || 0
        if (cnt >= emitPerFileCap) {
          perFileDropped.set(b.file, (perFileDropped.get(b.file) || 0) + 1)
          continue
        }
        perFileUsed.set(b.file, cnt + 1)
        kept.push(b)
      }
      // Track last kept index per file so any extra hint goes on that file's final shown block.
      const lastIdxByFile = new Map()
      kept.forEach((b, idx) => lastIdxByFile.set(b.file, idx))
      for (const [f, idx] of lastIdxByFile.entries()) {
        const more = (fileExtraMap.get(f) || 0) + (perFileDropped.get(f) || 0)
        if (more > 0) {
          kept[idx] = {
            ...kept[idx],
            disp: kept[idx].disp + `\n[+${more} more matching lines in ${f} — search with path="${f}" to see them]`,
          }
        }
      }
      orderedBlocks = kept
    } else {
      orderedBlocks = ranked
      const last = orderedBlocks[orderedBlocks.length - 1]
      const more = fileExtraMap.get(last.file) || 0
      if (more > 0) {
        orderedBlocks[orderedBlocks.length - 1] = {
          ...last,
          disp: last.disp + `\n[+${more} more matching lines in ${last.file} — refine pattern to see them]`,
        }
      }
    }
  } else {
    perFile.sort((a, b) => b.totalHits - a.totalHits)
    orderedBlocks = perFile.flatMap(f => {
      if (f.extra > 0) {
        const copy = f.blocks.slice()
        const last = copy[copy.length - 1]
        copy[copy.length - 1] = {
          ...last,
          disp: last.disp + `\n[+${f.extra} more matching lines in ${f.file} — search with path="${f.file}" to see them]`,
        }
        return copy
      }
      return f.blocks
    })
  }

  const out = []
  let usedLines = 0
  let usedChars = note.length
  for (const b of orderedBlocks) {
    const nLines = b.disp.split('\n').length
    const addChars = (out.length ? sep.length : 0) + b.disp.length
    if (out.length && (usedLines + nLines > lineBudget || out.length >= maxBlocks || usedChars + addChars > charBudget)) {
      break
    }
    out.push(b.disp)
    usedLines += nLines
    usedChars += addChars
  }
  let text = note + out.join(sep)
  if (out.length < orderedBlocks.length) {
    text += `\n\n[showing ${out.length} of ${orderedBlocks.length} matches; refine the pattern or narrow with 'path' to see the rest]`
  }
  return { text }
}

// ── Managed Binary Float32Array Embedding Index ──────────────────────────────

function isEmbeddingsDisabled() {
  return /^(1|true|yes)$/i.test(String(process.env.ARISTO_DISABLE_EMBEDDINGS || '').trim())
}

function corpusFingerprint(baseDir) {
  const parts = walkDir(baseDir).sort().map(rel => {
    try { const st = fs.statSync(path.join(baseDir, rel)); return `${rel}\x01${st.size}\x01${st.mtimeMs}` }
    catch { return rel }
  })
  return crypto.createHash('sha1').update(parts.join('\x00'), 'utf-8').digest('hex')
}

async function collectBlocks(baseDir, embedModel, docCache = null) {
  const cache = docCache || createDocCache()
  const rawBlocks = []
  const sigHash = crypto.createHash('sha1')
  sigHash.update(embedModel + '\x00', 'utf-8')
  for (const rel of walkDir(baseDir).sort()) {
    let doc
    try { doc = await cache.getDoc(path.join(baseDir, rel)) } catch { continue }
    for (const { line, raw } of chunkDoc(doc.lines)) {
      rawBlocks.push({ file: rel, line, raw })
      sigHash.update(raw, 'utf-8')
      sigHash.update('\x00', 'utf-8')
    }
  }
  return { rawBlocks, sig: sigHash.digest('hex') }
}

function cachePathsFor(baseDir, embedModel) {
  const tag = `.embed_cache_${path.basename(baseDir)}_${embedModel.replace(/:/g, '_')}`
  const parent = path.join(baseDir, '..')
  return {
    metaFile: path.join(parent, `${tag}.meta.json`),
    binFile: path.join(parent, `${tag}.bin`),
    legacyJsonFile: path.join(parent, `${tag}.json`),
    staleRagFile: path.join(parent, `.embed_cache_rag_${path.basename(baseDir)}_${embedModel.replace(/:/g, '_')}.json`),
  }
}

function normalizeIntoFloat32(vecs, count, dim) {
  const flat = new Float32Array(count * dim)
  for (let i = 0; i < count; i++) {
    const v = vecs[i]
    let normSq = 0
    const base = i * dim
    for (let d = 0; d < dim; d++) {
      const val = v[d] || 0
      normSq += val * val
    }
    const inv = normSq > 0 ? 1 / Math.sqrt(normSq) : 0
    for (let d = 0; d < dim; d++) {
      flat[base + d] = (v[d] || 0) * inv
    }
  }
  return flat
}

function normalizeVector(v) {
  const out = new Float32Array(v.length)
  let normSq = 0
  for (let d = 0; d < v.length; d++) {
    const val = v[d] || 0
    normSq += val * val
  }
  const inv = normSq > 0 ? 1 / Math.sqrt(normSq) : 0
  for (let d = 0; d < v.length; d++) out[d] = (v[d] || 0) * inv
  return out
}

function writeBinaryVecCacheAtomic(metaFile, binFile, { model, sig, dim, count, flat }) {
  const tmpSuffix = `.tmp.${process.pid}.${Date.now()}`
  const tmpBin = binFile + tmpSuffix
  const tmpMeta = metaFile + tmpSuffix
  try {
    const buf = Buffer.from(flat.buffer, flat.byteOffset, flat.byteLength)
    fs.writeFileSync(tmpBin, buf)
    fs.writeFileSync(tmpMeta, JSON.stringify({ version: 1, model, sig, dim, count }), 'utf-8')
    fs.renameSync(tmpBin, binFile)
    fs.renameSync(tmpMeta, metaFile)
  } catch (err) {
    try { fs.rmSync(tmpBin, { force: true }) } catch {}
    try { fs.rmSync(tmpMeta, { force: true }) } catch {}
    throw err
  }
}

function readBinaryVecCache(metaFile, binFile, { model, sig, expectedCount }) {
  try {
    if (!fs.existsSync(metaFile) || !fs.existsSync(binFile)) return null
    const meta = JSON.parse(fs.readFileSync(metaFile, 'utf-8'))
    if (
      !meta ||
      meta.version !== 1 ||
      meta.model !== model ||
      meta.sig !== sig ||
      !Number.isInteger(meta.dim) || meta.dim <= 0 ||
      !Number.isInteger(meta.count) || meta.count !== expectedCount
    ) {
      return null
    }
    const expectedBytes = meta.count * meta.dim * 4
    const st = fs.statSync(binFile)
    if (st.size !== expectedBytes) return null
    const buf = fs.readFileSync(binFile)
    if (buf.byteLength !== expectedBytes) return null
    let vecs
    if (buf.byteOffset % 4 === 0) {
      vecs = new Float32Array(buf.buffer, buf.byteOffset, meta.count * meta.dim)
    } else {
      const aligned = new Uint8Array(expectedBytes)
      aligned.set(buf)
      vecs = new Float32Array(aligned.buffer)
    }
    return { dim: meta.dim, count: meta.count, vecs }
  } catch {
    return null
  }
}

function dotTopK(vecs, dim, blocks, qvNorm, scopeRels, topK, minCos) {
  const best = [] // sorted descending by s (size <= topK)
  const n = blocks.length
  for (let i = 0; i < n; i++) {
    const blk = blocks[i]
    if (scopeRels && !scopeRels.has(blk.file)) continue
    const base = i * dim
    let dot = 0
    for (let d = 0; d < dim; d++) dot += qvNorm[d] * vecs[base + d]
    const s = Math.floor(dot * 1e6 + 0.5) / 1e6
    if (s < minCos) continue
    if (best.length === topK && s <= best[best.length - 1].s) continue
    best.push({ s, i, blk })
    best.sort((x, y) => (y.s - x.s) || (x.i - y.i))
    if (best.length > topK) best.pop()
  }
  return best
}

function formatBlockDisp(blk) {
  return blk.raw.split('\n').map((t, off) => `${blk.file}:${blk.line + off}: ${t}`).join('\n')
}

module.exports = {
  stripMarks,
  walkDir,
  safePath,
  extractText,
  createDocCache,
  corpusCatalog,
  readTextRange,
  blockIndices,
  chunkDoc,
  rankBlocks,
  cleanSearchTerm,
  grepCorpus,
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
}
