// Auto-discovery and transparent streaming reassembly for Aristo models.
//
// Lets resources/models/ hold BOTH:
//   - Split/chunked ("halbana") folders: batch_01/, batch_02/, ... with *.partNN slices
//     (<= 10 GB/folder, <= 2 GB/file) and optional manifest.json SHA-256 checksums.
//   - Already-assembled single files (*.q4w, *.q4t, *.q4df, *.gguf, tokenizer files, q4gpu.dll).
//
// Original split folders are NEVER modified or deleted. Reassembled copies are
// written atomically into a dedicated cache directory (.data/assembled-models/<id>/)
// and reused instantaneously on subsequent launches via .ready.json signatures.

const crypto = require('crypto')
const fs = require('fs')
const path = require('path')

const IGNORE_DIRS = new Set(['.assembled', 'assembled-models', '_staging', 'node_modules', '.git', '__pycache__'])
const TOKENIZER_NAMES = new Set(['tiktoken.model', 'tokenizer_config.json', 'encoding_qwen4.py'])
const PART_RE = /^(.+)\.part(\d+)$/i
const BATCH_RE = /^batch_\d+$/i
const FLAT_HALBANA_RE = /^(qwen4|qwen3\.8|gemma4)__(batch_\d+)__(.+)$/i
const NATIVE_SHARD_RE = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i
const STREAM_CHUNK_BYTES = 8 * 1024 * 1024 // 8 MiB

function safeStat(p) {
  try { return fs.statSync(p) } catch { return null }
}

function isBatchDirName(name) {
  return BATCH_RE.test(name)
}

function sanitizeId(raw) {
  return String(raw || 'model')
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, '-')
    .replace(/^-+|-+$/g, '') || 'model'
}

// Logical grouping root: files inside batch_01/, batch_02/, ... (or a trailing dll/ or qwen4/ subfolder
// within a manifest bundle) group under the parent bundle directory so all chunks merge cleanly.
function logicalGroupRoot(filePath, modelsDir) {
  let dir = path.dirname(filePath)
  const rel = path.relative(modelsDir, dir)
  if (!rel || rel.startsWith('..')) return path.resolve(modelsDir)
  const parts = rel.split(path.sep).filter(Boolean)
  while (parts.length > 0 && isBatchDirName(parts[parts.length - 1])) {
    parts.pop()
  }
  return path.resolve(modelsDir, ...parts)
}

function walkFiles(rootDir) {
  const out = []
  if (!rootDir || !fs.existsSync(rootDir)) return out
  const stack = [path.resolve(rootDir)]
  while (stack.length) {
    const dir = stack.pop()
    let entries
    try { entries = fs.readdirSync(dir, { withFileTypes: true }) } catch { continue }
    for (const e of entries) {
      if (e.name.startsWith('.')) continue
      if (e.isDirectory()) {
        if (IGNORE_DIRS.has(e.name)) continue
        stack.push(path.join(dir, e.name))
      } else if (e.isFile()) {
        const lc = e.name.toLowerCase()
        if (lc.endsWith('.downloading') || lc.endsWith('.tmp') || lc.endsWith('.bak')) continue
        out.push(path.join(dir, e.name))
      }
    }
  }
  out.sort()
  return out
}

function computeFileSignature(source) {
  if (source.kind === 'single') {
    const st = safeStat(source.path)
    return st ? `single:${path.basename(source.path)}:${st.size}:${Math.trunc(st.mtimeMs)}` : ''
  }
  const segs = source.parts.map((p) => {
    const st = safeStat(p.path)
    return `${path.basename(p.path)}:${st ? st.size : -1}:${st ? Math.trunc(st.mtimeMs) : -1}`
  })
  return `split:${segs.join('|')}`
}

function isSourceReadyInDir(targetDir, filename, source) {
  const readyPath = path.join(targetDir, '.ready.json')
  const outPath = path.join(targetDir, filename)
  const st = safeStat(outPath)
  if (!st) return false
  try {
    const ready = JSON.parse(fs.readFileSync(readyPath, 'utf-8'))
    const rec = ready?.files?.[filename]
    if (!rec) return false
    const sig = computeFileSignature(source)
    return rec.signature === sig && rec.size === st.size
  } catch {
    return false
  }
}

function loadManifests(files, modelsDir) {
  // groupRoot -> Map<filenameLower, { sha256, size, subdir, kind, parts }>
  const byRoot = new Map()
  for (const fp of files) {
    if (path.basename(fp).toLowerCase() !== 'manifest.json') continue
    const root = logicalGroupRoot(fp, modelsDir)
    let data
    try { data = JSON.parse(fs.readFileSync(fp, 'utf-8')) } catch { continue }
    if (!Array.isArray(data?.models)) continue
    let map = byRoot.get(root)
    if (!map) { map = new Map(); byRoot.set(root, map) }
    for (const m of data.models) {
      if (!m?.filename) continue
      map.set(m.filename.toLowerCase(), {
        filename: m.filename,
        sha256: m.sha256 ? String(m.sha256).toLowerCase() : null,
        size: Number(m.size) || 0,
        subdir: m.subdir || '',
        kind: m.kind || '',
        parts: Array.isArray(m.parts) ? m.parts : null,
      })
    }
  }
  return byRoot
}

function buildFileSources(files, modelsDir, manifestsByRoot) {
  // Collect standalone files and .partNN groups scoped by logicalGroupRoot
  const singleSources = [] // { root, filename, path, size, sha256, kind: 'single', isSplit: false }
  const partGroups = new Map() // `${root}\0${baseFilenameLower}` -> { root, filename, parts: [{idx, path, size}] }

  for (const fp of files) {
    const base = path.basename(fp)
    const root = logicalGroupRoot(fp, modelsDir)
    const st = safeStat(fp)
    if (!st) continue

    const pm = base.match(PART_RE)
    if (pm) {
      const targetName = pm[1]
      const idx = parseInt(pm[2], 10)
      const key = `${root}\0${targetName.toLowerCase()}`
      let grp = partGroups.get(key)
      if (!grp) { grp = { root, filename: targetName, parts: [] }; partGroups.set(key, grp) }
      grp.parts.push({ idx, path: fp, size: st.size })
      continue
    }

    const lc = base.toLowerCase()
    const isRelevant = lc.endsWith('.q4w') || lc.endsWith('.q4t') || lc.endsWith('.q4df')
      || lc.endsWith('.gguf') || TOKENIZER_NAMES.has(lc)
      || lc === 'q4gpu.dll' || lc === 'libq4gpu.so'
    if (!isRelevant) continue

    const mInfo = manifestsByRoot.get(root)?.get(lc)
    singleSources.push({
      root,
      filename: base,
      path: fp,
      size: st.size,
      sha256: mInfo?.sha256 || null,
      kind: 'single',
      isSplit: false,
      inBatchDir: path.dirname(fp) !== root,
    })
  }

  const completePartSources = []
  for (const grp of partGroups.values()) {
    grp.parts.sort((a, b) => a.idx - b.idx)
    // Verify contiguous indices 0..N-1 (and match manifest part count if known)
    let contiguous = grp.parts.length > 0 && grp.parts[0].idx === 0
    for (let i = 0; i < grp.parts.length && contiguous; i++) {
      if (grp.parts[i].idx !== i) contiguous = false
    }
    if (!contiguous) continue

    const mInfo = manifestsByRoot.get(grp.root)?.get(grp.filename.toLowerCase())
    if (mInfo?.parts && mInfo.parts.length !== grp.parts.length) continue

    const totalSize = grp.parts.reduce((s, p) => s + p.size, 0)
    completePartSources.push({
      root: grp.root,
      filename: grp.filename,
      parts: grp.parts,
      size: totalSize,
      sha256: mInfo?.sha256 || null,
      kind: 'split',
      isSplit: true,
      inBatchDir: true,
    })
  }

  return [...singleSources, ...completePartSources]
}

function classifyGgufName(filename) {
  const stem = filename.replace(/-\d{5}-of-\d{5}\.gguf$/i, '').replace(/\.gguf$/i, '')
  const lc = stem.toLowerCase()
  if (lc.includes('qwen3.8') || lc.includes('qwen38')) {
    const quantMatch = stem.match(/((?:UD-)?(?:IQ\d_[A-Z0-9]+|Q\d_[A-Z0-9_]+|F16|BF16))/i)
    const quant = quantMatch ? quantMatch[1].toUpperCase() : ''
    const supportsMtp = /(?:ud-|[-_]mtp)/i.test(stem)
    return {
      family: 'qwen3.8',
      baseId: 'qwen3.8-27b',
      quant,
      label: quant ? `Qwen3.8-27B (${quant})` : 'Qwen3.8-27B',
      supportsMtp,
      priority: supportsMtp ? 20 : 25,
    }
  }
  if (lc.includes('gemma-4') || lc.includes('gemma4')) {
    return {
      family: 'gemma4',
      baseId: 'gemma-4-e4b',
      quant: '',
      label: 'Gemma 4 E4B',
      supportsMtp: false,
      priority: 40,
    }
  }
  return {
    family: 'other',
    baseId: sanitizeId(stem),
    quant: '',
    label: stem,
    supportsMtp: /[-_]mtp/i.test(stem),
    priority: 50,
  }
}

function findExternalLibrary({ resolvedEngineDir, bundledLibSource, env = process.env, platform = process.platform }) {
  if (env.ARISTO_QWEN4_LIB && fs.existsSync(env.ARISTO_QWEN4_LIB)) {
    return env.ARISTO_QWEN4_LIB
  }
  const candidates = platform === 'win32'
    ? [
        path.join(resolvedEngineDir, 'board', 'build-win', 'q4gpu.dll'),
        path.join(resolvedEngineDir, 'q4gpu.dll'),
      ]
    : [
        path.join(resolvedEngineDir, 'board', 'build-device', 'libq4gpu.so'),
        path.join(resolvedEngineDir, 'libq4gpu.so'),
      ]
  const found = candidates.find((p) => fs.existsSync(p))
  if (found) return found
  if (bundledLibSource) return bundledLibSource.kind === 'single' ? bundledLibSource.path : '(bundled-split)'
  return null
}

function resolvePythonRuntime(engineOrOpts, envArg, platformArg) {
  let opts
  if (engineOrOpts && typeof engineOrOpts === 'object') {
    opts = engineOrOpts
  } else {
    opts = { engineDir: engineOrOpts, env: envArg, platform: platformArg }
  }
  const env = opts.env || process.env
  const platform = opts.platform || process.platform
  const resolvedEngineDir = opts.engineDir
    || env.ARISTO_QWEN4_ENGINE_DIR
    || path.join(__dirname, '..', 'engines', 'qwen4-lite')
  const repoRoot = opts.repoRoot || path.join(__dirname, '..')
  const resourcesPath = opts.resourcesPath !== undefined
    ? opts.resourcesPath
    : (typeof process.resourcesPath === 'string' ? process.resourcesPath : null)

  // 1. Explicit env override always wins
  const envOverride = typeof env.ARISTO_QWEN4_PYTHON === 'string' ? env.ARISTO_QWEN4_PYTHON.trim() : ''
  if (envOverride) {
    return { pythonBin: envOverride, isBundled: false, source: 'env' }
  }

  // 2. Bundled self-contained Python runtime:
  //    a) explicit pythonDir / ARISTO_PYTHON_DIR
  //    b) packaged Electron <resourcesPath>/python
  //    c) dev workspace <repoRoot>/resources/python
  const bundledDirs = []
  if (opts.pythonDir) bundledDirs.push(opts.pythonDir)
  if (env.ARISTO_PYTHON_DIR) bundledDirs.push(env.ARISTO_PYTHON_DIR)
  if (resourcesPath) bundledDirs.push(path.join(resourcesPath, 'python'))
  bundledDirs.push(path.join(repoRoot, 'resources', 'python'))

  const seen = new Set()
  for (const dir of bundledDirs) {
    if (!dir) continue
    const norm = path.resolve(dir)
    if (seen.has(norm)) continue
    seen.add(norm)
    const candidates = platform === 'win32'
      ? [path.join(norm, 'python.exe')]
      : [path.join(norm, 'bin', 'python3'), path.join(norm, 'bin', 'python')]
    for (const cand of candidates) {
      if (fs.existsSync(cand)) {
        return { pythonBin: cand, isBundled: true, source: 'bundled' }
      }
    }
  }

  // 3. Engine-local .venv (dev convenience)
  const venvPy = platform === 'win32'
    ? path.join(resolvedEngineDir, '.venv', 'Scripts', 'python.exe')
    : path.join(resolvedEngineDir, '.venv', 'bin', 'python')
  if (fs.existsSync(venvPy)) {
    return { pythonBin: venvPy, isBundled: false, source: 'venv' }
  }

  // 4. System PATH fallback
  return {
    pythonBin: platform === 'win32' ? 'python' : 'python3',
    isBundled: false,
    source: 'system',
  }
}

function resolvePythonBin(resolvedEngineDir, env = process.env, platform = process.platform) {
  return resolvePythonRuntime({ engineDir: resolvedEngineDir, env, platform }).pythonBin
}

function organizeFlatHalbanaFiles(modelsDir) {
  const result = { moved: 0, skipped: 0 }
  if (!modelsDir || !fs.existsSync(modelsDir)) return result
  let entries
  try { entries = fs.readdirSync(modelsDir, { withFileTypes: true }) } catch { return result }
  for (const e of entries) {
    if (!e.isFile()) continue
    const m = e.name.match(FLAT_HALBANA_RE)
    if (!m) continue
    const modelName = m[1].toLowerCase()
    const batchName = m[2].toLowerCase()
    const filename = m[3]
    if (!filename || filename.includes('/') || filename.includes('\\') || filename === '.' || filename === '..') {
      continue
    }
    const srcPath = path.join(modelsDir, e.name)
    const dstDir = path.join(modelsDir, modelName, batchName)
    const dstPath = path.join(dstDir, filename)
    try {
      const srcStat = safeStat(srcPath)
      if (!srcStat) continue
      const dstStat = safeStat(dstPath)
      if (dstStat && dstStat.size === srcStat.size) {
        result.skipped++
        continue
      }
      fs.mkdirSync(dstDir, { recursive: true })
      try {
        fs.renameSync(srcPath, dstPath)
      } catch (err) {
        if (err && err.code === 'EXDEV') {
          fs.copyFileSync(srcPath, dstPath)
          fs.unlinkSync(srcPath)
        } else {
          throw err
        }
      }
      result.moved++
    } catch {
      // Non-fatal (e.g. read-only modelsDir); leave file in place and continue scanning.
    }
  }
  return result
}

function scanModelsCatalog({
  modelsDir,
  engineDir = null,
  pythonDir = null,
  resourcesPath = undefined,
  llamaBin = null,
  assembleDir = null,
  env = process.env,
  platform = process.platform,
}) {
  const resolvedEngineDir = engineDir
    || env.ARISTO_QWEN4_ENGINE_DIR
    || path.join(__dirname, '..', 'engines', 'qwen4-lite')
  const libFileName = platform === 'win32' ? 'q4gpu.dll' : 'libq4gpu.so'
  const pyRuntime = resolvePythonRuntime({
    engineDir: resolvedEngineDir,
    pythonDir,
    resourcesPath,
    env,
    platform,
  })
  const pythonBin = pyRuntime.pythonBin
  const pythonIsBundled = pyRuntime.isBundled
  const hasLlamaBin = !!(llamaBin && fs.existsSync(llamaBin))

  if (!modelsDir || !fs.existsSync(modelsDir)) {
    return { models: [], embed: null }
  }

  organizeFlatHalbanaFiles(modelsDir)

  const allFiles = walkFiles(modelsDir)
  const manifestsByRoot = loadManifests(allFiles, modelsDir)
  const allSources = buildFileSources(allFiles, modelsDir, manifestsByRoot)

  // Group sources by logical root
  const byRoot = new Map()
  for (const s of allSources) {
    let list = byRoot.get(s.root)
    if (!list) { list = []; byRoot.set(s.root, list) }
    list.push(s)
  }

  // Locate any bundled platform DLL/.so anywhere under modelsDir
  const globalBundledLib = allSources.find((s) => s.filename.toLowerCase() === libFileName.toLowerCase()) || null

  const models = []
  let embed = null

  // 1. Discover Qwen4-Lite sets (any logical root with both .q4w and .q4t)
  const q4Roots = []
  for (const [root, list] of byRoot.entries()) {
    const weights = list.find((s) => s.filename.toLowerCase().endsWith('.q4w'))
    const tables = list.find((s) => s.filename.toLowerCase().endsWith('.q4t'))
    if (weights && tables) {
      q4Roots.push({ root, list, weights, tables })
    }
  }

  for (const q4 of q4Roots) {
    const dflash2 = q4.list.find((s) => s.filename.toLowerCase().endsWith('.q4df')) || null
    const tokenizers = q4.list.filter((s) => TOKENIZER_NAMES.has(s.filename.toLowerCase()))
    const localLib = q4.list.find((s) => s.filename.toLowerCase() === libFileName.toLowerCase()) || globalBundledLib
    const libraryPath = findExternalLibrary({ resolvedEngineDir, bundledLibSource: localLib, env, platform })

    const relTag = path.relative(modelsDir, q4.root)
    const id = q4Roots.length === 1
      ? 'qwen4-35b-a3b'
      : sanitizeId(relTag ? `qwen4-${relTag}` : 'qwen4-35b-a3b')
    const label = q4Roots.length === 1
      ? 'Qwen4-35B-A3B'
      : `Qwen4-35B-A3B (${relTag || 'root'})`

    const requiredSources = [q4.weights, q4.tables, ...(dflash2 ? [dflash2] : []), ...tokenizers]
    const needsAssembly = requiredSources.some((s) => s.isSplit || s.inBatchDir)
      || !!(localLib && (localLib.isSplit || localLib.inBatchDir) && !findExternalLibrary({ resolvedEngineDir, bundledLibSource: null, env, platform }))
    const totalBytes = requiredSources.reduce((sum, s) => sum + s.size, 0)
    const partCount = requiredSources.reduce((sum, s) => sum + (s.isSplit ? s.parts.length : 1), 0)

    let assembled = !needsAssembly
    if (needsAssembly && assembleDir) {
      const targetDir = path.join(assembleDir, id)
      assembled = requiredSources.every((s) => isSourceReadyInDir(targetDir, s.filename, s))
    }

    models.push({
      id,
      label,
      engine: 'qwen4-lite',
      priority: 10,
      sourceMode: needsAssembly ? 'split' : 'assembled',
      assembled,
      available: !!libraryPath,
      reason: libraryPath ? null : `חסר ${libFileName} — בנה עם build-win.ps1 או צרף לתיקיית המודל`,
      totalBytes,
      partCount,
      supportsMtp: false,
      hasDflash2: !!dflash2,
      engineDir: resolvedEngineDir,
      pythonBin,
      pythonIsBundled,
      libraryPath,
      bundledLibSource: localLib && localLib !== null ? localLib : null,
      modelDir: q4.root,
      sources: {
        weights: q4.weights,
        tables: q4.tables,
        dflash2,
        tokenizers,
      },
    })
  }

  // 2. Discover GGUF chat models & bge-m3 embedding model
  const ggufCandidates = []
  for (const s of allSources) {
    const lc = s.filename.toLowerCase()
    if (!lc.endsWith('.gguf')) continue
    if (lc.includes('mmproj')) continue
    const shard = lc.match(NATIVE_SHARD_RE)
    if (shard && shard[2] !== '00001') continue
    if (lc.includes('bge-m3')) {
      if (!embed || (!s.isSplit && embed.isSplit)) {
        const needsAsm = s.isSplit || s.inBatchDir
        let assembled = !needsAsm
        if (needsAsm && assembleDir) {
          assembled = isSourceReadyInDir(path.join(assembleDir, 'bge-m3'), s.filename, s)
        }
        embed = {
          id: 'bge-m3',
          filename: s.filename,
          sourceMode: needsAsm ? 'split' : 'assembled',
          assembled,
          totalBytes: s.size,
          isSplit: s.isSplit,
          source: s,
        }
      }
      continue
    }
    ggufCandidates.push(s)
  }

  // Disambiguate IDs if multiple GGUFs share the same baseId (e.g. UD-Q4_K_S and Q4_K_M)
  const baseCounts = new Map()
  const classified = ggufCandidates.map((s) => {
    const info = classifyGgufName(s.filename)
    baseCounts.set(info.baseId, (baseCounts.get(info.baseId) || 0) + 1)
    return { source: s, info }
  })

  for (const { source, info } of classified) {
    const id = (baseCounts.get(info.baseId) || 0) > 1
      ? sanitizeId(info.quant ? `${info.baseId}-${info.quant}` : source.filename.replace(/\.gguf$/i, ''))
      : info.baseId
    const needsAssembly = source.isSplit || source.inBatchDir
    let assembled = !needsAssembly
    if (needsAssembly && assembleDir) {
      assembled = isSourceReadyInDir(path.join(assembleDir, id), source.filename, source)
    }

    models.push({
      id,
      label: info.label,
      engine: 'llama',
      priority: info.priority,
      sourceMode: needsAssembly ? 'split' : 'assembled',
      assembled,
      available: hasLlamaBin,
      reason: hasLlamaBin ? null : 'חסר llama-server להרצת מודלי GGUF',
      totalBytes: source.size,
      partCount: source.isSplit ? source.parts.length : 1,
      supportsMtp: info.supportsMtp,
      hasDflash2: false,
      sources: {
        gguf: source,
      },
    })
  }

  models.sort((a, b) => (a.priority - b.priority) || a.label.localeCompare(b.label))
  return { models, embed }
}

function pickDefaultModel(catalog, { savedModelId = null, envModelId = null, pkgModelId = null } = {}) {
  const list = catalog?.models || []
  if (list.length === 0) return null
  const byId = (id) => id ? list.find((m) => m.id === id) : null

  const candidates = [
    byId(envModelId),
    byId(savedModelId),
    byId(pkgModelId),
  ].filter(Boolean)

  const availExplicit = candidates.find((m) => m.available)
  if (availExplicit) return availExplicit

  const firstAvail = list.find((m) => m.available)
  if (firstAvail) return firstAvail

  return candidates[0] || list[0]
}

async function streamCopyOrJoin(source, outPath, onBytes) {
  const tmpPath = `${outPath}.tmp`
  const hasher = crypto.createHash('sha256')
  const outFd = fs.openSync(tmpPath, 'w')
  const buf = Buffer.allocUnsafe(STREAM_CHUNK_BYTES)
  let written = 0
  try {
    const inputs = source.kind === 'single' ? [source.path] : source.parts.map((p) => p.path)
    for (const inPath of inputs) {
      const inFd = fs.openSync(inPath, 'r')
      try {
        for (;;) {
          const n = fs.readSync(inFd, buf, 0, buf.length, null)
          if (n <= 0) break
          const slice = n === buf.length ? buf : buf.subarray(0, n)
          fs.writeSync(outFd, slice, 0, n)
          hasher.update(slice)
          written += n
          if (onBytes) onBytes(n)
          await new Promise((r) => setImmediate(r))
        }
      } finally {
        fs.closeSync(inFd)
      }
    }
  } catch (err) {
    try { fs.closeSync(outFd) } catch {}
    try { fs.unlinkSync(tmpPath) } catch {}
    throw err
  }
  fs.closeSync(outFd)

  const sha256 = hasher.digest('hex')
  if (source.sha256 && sha256 !== source.sha256.toLowerCase()) {
    try { fs.unlinkSync(tmpPath) } catch {}
    throw new Error(`SHA-256 mismatch for ${source.filename}: expected ${source.sha256}, got ${sha256}`)
  }
  fs.renameSync(tmpPath, outPath)
  return { size: written, sha256, signature: computeFileSignature(source) }
}

function loadReadyManifest(targetDir) {
  try {
    return JSON.parse(fs.readFileSync(path.join(targetDir, '.ready.json'), 'utf-8'))
  } catch {
    return { files: {} }
  }
}

function saveReadyManifest(targetDir, ready) {
  const readyPath = path.join(targetDir, '.ready.json')
  const tmp = `${readyPath}.tmp`
  fs.writeFileSync(tmp, JSON.stringify(ready, null, 2) + '\n', 'utf-8')
  fs.renameSync(tmp, readyPath)
}

async function ensureSourcesInDir(entries, targetDir, { onProgress } = {}) {
  fs.mkdirSync(targetDir, { recursive: true })
  const ready = loadReadyManifest(targetDir)
  ready.files = ready.files || {}

  const work = entries.filter((e) => !isSourceReadyInDir(targetDir, e.filename, e))
  const totalBytes = work.reduce((s, e) => s + e.size, 0)
  let doneBytes = 0
  let lastPct = -1

  for (const src of work) {
    const outPath = path.join(targetDir, src.filename)
    const meta = await streamCopyOrJoin(src, outPath, (chunkLen) => {
      doneBytes += chunkLen
      if (onProgress && totalBytes > 0) {
        const pct = Math.min(99, Math.floor((doneBytes / totalBytes) * 100))
        if (pct !== lastPct) {
          lastPct = pct
          onProgress(pct, src.filename)
        }
      }
    })
    ready.files[src.filename] = meta
    saveReadyManifest(targetDir, ready)
  }

  if (onProgress) onProgress(100, '')
}

async function ensureModelAssembled(model, { assembleDir, onProgress } = {}) {
  if (model.engine === 'qwen4-lite') {
    const { weights, tables, dflash2, tokenizers } = model.sources
    const useDirect = model.sourceMode === 'assembled'
    if (useDirect) {
      return {
        modelDir: model.modelDir,
        weightsPath: weights.path,
        tablesPath: tables.path,
        dflash2Path: dflash2 ? dflash2.path : null,
        encoderPath: tokenizers.find((t) => t.filename.toLowerCase() === 'encoding_qwen4.py')?.path || null,
        libraryPath: model.libraryPath,
      }
    }
    const targetDir = path.join(assembleDir, model.id)
    const all = [weights, tables, ...(dflash2 ? [dflash2] : []), ...tokenizers]
    const needBundledLib = !!(model.bundledLibSource && (!model.libraryPath || model.libraryPath === '(bundled-split)'))
    if (needBundledLib) all.push(model.bundledLibSource)
    await ensureSourcesInDir(all, targetDir, { onProgress })
    const libPath = needBundledLib
      ? path.join(targetDir, model.bundledLibSource.filename)
      : model.libraryPath
    const encFile = tokenizers.find((t) => t.filename.toLowerCase() === 'encoding_qwen4.py')
    return {
      modelDir: targetDir,
      weightsPath: path.join(targetDir, weights.filename),
      tablesPath: path.join(targetDir, tables.filename),
      dflash2Path: dflash2 ? path.join(targetDir, dflash2.filename) : null,
      encoderPath: encFile ? path.join(targetDir, encFile.filename) : null,
      libraryPath: libPath,
    }
  }

  // GGUF chat model
  const gguf = model.sources.gguf
  if (model.sourceMode === 'assembled') {
    return { ggufPath: gguf.path }
  }
  const targetDir = path.join(assembleDir, model.id)
  await ensureSourcesInDir([gguf], targetDir, { onProgress })
  return { ggufPath: path.join(targetDir, gguf.filename) }
}

async function ensureEmbedAssembled(embed, { assembleDir, onProgress } = {}) {
  if (!embed) return null
  if (embed.sourceMode === 'assembled') return embed.source.path
  const targetDir = path.join(assembleDir, 'bge-m3')
  await ensureSourcesInDir([embed.source], targetDir, { onProgress })
  return path.join(targetDir, embed.filename)
}

function serializeCatalog(catalog) {
  return {
    models: (catalog?.models || []).map((m) => ({
      id: m.id,
      label: m.label,
      engine: m.engine,
      sourceMode: m.sourceMode,
      assembled: m.assembled,
      available: m.available,
      reason: m.reason || null,
      totalBytes: m.totalBytes,
      partCount: m.partCount,
      supportsMtp: m.supportsMtp,
      hasDflash2: m.hasDflash2,
    })),
    embed: catalog?.embed
      ? {
          id: catalog.embed.id,
          filename: catalog.embed.filename,
          sourceMode: catalog.embed.sourceMode,
          assembled: catalog.embed.assembled,
          totalBytes: catalog.embed.totalBytes,
        }
      : null,
  }
}

module.exports = {
  scanModelsCatalog,
  pickDefaultModel,
  ensureModelAssembled,
  ensureEmbedAssembled,
  serializeCatalog,
  resolvePythonRuntime,
  resolvePythonBin,
  organizeFlatHalbanaFiles,
}
