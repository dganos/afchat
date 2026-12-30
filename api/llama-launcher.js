// Shared launcher for Aristo's local inference server processes (used by both
// main.js in Electron and start-server.js in standalone mode).
//
// Runs up to two private processes on localhost:
//   1. Chat server  (ARISTO_LLAMA_PORT, default 11435)
//        - Default (ARISTO_ENGINE=qwen4-lite): engines/qwen4-lite Python server
//          backed by q4gpu.dll (Windows) / libq4gpu.so (Linux)
//        - Opt-in legacy (ARISTO_ENGINE=llama): bundled llama-server GGUF
//        - Opt-in external (ARISTO_ENGINE=external): skip spawning chat server
//   2. Embed server (ARISTO_LLAMA_EMBED_PORT, default 11436) — bge-m3 GGUF via llama-server
//
// Never touches a system-installed llama-server unless ARISTO_LLAMA_BIN is set.

const { spawn } = require('child_process')
const fs = require('fs')
const path = require('path')
const { loadPackage, resolveGgufModel } = require('./agent-package')

function defaultKvCacheType() {
  if (process.env.ARISTO_KV_CACHE_TYPE) return process.env.ARISTO_KV_CACHE_TYPE
  return (process.platform === 'darwin' && process.arch === 'arm64') ? 'f16' : 'q8_0'
}

function buildRuntimeEnv(binDir) {
  const env = { ...process.env }
  if (process.platform === 'win32') {
    env.PATH = `${binDir};${env.PATH || ''}`
  } else if (process.platform === 'darwin') {
    env.DYLD_LIBRARY_PATH = env.DYLD_LIBRARY_PATH ? `${binDir}:${env.DYLD_LIBRARY_PATH}` : binDir
  } else {
    env.LD_LIBRARY_PATH = env.LD_LIBRARY_PATH ? `${binDir}:${env.LD_LIBRARY_PATH}` : binDir
  }
  return env
}

function buildQwen4Env(engineDir, {
  pythonBin = null,
  isBundled = false,
  llamaDir = null,
  env: baseEnv = process.env,
  platform = process.platform,
} = {}) {
  const env = { ...baseEnv }
  const sep = platform === 'win32' ? ';' : ':'
  env.PYTHONUNBUFFERED = '1'
  if (isBundled) {
    env.PYTHONPATH = engineDir
    env.PYTHONNOUSERSITE = '1'
    env.PYTHONUTF8 = '1'
    delete env.PYTHONHOME
    if (platform === 'win32' && pythonBin) {
      const pyDir = path.dirname(pythonBin)
      env.PATH = env.PATH ? `${pyDir};${env.PATH}` : pyDir
    }
  } else {
    env.PYTHONPATH = env.PYTHONPATH ? `${engineDir}${sep}${env.PYTHONPATH}` : engineDir
  }
  if (platform === 'win32' && llamaDir) {
    env.ARISTO_DLL_DIRS = env.ARISTO_DLL_DIRS ? `${llamaDir};${env.ARISTO_DLL_DIRS}` : llamaDir
    env.PATH = env.PATH ? `${llamaDir};${env.PATH}` : llamaDir
  }
  // Safe defaults for 32 GB RAM hosts (e.g. HP Z4 G4 Windows): stream 4 KB rows on demand (~0 Host RAM).
  if (env.Q4_MMAP_TABLES === undefined) env.Q4_MMAP_TABLES = '0'
  if (env.Q4_POPULATE_TABLES === undefined) env.Q4_POPULATE_TABLES = '0'
  return env
}

function spawnServer(bin, args, label, onLog, opts = {}) {
  const cwd = opts.cwd || path.dirname(bin)
  const env = opts.env || buildRuntimeEnv(path.dirname(bin))
  const proc = spawn(bin, args, { cwd, env })
  const emit = (chunk) => {
    const text = chunk.toString()
    console.log(`[${label}]`, text.trimEnd())
    if (onLog) onLog('llama', `[${label}] ${text}`)
  }
  proc.stdout.on('data', emit)
  proc.stderr.on('data', emit)
  proc.on('error', (err) => {
    const msg = `[${label}] failed to start: ${err.message}`
    console.error(msg)
    if (onLog) onLog('llama', msg + '\n')
  })
  return proc
}

function killProcTree(proc) {
  if (!proc) return
  try {
    if (process.platform === 'win32' && proc.pid) {
      spawn('taskkill', ['/PID', String(proc.pid), '/T', '/F'], { stdio: 'ignore', windowsHide: true })
    } else {
      proc.kill()
    }
  } catch {}
}

function findFirstByExt(dir, ext) {
  if (!dir || !fs.existsSync(dir)) return null
  try {
    const entries = fs.readdirSync(dir, { withFileTypes: true })
    const match = entries
      .filter(e => e.isFile() && e.name.toLowerCase().endsWith(ext))
      .map(e => e.name)
      .sort()[0]
    return match ? path.join(dir, match) : null
  } catch {
    return null
  }
}

function resolveFileOrExt(dir, configuredName, ext) {
  if (configuredName && dir) {
    const exact = path.join(dir, configuredName)
    if (fs.existsSync(exact)) return exact
  }
  return findFirstByExt(dir, ext)
}

function resolveQwen4Artifacts({
  modelsDir,
  engineDir,
  pythonDir = null,
  resourcesPath = undefined,
  pkg,
  env = process.env,
  platform = process.platform,
}) {
  const resolvedEngineDir = engineDir
    || env.ARISTO_QWEN4_ENGINE_DIR
    || path.join(__dirname, '..', 'engines', 'qwen4-lite')

  let modelDir = null
  if (env.ARISTO_QWEN4_MODELS_DIR) {
    modelDir = env.ARISTO_QWEN4_MODELS_DIR
  } else if (modelsDir) {
    const sub = path.join(modelsDir, 'qwen4')
    modelDir = fs.existsSync(sub) ? sub : modelsDir
  }

  const weightsPath = resolveFileOrExt(modelDir, pkg?.model?.weights || pkg?.model?.file || 'tiles-v1-lite-20g.q4w', '.q4w')
  const tablesPath = resolveFileOrExt(modelDir, pkg?.model?.tables || 'tiles-v1.q4t', '.q4t')
  const dflash2Path = resolveFileOrExt(modelDir, pkg?.model?.dflash2 || 'dflash2-i4-lm4.q4df', '.q4df')
  const encCandidate = modelDir ? path.join(modelDir, 'encoding_qwen4.py') : null
  const encoderPath = (encCandidate && fs.existsSync(encCandidate)) ? encCandidate : null

  let libraryPath = null
  if (env.ARISTO_QWEN4_LIB) {
    libraryPath = fs.existsSync(env.ARISTO_QWEN4_LIB) ? env.ARISTO_QWEN4_LIB : null
  } else {
    const libCandidates = platform === 'win32'
      ? [
          path.join(resolvedEngineDir, 'board', 'build-win', 'q4gpu.dll'),
          path.join(resolvedEngineDir, 'q4gpu.dll'),
        ]
      : [
          path.join(resolvedEngineDir, 'board', 'build-device', 'libq4gpu.so'),
          path.join(resolvedEngineDir, 'libq4gpu.so'),
        ]
    libraryPath = libCandidates.find(p => fs.existsSync(p)) || null
  }

  const pyRuntime = resolvePythonRuntime({
    engineDir: resolvedEngineDir,
    pythonDir,
    resourcesPath,
    env,
    platform,
  })

  return {
    engineDir: resolvedEngineDir,
    modelDir,
    weightsPath,
    tablesPath,
    dflash2Path,
    encoderPath,
    libraryPath,
    pythonBin: pyRuntime.pythonBin,
    pythonIsBundled: pyRuntime.isBundled,
  }
}

function buildQwen4ServerArgs({
  modelDir,
  libraryPath,
  weightsPath,
  tablesPath,
  dflash2Path = null,
  encoderPath = null,
  chatPort = process.env.ARISTO_LLAMA_PORT || '11435',
  ctxSize = 32768,
  modelAlias = 'qwen4-35b-a3b',
  slots = process.env.ARISTO_QWEN4_SLOTS || '1',
  snapshotMem = process.env.ARISTO_QWEN4_SNAPSHOT_MEM || '1024',
  wideBlock = process.env.ARISTO_QWEN4_WIDE_BLOCK || '512',
  promptChunk = process.env.ARISTO_QWEN4_PROMPT_CHUNK || '256',
}) {
  const args = [
    '-m', 'server',
    '--host', '127.0.0.1',
    '--port', String(chatPort),
    '--alias', modelAlias,
    '--model-dir', modelDir,
    '--engine', 'q4',
    '--library', libraryPath,
    '--weights', weightsPath,
    '--tables', tablesPath,
    '--slots', String(slots),
    '--ctx', String(ctxSize),
    '--snapshot-mem', String(snapshotMem),
    '--wide-block', String(wideBlock),
    '--prompt-chunk', String(promptChunk),
  ]
  if (encoderPath) {
    args.push('--encoder', encoderPath)
  }
  if (dflash2Path) {
    args.push('--draft', 'dflash2_both', '--dflash2-file', dflash2Path)
  } else {
    args.push('--draft', 'lookup')
  }
  return args
}

function buildChatServerArgs({
  chatModelPath,
  chatPort = process.env.ARISTO_LLAMA_PORT || '11435',
  ctxSize = 32768,
  modelAlias = 'qwen3.8-27b',
  kvType = defaultKvCacheType(),
  gpuLayers = process.env.ARISTO_GPU_LAYERS || '99',
  numThread = parseInt(process.env.ARISTO_NUM_THREAD, 10) || 0,
  chatParallel = process.env.ARISTO_LLAMA_PARALLEL || '1',
  chatCacheRam = process.env.ARISTO_LLAMA_CACHE_RAM || '4096',
  specType = process.env.ARISTO_LLAMA_SPEC_TYPE ?? 'draft-mtp,ngram-mod',
  specDraftNMax = process.env.ARISTO_LLAMA_SPEC_DRAFT_N_MAX || '3',
  specNgramMin = process.env.ARISTO_LLAMA_SPEC_NGRAM_MIN || '4',
  specNgramMax = process.env.ARISTO_LLAMA_SPEC_NGRAM_MAX || '24',
  disableMtp = /^(1|true|yes)$/i.test(String(process.env.ARISTO_DISABLE_MTP || '').trim()),
}) {
  const args = [
    '-m', chatModelPath,
    '--host', '127.0.0.1',
    '--port', String(chatPort),
    '-c', String(ctxSize),
    '-np', String(chatParallel),
    '--cache-ram', String(chatCacheRam),
    '--jinja',
    '-fa', 'on',
    '-ctk', kvType,
    '-ctv', kvType,
    '-ngl', String(gpuLayers),
    '--alias', modelAlias,
    '--no-webui',
  ]
  const specClean = String(specType || '').trim()
  if (!disableMtp && specClean && !/^(none|off)$/i.test(specClean)) {
    const specLow = specClean.toLowerCase()
    args.push('--spec-type', specClean)
    if (specLow.includes('draft')) {
      args.push('--spec-draft-n-max', String(specDraftNMax))
    }
    if (specLow.includes('ngram-mod')) {
      args.push('--spec-ngram-mod-n-min', String(specNgramMin), '--spec-ngram-mod-n-max', String(specNgramMax))
    }
  }
  if (numThread > 0) args.push('-t', String(numThread))
  return args
}

function startLlamaServers({
  llamaDir,
  modelsDir,
  agentPackagePath,
  engineDir = null,
  pythonDir = null,
  chatPort = process.env.ARISTO_LLAMA_PORT || '11435',
  embedPort = process.env.ARISTO_LLAMA_EMBED_PORT || '11436',
  onLog = null,
}) {
  const binName = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server'
  const bin = process.env.ARISTO_LLAMA_BIN || path.join(llamaDir, binName)

  let pkg = null
  try {
    pkg = loadPackage(agentPackagePath)
  } catch (err) {
    const msg = `[llama] FATAL: could not load agent package from ${agentPackagePath}: ${err.message}`
    console.error(msg)
    if (onLog) onLog('llama', msg + '\n')
    return { chatProc: null, embedProc: null, chatModelPath: null, embedModelPath: null, stop: () => {} }
  }

  const engineMode = String(process.env.ARISTO_ENGINE || pkg.model?.engine || 'qwen4-lite').trim().toLowerCase()
  const embedModelPath = resolveGgufModel({
    modelsDir,
    configuredFile: pkg.embed_model?.file,
    hint: pkg.embed_model?.id || 'bge-m3',
    envOverride: process.env.ARISTO_EMBED_MODEL_PATH,
  })
  const disableEmbeddings = /^(1|true|yes)$/i.test(String(process.env.ARISTO_DISABLE_EMBEDDINGS || '').trim())
  const numThread = parseInt(process.env.ARISTO_NUM_THREAD, 10) || 0
  const embedGpuLayers = process.env.ARISTO_EMBED_GPU_LAYERS || '0'
  const ctxSize = pkg.model?.context_length || 32768

  let chatProc = null
  let chatModelPath = null
  let needsLlamaBin = false

  if (engineMode === 'external') {
    console.log(`[chat] skipped (ARISTO_ENGINE=external; external server expected on 127.0.0.1:${chatPort})`)
  } else if (engineMode === 'qwen4-lite' || engineMode === 'qwen4') {
    const art = resolveQwen4Artifacts({ modelsDir, engineDir, pythonDir, pkg })
    chatModelPath = art.weightsPath
    const missing = []
    if (!art.libraryPath) missing.push(process.platform === 'win32' ? 'q4gpu.dll' : 'libq4gpu.so')
    if (!art.weightsPath) missing.push(pkg.model?.weights || pkg.model?.file || 'tiles-v1-lite-20g.q4w')
    if (!art.tablesPath) missing.push(pkg.model?.tables || 'tiles-v1.q4t')
    if (missing.length > 0) {
      const msg = `[qwen4-lite] FATAL: missing ${missing.join(', ')} (engineDir=${art.engineDir}, modelDir=${art.modelDir}).`
      console.error(msg)
      if (onLog) onLog('llama', msg + '\n')
    } else {
      const q4Args = buildQwen4ServerArgs({
        modelDir: art.modelDir,
        libraryPath: art.libraryPath,
        weightsPath: art.weightsPath,
        tablesPath: art.tablesPath,
        dflash2Path: art.dflash2Path,
        encoderPath: art.encoderPath,
        chatPort,
        ctxSize,
        modelAlias: pkg.model?.id || 'qwen4-35b-a3b',
      })
      console.log(`[qwen4-lite] starting ${art.pythonBin} ${q4Args.join(' ')}`)
      chatProc = spawnServer(art.pythonBin, q4Args, 'qwen4-lite', onLog, {
        cwd: art.engineDir,
        env: buildQwen4Env(art.engineDir, {
          pythonBin: art.pythonBin,
          isBundled: art.pythonIsBundled,
          llamaDir,
        }),
      })
    }
  } else {
    needsLlamaBin = true
    chatModelPath = resolveGgufModel({
      modelsDir,
      configuredFile: pkg.model?.file,
      hint: 'qwen3.8',
      excludeHint: 'bge-m3',
      envOverride: process.env.ARISTO_MODEL_PATH,
    })
    if (!fs.existsSync(bin)) {
      const msg = `[llama] FATAL: bundled runtime not found at ${bin} — cannot start llama-server.`
      console.error(msg)
      if (onLog) onLog('llama', msg + '\n')
    } else if (chatModelPath) {
      const chatArgs = buildChatServerArgs({
        chatModelPath,
        chatPort,
        ctxSize,
        modelAlias: pkg.model?.id || 'qwen3.8-27b',
        kvType: defaultKvCacheType(),
        numThread,
      })
      console.log(`[llama-chat] starting ${bin} with model ${chatModelPath} on 127.0.0.1:${chatPort}`)
      chatProc = spawnServer(bin, chatArgs, 'llama-chat', onLog)
    } else {
      const expected = pkg.model?.file || 'Qwen3.8-27B-UD-Q4_K_S.gguf'
      const msg = `[llama] FATAL: chat model GGUF not found in ${modelsDir} (expected ${expected}).`
      console.error(msg)
      if (onLog) onLog('llama', msg + '\n')
    }
  }

  let embedProc = null
  if (disableEmbeddings) {
    console.log('[llama-embed] disabled via ARISTO_DISABLE_EMBEDDINGS')
  } else if (!embedModelPath) {
    const expected = pkg.embed_model?.file || 'bge-m3-Q8_0.gguf'
    const msg = `[llama] WARNING: embedding model not found in ${modelsDir} (expected ${expected}); semantic search disabled.`
    console.warn(msg)
    if (onLog) onLog('llama', msg + '\n')
  } else if (!fs.existsSync(bin)) {
    if (!needsLlamaBin) {
      const msg = `[llama-embed] WARNING: llama-server not found at ${bin}; semantic search disabled.`
      console.warn(msg)
      if (onLog) onLog('llama', msg + '\n')
    }
  } else {
    const embedArgs = [
      '-m', embedModelPath,
      '--host', '127.0.0.1',
      '--port', String(embedPort),
      '--embedding',
      '-c', '2048',
      '-b', '2048',
      '-ub', '2048',
      '-ngl', String(embedGpuLayers),
      '--alias', pkg.embed_model?.id || 'bge-m3',
      '--no-webui',
    ]
    if (numThread > 0) embedArgs.push('-t', String(numThread))
    console.log(`[llama-embed] starting ${bin} with embedding model ${embedModelPath} on 127.0.0.1:${embedPort}`)
    embedProc = spawnServer(bin, embedArgs, 'llama-embed', onLog)
  }

  const stop = () => {
    if (chatProc) { killProcTree(chatProc); chatProc = null }
    if (embedProc) { killProcTree(embedProc); embedProc = null }
  }

  return { chatProc, embedProc, chatModelPath, embedModelPath, engineMode, stop }
}

const {
  scanModelsCatalog,
  pickDefaultModel,
  ensureModelAssembled,
  ensureEmbedAssembled,
  serializeCatalog,
  resolvePythonRuntime,
} = require('./model-catalog')

function spawnEmbedServer({ bin, embedModelPath, embedPort, embedGpuLayers, numThread, alias, onLog }) {
  const embedArgs = [
    '-m', embedModelPath,
    '--host', '127.0.0.1',
    '--port', String(embedPort),
    '--embedding',
    '-c', '2048',
    '-b', '2048',
    '-ub', '2048',
    '-ngl', String(embedGpuLayers),
    '--alias', alias || 'bge-m3',
    '--no-webui',
  ]
  if (numThread > 0) embedArgs.push('-t', String(numThread))
  console.log(`[llama-embed] starting ${bin} with embedding model ${embedModelPath} on 127.0.0.1:${embedPort}`)
  return spawnServer(bin, embedArgs, 'llama-embed', onLog)
}

function waitForProcExit(proc, timeoutMs = 5000) {
  if (!proc || proc.exitCode !== null || proc.killed) return Promise.resolve()
  return new Promise((resolve) => {
    let done = false
    const finish = () => { if (!done) { done = true; clearTimeout(timer); resolve() } }
    proc.once('exit', finish)
    proc.once('close', finish)
    const timer = setTimeout(finish, timeoutMs)
  })
}

function createModelManager({
  llamaDir,
  modelsDir,
  agentPackagePath,
  engineDir = null,
  pythonDir = null,
  dataDir = null,
  chatPort = process.env.ARISTO_LLAMA_PORT || '11435',
  embedPort = process.env.ARISTO_LLAMA_EMBED_PORT || '11436',
  onLog = null,
}) {
  const binName = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server'
  const bin = process.env.ARISTO_LLAMA_BIN || path.join(llamaDir, binName)
  const resolvedDataDir = dataDir || process.env.ARISTO_DATA_DIR || path.join(process.cwd(), '.data')
  const assembleDir = path.join(resolvedDataDir, 'assembled-models')
  const selectionFile = path.join(resolvedDataDir, 'selected-model.json')
  const disableEmbeddings = /^(1|true|yes)$/i.test(String(process.env.ARISTO_DISABLE_EMBEDDINGS || '').trim())
  const numThread = parseInt(process.env.ARISTO_NUM_THREAD, 10) || 0
  const embedGpuLayers = process.env.ARISTO_EMBED_GPU_LAYERS || '0'

  let pkg = null
  try { pkg = loadPackage(agentPackagePath) } catch (err) {
    console.error(`[models] could not load agent package: ${err.message}`)
  }
  const ctxSize = pkg?.model?.context_length || 32768

  const state = {
    catalog: { models: [], embed: null },
    activeModel: null,
    activeEngine: pkg?.model?.engine || 'qwen4-lite',
    chatProc: null,
    embedProc: null,
    phase: 'scanning',
    progress: 0,
    detail: 'סורק את תיקיית המודלים…',
    error: null,
    switching: false,
    stopped: false,
    serverSpawned: false,
  }

  let initPromise = null
  let waitResolvers = []

  const notifySpawned = () => {
    state.serverSpawned = true
    const list = waitResolvers
    waitResolvers = []
    for (const r of list) r()
  }

  const readSavedModelId = () => {
    try {
      const d = JSON.parse(fs.readFileSync(selectionFile, 'utf-8'))
      return typeof d?.id === 'string' ? d.id : null
    } catch {
      return null
    }
  }

  const saveModelId = (id) => {
    try {
      fs.mkdirSync(resolvedDataDir, { recursive: true })
      const tmp = `${selectionFile}.tmp`
      fs.writeFileSync(tmp, JSON.stringify({ id }, null, 2) + '\n', 'utf-8')
      fs.renameSync(tmp, selectionFile)
    } catch (err) {
      console.warn(`[models] could not persist selected model: ${err.message}`)
    }
  }

  const rescan = () => {
    state.catalog = scanModelsCatalog({
      modelsDir,
      engineDir,
      pythonDir,
      llamaBin: bin,
      assembleDir,
    })
    return state.catalog
  }

  // Report a chat server that dies on its own (old driver, not enough VRAM, missing DLL)
  // right away. stopChat()/stop() clear state.chatProc first, so planned exits are ignored.
  const watchChatExit = (proc, label) => {
    const onGone = (why) => {
      if (state.stopped || state.chatProc !== proc) return
      state.chatProc = null
      state.phase = 'error'
      state.error = `שרת המודל ${label} נסגר באופן לא צפוי (${why}). בדוק את דרייבר NVIDIA ואת הזיכרון הפנוי בכרטיס המסך; הפרטים בלוג.`
      state.detail = state.error
      console.error(`[models] ${label} server exited unexpectedly (${why})`)
    }
    proc.once('exit', (code, signal) => onGone(signal ? `signal ${signal}` : `code ${code}`))
    proc.once('error', (err) => onGone(err.code || err.message))
  }

  const stopChat = async () => {
    if (!state.chatProc) return
    const p = state.chatProc
    state.chatProc = null
    killProcTree(p)
    await waitForProcExit(p, 5000)
  }

  const startEmbedIfNeeded = async () => {
    if (disableEmbeddings) {
      console.log('[llama-embed] disabled via ARISTO_DISABLE_EMBEDDINGS')
      return
    }
    if (!fs.existsSync(bin)) {
      console.warn(`[llama-embed] WARNING: llama-server not found at ${bin}; semantic search disabled.`)
      return
    }
    const embedEntry = state.catalog.embed
    if (!embedEntry) {
      console.warn(`[llama-embed] WARNING: bge-m3 embedding model not found in ${modelsDir}; semantic search disabled.`)
      return
    }
    try {
      const embedPath = await ensureEmbedAssembled(embedEntry, {
        assembleDir,
        onProgress: (pct) => {
          if (embedEntry.sourceMode === 'split') {
            state.phase = 'assembling'
            state.progress = pct
            state.detail = `מרכיב את מודל החיפוש bge-m3 (${pct}%)…`
          }
        },
      })
      if (state.stopped) return
      process.env.ARISTO_EMBED_MODEL_PATH = embedPath
      state.embedProc = spawnEmbedServer({
        bin,
        embedModelPath: embedPath,
        embedPort,
        embedGpuLayers,
        numThread,
        alias: pkg?.embed_model?.id || 'bge-m3',
        onLog,
      })
    } catch (err) {
      console.error(`[llama-embed] failed to prepare bge-m3: ${err.message}`)
    }
  }

  const activateModel = async (modelId, { persist = true } = {}) => {
    if (state.stopped) return { ok: false, error: 'manager stopped' }
    rescan()
    const target = state.catalog.models.find((m) => m.id === modelId)
    if (!target) {
      return { ok: false, status: 404, error: `המודל "${modelId}" לא נמצא בתיקיית המודלים.` }
    }
    if (!target.available) {
      return { ok: false, status: 400, error: target.reason || `המודל "${modelId}" אינו זמין להרצה.` }
    }

    state.switching = true
    state.serverSpawned = false
    state.error = null
    state.activeModel = target
    state.activeEngine = target.engine

    try {
      await stopChat()
      if (state.stopped) return { ok: false, error: 'manager stopped' }

      if (target.sourceMode === 'split' && !target.assembled) {
        state.phase = 'assembling'
        state.progress = 0
        state.detail = `מרכיב את ${target.label} מקבצי ההלבנה (0%)…`
      }

      const resolved = await ensureModelAssembled(target, {
        assembleDir,
        onProgress: (pct, fname) => {
          state.phase = 'assembling'
          state.progress = pct
          state.detail = fname
            ? `מרכיב את ${target.label}: ${fname} (${pct}%)…`
            : `הרכבת ${target.label} הושלמה`
        },
      })
      if (state.stopped) return { ok: false, error: 'manager stopped' }

      target.assembled = true
      state.phase = 'starting'
      state.progress = 100
      state.detail = `מעלה את ${target.label} לזיכרון…`

      if (target.engine === 'qwen4-lite') {
        process.env.ARISTO_MODEL_PATH = resolved.weightsPath
        process.env.ARISTO_ENGINE = 'qwen4-lite'
        const q4Args = buildQwen4ServerArgs({
          modelDir: resolved.modelDir,
          libraryPath: resolved.libraryPath,
          weightsPath: resolved.weightsPath,
          tablesPath: resolved.tablesPath,
          dflash2Path: resolved.dflash2Path,
          encoderPath: resolved.encoderPath,
          chatPort,
          ctxSize,
          modelAlias: target.id,
        })
        console.log(`[qwen4-lite] starting ${target.pythonBin} ${q4Args.join(' ')}`)
        state.chatProc = spawnServer(target.pythonBin, q4Args, 'qwen4-lite', onLog, {
          cwd: target.engineDir,
          env: buildQwen4Env(target.engineDir, {
            pythonBin: target.pythonBin,
            isBundled: target.pythonIsBundled,
            llamaDir,
          }),
        })
      } else {
        process.env.ARISTO_MODEL_PATH = resolved.ggufPath
        process.env.ARISTO_ENGINE = 'llama'
        const chatArgs = buildChatServerArgs({
          chatModelPath: resolved.ggufPath,
          chatPort,
          ctxSize,
          modelAlias: target.id,
          kvType: defaultKvCacheType(),
          numThread,
          disableMtp: !target.supportsMtp || /^(1|true|yes)$/i.test(String(process.env.ARISTO_DISABLE_MTP || '').trim()),
        })
        console.log(`[llama-chat] starting ${bin} with model ${resolved.ggufPath} on 127.0.0.1:${chatPort}`)
        state.chatProc = spawnServer(bin, chatArgs, 'llama-chat', onLog)
      }
      watchChatExit(state.chatProc, target.label)

      if (persist) saveModelId(target.id)
      state.switching = false
      notifySpawned()
      return { ok: true, model: target }
    } catch (err) {
      state.switching = false
      state.phase = 'error'
      state.error = `שגיאה בטעינת ${target.label}: ${err.message}`
      state.detail = state.error
      notifySpawned()
      return { ok: false, status: 500, error: state.error }
    }
  }

  const startInitial = () => {
    if (initPromise) return initPromise
    initPromise = (async () => {
      state.phase = 'scanning'
      state.progress = 0
      state.detail = 'סורק את תיקיית המודלים…'
      rescan()
      await startEmbedIfNeeded()
      if (state.stopped) return

      const chosen = pickDefaultModel(state.catalog, {
        savedModelId: readSavedModelId(),
        envModelId: process.env.ARISTO_MODEL_ID || null,
        pkgModelId: pkg?.model?.id || null,
      })
      if (!chosen) {
        state.phase = 'error'
        state.error = `לא נמצאו מודלים בתיקייה ${modelsDir}. העתק תיקיות הלבנה (batch_01..) או קבצי מודל ונסה שוב.`
        state.detail = state.error
        notifySpawned()
        return
      }
      if (!chosen.available) {
        state.activeModel = chosen
        state.activeEngine = chosen.engine
        state.phase = 'error'
        state.error = chosen.reason || `המודל "${chosen.label}" אינו זמין להרצה.`
        state.detail = state.error
        notifySpawned()
        return
      }
      await activateModel(chosen.id, { persist: false })
    })()
    return initPromise
  }

  const waitUntilSpawned = () => {
    if (state.serverSpawned) return Promise.resolve()
    return new Promise((resolve) => { waitResolvers.push(resolve) })
  }

  const getStatus = ({ doRescan = false } = {}) => {
    if (doRescan) rescan()
    const ser = serializeCatalog(state.catalog)
    return {
      activeModelId: state.activeModel?.id || null,
      modelLabel: state.activeModel?.label || null,
      engine: state.activeEngine,
      switching: state.switching,
      phase: state.phase,
      progress: state.progress,
      detail: state.detail,
      error: state.error,
      models: ser.models,
      embed: ser.embed,
    }
  }

  const stop = () => {
    state.stopped = true
    if (state.chatProc) { killProcTree(state.chatProc); state.chatProc = null }
    if (state.embedProc) { killProcTree(state.embedProc); state.embedProc = null }
    notifySpawned()
  }

  return {
    startInitial,
    activateModel,
    waitUntilSpawned,
    rescan,
    getStatus,
    stop,
    get activeModelId() { return state.activeModel?.id || null },
    get activeEngine() { return state.activeEngine },
    get activeModelLabel() { return state.activeModel?.label || null },
    get switching() { return state.switching },
  }
}

module.exports = {
  startLlamaServers,
  createModelManager,
  buildChatServerArgs,
  buildQwen4ServerArgs,
  buildQwen4Env,
  resolveQwen4Artifacts,
  resolvePythonRuntime,
  defaultKvCacheType,
}
